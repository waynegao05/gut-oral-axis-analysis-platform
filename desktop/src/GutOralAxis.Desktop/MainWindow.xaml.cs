using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using GutOralAxis.Core.Logging;
using GutOralAxis.Core.Messaging;
using GutOralAxis.Core.Security;
using GutOralAxis.Infrastructure;
using GutOralAxis.Infrastructure.Database;
using GutOralAxis.Infrastructure.Engine;
using GutOralAxis.Infrastructure.Devices;
using GutOralAxis.Infrastructure.Logging;
using GutOralAxis.Infrastructure.Reports;
using Microsoft.UI.Xaml;
using Microsoft.Web.WebView2.Core;
using Windows.Storage.Pickers;
using WinRT.Interop;

namespace GutOralAxis.Desktop;

public sealed partial class MainWindow : Window, IWindowSystemServices
{
    private const string ApplicationHost = "app.gutoralaxis.local";
    private const string ApplicationOrigin = $"https://{ApplicationHost}/";
    private const string ApplicationPage = ApplicationOrigin + "index.html";
    private static readonly IReadOnlySet<string> AllowedExternalHosts = new HashSet<string>(
        new[]
        {
            "api.fda.gov",
            "dailymed.nlm.nih.gov",
            "doi.org",
            "gastro.org",
            "lhncbc.nlm.nih.gov",
            "open.fda.gov",
            "pmc.ncbi.nlm.nih.gov",
            "rxnav.nlm.nih.gov",
            "www.cdc.gov",
            "www.fda.gov",
            "www.uspreventiveservicestaskforce.org",
            "www.who.int",
        },
        StringComparer.OrdinalIgnoreCase);
    private readonly AppPaths paths;
    private readonly DesktopSettings settings;
    private readonly IAppLogger logger;
    private readonly CancellationTokenSource lifetimeCancellation = new();
    private PythonEngineManager? engine;
    private RollingFileLogger? ownedLogger;
    private BridgeRouter? bridgeRouter;
    private bool closing;

    public MainWindow(AppPaths paths, DesktopSettings settings, IAppLogger logger)
    {
        this.paths = paths;
        this.settings = settings;
        this.logger = logger;
        ownedLogger = logger as RollingFileLogger;
        InitializeComponent();
        ConfigureWindowChrome();
        Closed += OnClosed;
    }

    public async Task InitializeAsync()
    {
        var smoke = Environment.GetEnvironmentVariable("GOA_DESKTOP_SMOKE_EXIT") == "1";
        try
        {
            if (smoke)
            {
                AppWindow.Hide();
                RequireFreshSmokeRoot();
            }
            await InitializeCoreAsync(smoke);
        }
        catch (Exception exception) when (smoke)
        {
            if (!closing)
            {
                logger.Error("smoke.failed", $"Desktop smoke failed. type={exception.GetType().Name}");
            }
        }
        finally
        {
            if (smoke && !closing)
            {
                Close();
            }
        }
    }

    private void RequireFreshSmokeRoot()
    {
        var root = Environment.GetEnvironmentVariable("GOA_DESKTOP_DATA_ROOT");
        var runId = Environment.GetEnvironmentVariable("GOA_DESKTOP_SMOKE_RUN_ID");
        if (string.IsNullOrWhiteSpace(root) || !Path.IsPathFullyQualified(root) ||
            !string.Equals(Path.GetFullPath(root), paths.Root, StringComparison.OrdinalIgnoreCase) ||
            !Guid.TryParseExact(runId, "N", out var id) || id == Guid.Empty ||
            Path.GetFileName(paths.Root) != $"winui_{id:N}" ||
            !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("GOA_DESKTOP_ENGINE_EXECUTABLE")) ||
            !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("WEBVIEW2_USER_DATA_FOLDER")) ||
            new[] { paths.Root, paths.Data, paths.Database, paths.Reports, paths.WebView2 }
                .Any(path => new DirectoryInfo(path).LinkTarget is not null) ||
            new[] { paths.Database, paths.Reports, paths.WebView2 }
                .Any(path => Directory.EnumerateFileSystemEntries(path).Any()))
        {
            throw new InvalidOperationException("Desktop smoke requires a new isolated data root.");
        }
    }

    private async Task InitializeCoreAsync(bool smoke)
    {
        StartupStatus.Text = "正在初始化本地数据库……";
        var database = new SqliteDatabase(
            Path.Combine(paths.Database, "gut-oral-axis.db"),
            logger);
        await database.InitializeAsync(lifetimeCancellation.Token);
        var reportStore = new ReportStore(paths.Reports, database, logger);
        var auditRepository = new AuditRepository(database);

        StartupStatus.Text = "正在加载 AI 模型，此过程首次启动可能较慢……";
        var repositoryRoot = RepositoryLocator.FindEngineRoot(AppContext.BaseDirectory);
        var options = PythonEngineOptions.CreateDevelopment(
            AppContext.BaseDirectory,
            repositoryRoot,
            settings.AllowDevelopmentEngineFallback && !smoke) with
        {
            EnvironmentVariables = new Dictionary<string, string>
            {
                ["GOA_ENABLE_INTERNAL_ORAL_ADENOMA"] = settings.EnableInternalOralAdenoma ? "1" : "0",
                ["GOA_ENABLE_INTERNAL_PAIRED_GNN"] = settings.EnableInternalPairedGnn ? "1" : "0",
                ["GOA_ENABLE_SYNTHETIC_RESEARCH_INDEX"] = "0",
                ["GOA_MODEL_BACKEND"] = "ac_icam_v8",
            },
        };
        engine = new PythonEngineManager(options, logger);
        try
        {
            // Engine health also permits independent pharmacy when the PFS model is unavailable.
            await engine.StartAsync(lifetimeCancellation.Token);
        }
        catch (Exception exception)
        {
            logger.Error("engine.start_failed", $"Python Engine could not start. type={exception.GetType().Name}");
            throw;
        }

        var dispatcher = new DesktopOperationDispatcher(
            engine,
            reportStore,
            auditRepository,
            new NoDeviceAdapter(),
            this,
            Path.Combine(AppContext.BaseDirectory, "version-manifest.json"),
            logger);
        bridgeRouter = new BridgeRouter(dispatcher);

        StartupStatus.Text = "正在加载本地界面……";
        await InitializeWebViewAsync();
        if (!engine.IsRunning)
        {
            throw new InvalidOperationException("Python Engine stopped before the WebUI was ready.");
        }
        StartupOverlay.Visibility = Visibility.Collapsed;
        logger.Information("application.ready", "Desktop application is ready.");
        if (smoke)
        {
            await RunDesktopSmokeAsync(database, reportStore);
        }
    }

    public void ShowFatalStartupError(string message, string logDirectory)
    {
        StartupProgress.IsActive = false;
        StartupStatus.Text = $"{message}\n日志目录：{logDirectory}";
        StartupOverlay.Visibility = Visibility.Visible;
    }

    public async Task<OpenedJsonFile?> OpenJsonAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var picker = new FileOpenPicker();
        InitializeWithWindow.Initialize(picker, WindowNative.GetWindowHandle(this));
        picker.FileTypeFilter.Add(".json");
        var file = await picker.PickSingleFileAsync();
        if (file is null)
        {
            return null;
        }
        var info = new FileInfo(file.Path);
        if (info.Length > BridgeRequestParser.MaxMessageBytes)
        {
            throw new InvalidDataException("JSON 文件超过 2 MB 限制。");
        }
        var content = await File.ReadAllTextAsync(file.Path, cancellationToken);
        return new OpenedJsonFile(file.Name, content);
    }

    public async Task<SavedHostFile?> SaveJsonAsync(
        string suggestedName,
        string content,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var picker = new FileSavePicker
        {
            SuggestedFileName = Path.GetFileNameWithoutExtension(suggestedName),
        };
        picker.FileTypeChoices.Add("JSON", new List<string> { ".json" });
        InitializeWithWindow.Initialize(picker, WindowNative.GetWindowHandle(this));
        var file = await picker.PickSaveFileAsync();
        if (file is null)
        {
            return null;
        }
        await File.WriteAllTextAsync(file.Path, content, cancellationToken);
        return new SavedHostFile(file.Name);
    }

    public async Task<SavedHostFile?> ExportPdfAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var picker = new FileSavePicker { SuggestedFileName = $"gut-oral-axis-{DateTime.Now:yyyyMMdd}" };
        picker.FileTypeChoices.Add("PDF", new List<string> { ".pdf" });
        InitializeWithWindow.Initialize(picker, WindowNative.GetWindowHandle(this));
        var file = await picker.PickSaveFileAsync();
        if (file is null)
        {
            return null;
        }
        var printSettings = WebView.CoreWebView2.Environment.CreatePrintSettings();
        var exported = await WebView.CoreWebView2.PrintToPdfAsync(file.Path, printSettings);
        if (!exported)
        {
            throw new IOException("WebView2 failed to export the current page as PDF.");
        }
        return new SavedHostFile(file.Name);
    }

    public Task PrintAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        WebView.CoreWebView2.ShowPrintUI(CoreWebView2PrintDialogKind.System);
        return Task.CompletedTask;
    }

    private async Task InitializeWebViewAsync()
    {
        var webRoot = Path.Combine(AppContext.BaseDirectory, "WebUI");
        var indexPath = Path.Combine(webRoot, "index.html");
        if (!File.Exists(indexPath))
        {
            throw new FileNotFoundException(
                "Desktop WebUI is missing. Run the desktop WebUI build first.",
                indexPath);
        }

        var environment = await CoreWebView2Environment.CreateWithOptionsAsync(
            browserExecutableFolder: null,
            userDataFolder: paths.WebView2,
            options: new CoreWebView2EnvironmentOptions());
        await WebView.EnsureCoreWebView2Async(environment);
        var core = WebView.CoreWebView2;
        core.SetVirtualHostNameToFolderMapping(
            ApplicationHost,
            webRoot,
            CoreWebView2HostResourceAccessKind.DenyCors);
        core.Settings.AreDevToolsEnabled = IsDevelopmentMode();
        core.Settings.AreDefaultContextMenusEnabled = false;
        core.Settings.AreBrowserAcceleratorKeysEnabled = false;
        core.Settings.IsStatusBarEnabled = false;
        core.Settings.IsZoomControlEnabled = false;
        core.Settings.IsGeneralAutofillEnabled = false;
        core.Settings.IsPasswordAutosaveEnabled = false;
        core.NavigationStarting += OnNavigationStarting;
        core.NewWindowRequested += OnNewWindowRequested;
        core.PermissionRequested += (_, eventArgs) => eventArgs.State = CoreWebView2PermissionState.Deny;
        core.DownloadStarting += (_, eventArgs) => eventArgs.Cancel = true;
        core.WebMessageReceived += OnWebMessageReceived;
        var navigation = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        void OnCompleted(CoreWebView2 sender, CoreWebView2NavigationCompletedEventArgs args)
        {
            navigation.TrySetResult(args.IsSuccess && sender.Source == ApplicationPage);
        }
        core.NavigationCompleted += OnCompleted;
        try
        {
            WebView.Source = new Uri(ApplicationPage);
            if (!await navigation.Task.WaitAsync(TimeSpan.FromSeconds(45), lifetimeCancellation.Token))
            {
                throw new InvalidOperationException("Local WebUI navigation failed.");
            }
        }
        finally
        {
            core.NavigationCompleted -= OnCompleted;
        }
    }

    private async Task RunDesktopSmokeAsync(SqliteDatabase database, ReportStore reportStore)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(lifetimeCancellation.Token);
        timeout.CancelAfter(TimeSpan.FromMinutes(3));
        var token = timeout.Token;

        // Exercise the default research route when a local bundle is available,
        // and verify that a build without weights still supports medication review.
        var entry = await SmokeStepAsync("""
            (() => {
                const get = id => document.getElementById(id);
                if (!get('axis-unavailable').hidden) return { available: false };
                if (get('axis-controls').disabled) return false;
                if (get('axis-workspace').hidden || !get('pfs-workspace').hidden) return null;
                document.querySelector('[data-example="paired"]').click();
                return { available: true };
            })()
            """, token);
        if (entry.GetProperty("available").GetBoolean())
        {
            await SmokeStepAsync("""
                (() => {
                    const get = id => document.getElementById(id);
                    if (get('axis-controls').disabled) return false;
                    const rows = [...get('axis-models').rows].map(r => r.cells[0].querySelector('b').textContent);
                    return !get('axis-result').hidden && !get('axis-synthetic').hidden &&
                        !get('axis-export').disabled && rows.join(',') === 'A1,O,Oeq,Oraw,S,M,Moff' &&
                        get('axis-vote-marks').children.length === 25 &&
                        get('axis-top').children.length > 0 && get('clinical-age').value === '' ? true : null;
                })()
                """, token);
            logger.Information("smoke.oral_axis", "Verified the local synthetic paired research example.");
        }

        // Use the shipped event handlers and WebView2 transport, including automatic report.save.
        await SmokeStepAsync("""
            (() => {
                const get = id => document.getElementById(id);
                if (!window.chrome?.webview || get('json-payload').value || get('clinical-age').value) return null;
                get('task-pfs').click();
                if (get('pfs-workspace').hidden || !get('axis-workspace').hidden) return null;
                get('load-raw-example').click();
                if (JSON.parse(get('json-payload').value).sample_id !== 'DEMO-001') return null;
                get('standardize-json').click();
                return true;
            })()
            """, token);
        await SmokeStepAsync("""
            (() => {
                const get = id => document.getElementById(id);
                const status = get('import-status').classList;
                if (status.contains('status-error')) return null;
                if (!status.contains('status-success')) return false;
                const preview = JSON.parse(get('standardized-preview').textContent);
                if (preview.source_format !== 'raw_standardized' ||
                    preview.standardized_payload.metadata.sample_id !== 'DEMO-001' ||
                    get('clinical-sex').value !== 'Female' || get('analyze-form').disabled) return null;
                get('analyze-form').click();
                return true;
            })()
            """, token);
        logger.Information("smoke.imported", "Built-in clinical example standardized and applied.");
        var rendered = await SmokeStepAsync("""
            (() => {
                const get = id => document.getElementById(id);
                const status = get('import-status').classList;
                if (status.contains('status-error')) return null;
                if (!status.contains('status-success') || get('analyze-form').disabled) return false;
                const data = JSON.parse(get('result-json').textContent);
                const risk = data.risk_result;
                const pharmacy = data.pharmacy_assessment;
                const pharmacyOnly = !get('pfs-unavailable').hidden;
                if (!data.saved_to || data.report.input_snapshot.metadata.sample_id !== 'DEMO-001' ||
                    risk.prediction_available !== !pharmacyOnly || risk.model_release !== 'ac_icam_real_outcome_pfs_v8' ||
                    !pharmacy.engine_version || get('pharmacy-status').textContent !== pharmacy.status_label) return null;
                if (pharmacyOnly && (risk.not_available_reason !== 'task_not_requested' ||
                    data.report.input_snapshot.metadata.task !== 'pharmacy')) return null;
                for (const month of ['36', '60']) {
                    const value = risk.pfs_probability[month];
                    if (pharmacyOnly) {
                        if (value !== null || get('pfs-probability-' + month).textContent !== '--') return null;
                        continue;
                    }
                    if (!Number.isFinite(value) ||
                        get('pfs-probability-' + month).textContent !== (value * 100).toFixed(1) + '%') return null;
                }
                return { id: data.report.analysis_id, pfs: risk.pfs_probability, pharmacy: pharmacy.engine_version };
            })()
            """, token);

        var stored = (await reportStore.ListAsync(limit: 2, cancellationToken: token)).Single();
        var bytes = await File.ReadAllBytesAsync(stored.FullPath, token);
        using var document = JsonDocument.Parse(bytes);
        var report = document.RootElement;
        var analysisId = report.GetProperty("analysis_id").GetString();
        var metadata = report.GetProperty("input_snapshot").GetProperty("metadata");
        if (Convert.ToHexStringLower(SHA256.HashData(bytes)) != stored.Sha256 ||
            !Guid.TryParseExact(analysisId, "N", out _) || analysisId != rendered.GetProperty("id").GetString() ||
            metadata.GetProperty("sample_id").GetString() != "DEMO-001" ||
            metadata.GetProperty("diagnosis_status").GetString() != "confirmed_crc")
        {
            throw new InvalidDataException("Stored report does not match the rendered example.");
        }
        logger.Information("smoke.report_verified", "Report identity and digest verified.");

        var risk = report.GetProperty("risk_result");
        var pfs = risk.GetProperty("pfs_probability");
        if (engine?.PfsAvailable == true)
        {
            var p36 = pfs.GetProperty("36").GetDouble();
            var p60 = pfs.GetProperty("60").GetDouble();
            if (risk.GetProperty("model_release").GetString() != "ac_icam_real_outcome_pfs_v8" ||
                risk.GetProperty("endpoint").GetString() != "PFS" || !risk.GetProperty("prediction_available").GetBoolean() ||
                risk.GetProperty("ensemble_size").GetInt32() != 5 ||
                !report.GetProperty("inference_contract").GetProperty("eligibility").GetProperty("eligible").GetBoolean() ||
                !(0 < p60 && p60 <= p36 && p36 < 1) || !JsonElement.DeepEquals(pfs, rendered.GetProperty("pfs")))
            {
                throw new InvalidDataException("Invalid V8 PFS result.");
            }
            logger.Information("smoke.v8_pfs", "Verified V8 PFS results at both horizons.");
        }
        else
        {
            if (metadata.GetProperty("task").GetString() != "pharmacy" ||
                risk.GetProperty("prediction_available").GetBoolean() ||
                risk.GetProperty("risk_score").ValueKind != JsonValueKind.Null ||
                pfs.GetProperty("36").ValueKind != JsonValueKind.Null ||
                pfs.GetProperty("60").ValueKind != JsonValueKind.Null)
            {
                throw new InvalidDataException("Medication-only review must not produce a PFS result.");
            }
            logger.Information("smoke.pharmacy_only", "Verified medication review without a prognosis.");
        }

        var pharmacy = report.GetProperty("pharmacy_assessment");
        var recommendations = report.GetProperty("recommendations").GetArrayLength();
        if (pharmacy.GetProperty("engine_version").GetString() != rendered.GetProperty("pharmacy").GetString() ||
            !pharmacy.GetProperty("drug_knowledge").GetProperty("available").GetBoolean() ||
            pharmacy.GetProperty("inference_context").GetProperty("synthetic_research_index_used").GetBoolean() ||
            recommendations == 0)
        {
            throw new InvalidDataException("Invalid pharmacy assessment.");
        }
        logger.Information("smoke.pharmacy", "Verified pharmacy assessment and recommendations.");

        await using var connection = await database.OpenAsync(token);
        await using var command = connection.CreateCommand();
        command.CommandText = """
            SELECT p.result_json FROM reports r
            JOIN predictions p ON p.id = r.prediction_id AND p.patient_id = r.patient_id
            JOIN samples s ON s.id = p.sample_id AND s.patient_id = p.patient_id
            JOIN patients u ON u.id = s.patient_id
            WHERE r.id = $report AND p.id = $analysis AND p.model_version = 'ac_icam_real_outcome_pfs_v8'
              AND p.risk_score IS $score
              AND EXISTS (SELECT 1 FROM test_results WHERE sample_id = s.id AND result_type = 'clinical')
              AND (SELECT COUNT(*) FROM recommendations WHERE prediction_id = p.id) = $recommendations
              AND EXISTS (SELECT 1 FROM audit_logs WHERE event_type = 'report.saved'
                          AND entity_id = r.id AND outcome = 'success')
              AND (SELECT COUNT(DISTINCT entity_id) FROM audit_logs WHERE event_type = 'desktop.bridge_operation'
                   AND entity_id IN ('standardize', 'analyze', 'report.save') AND outcome = 'success') = 3;
            """;
        command.Parameters.AddWithValue("$report", stored.Id);
        command.Parameters.AddWithValue("$analysis", analysisId);
        command.Parameters.AddWithValue("$score", engine?.PfsAvailable == true ? risk.GetProperty("risk_score").GetDouble() : DBNull.Value);
        command.Parameters.AddWithValue("$recommendations", recommendations);
        if (await command.ExecuteScalarAsync(token) is not string json ||
            !JsonElement.DeepEquals(risk, JsonSerializer.Deserialize<JsonElement>(json)))
        {
            throw new InvalidDataException("Incomplete SQLite analysis history.");
        }
        logger.Information("smoke.sqlite_history", "Linked analysis history and bridge audit verified.");
    }

    // ExecuteScriptAsync returns JSON, not an awaited JavaScript promise. Only false means "still waiting".
    private async Task<JsonElement> SmokeStepAsync(string script, CancellationToken token)
    {
        var core = WebView.CoreWebView2;
        while (core.Source == ApplicationPage)
        {
            var json = await core.ExecuteScriptAsync(script).AsTask(token);
            var result = JsonSerializer.Deserialize<JsonElement>(json);
            if (result.ValueKind is JsonValueKind.True or JsonValueKind.Object)
            {
                return result;
            }
            if (result.ValueKind != JsonValueKind.False)
            {
                break;
            }
            await Task.Delay(150, token);
        }
        throw new InvalidOperationException("WebUI smoke step failed.");
    }

    private void ConfigureWindowChrome()
    {
        ExtendsContentIntoTitleBar = true;
        SetTitleBar(AppTitleBar);

        var titleBar = AppWindow.TitleBar;
        titleBar.ButtonBackgroundColor = Microsoft.UI.Colors.Transparent;
        titleBar.ButtonInactiveBackgroundColor = Microsoft.UI.Colors.Transparent;

        var iconPath = Path.Combine(AppContext.BaseDirectory, "Assets", "AppIcon.ico");
        if (File.Exists(iconPath))
        {
            AppWindow.SetIcon(iconPath);
        }
        else
        {
            logger.Warning("application.icon_missing", "Desktop application icon is missing.");
        }
    }

    private void OnNavigationStarting(
        CoreWebView2 sender,
        CoreWebView2NavigationStartingEventArgs eventArgs)
    {
        if (eventArgs.Uri.StartsWith(ApplicationOrigin, StringComparison.OrdinalIgnoreCase))
        {
            return;
        }
        eventArgs.Cancel = true;
        OpenAllowedExternalUri(eventArgs.Uri);
    }

    private void OnNewWindowRequested(
        CoreWebView2 sender,
        CoreWebView2NewWindowRequestedEventArgs eventArgs)
    {
        eventArgs.Handled = true;
        OpenAllowedExternalUri(eventArgs.Uri);
    }

    private async void OnWebMessageReceived(
        CoreWebView2 sender,
        CoreWebView2WebMessageReceivedEventArgs eventArgs)
    {
        if (!WebViewOriginPolicy.IsAllowedApplicationSource(eventArgs.Source, ApplicationHost))
        {
            logger.Warning(
                "webview.message_blocked",
                "Blocked a WebView2 message from outside the application origin.");
            return;
        }
        if (bridgeRouter is null)
        {
            return;
        }
        try
        {
            var response = await bridgeRouter.RouteAsync(
                eventArgs.WebMessageAsJson,
                lifetimeCancellation.Token);
            sender.PostWebMessageAsJson(response);
        }
        catch (OperationCanceledException) when (lifetimeCancellation.IsCancellationRequested)
        {
        }
    }

    private void OnClosed(object sender, WindowEventArgs args)
    {
        if (closing)
        {
            return;
        }
        closing = true;
        logger.Information("application.stop_requested", "Desktop application shutdown was requested.");
        try
        {
            lifetimeCancellation.Cancel();
            if (engine is not null)
            {
                engine.DisposeAsync().AsTask().GetAwaiter().GetResult();
            }
            logger.Information("application.stop", "Desktop application stopped.");
        }
        catch (Exception exception)
        {
            logger.Error("application.stop_failed", "Desktop shutdown encountered an error.", exception);
        }
        finally
        {
            ownedLogger?.Dispose();
            lifetimeCancellation.Dispose();
            (Application.Current as App)?.ReleaseSingleInstance();
        }
    }

    private void OpenAllowedExternalUri(string value)
    {
        if (!Uri.TryCreate(value, UriKind.Absolute, out var uri)
            || uri.Scheme != Uri.UriSchemeHttps
            || !AllowedExternalHosts.Contains(uri.IdnHost))
        {
            logger.Warning("webview.navigation_blocked", "Blocked an external navigation outside the evidence allowlist.");
            return;
        }

        Process.Start(new ProcessStartInfo(uri.AbsoluteUri) { UseShellExecute = true });
    }

    private static bool IsDevelopmentMode() =>
        string.Equals(
            Environment.GetEnvironmentVariable("GOA_DESKTOP_DEVTOOLS"),
            "1",
            StringComparison.Ordinal);

}
