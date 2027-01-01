using System.Text.Json;
using System.Text.Json.Nodes;
using GutOralAxis.Core.Devices;
using GutOralAxis.Core.Messaging;
using GutOralAxis.Infrastructure;
using GutOralAxis.Infrastructure.Devices;
using GutOralAxis.Infrastructure.Engine;
using GutOralAxis.Infrastructure.Logging;

var testRoot = Environment.GetEnvironmentVariable("GOA_TEST_ROOT");
if (string.IsNullOrWhiteSpace(testRoot))
{
    Console.Error.WriteLine("GOA_TEST_ROOT must point to a writable test directory.");
    return 2;
}

testRoot = Path.Combine(Path.GetFullPath(testRoot), Guid.NewGuid().ToString("N"));
var tests = new List<(string Name, Func<Task> Run)>
{
    ("AppData paths created", TestAppPaths),
    ("rolling log redaction", TestRollingLogRedaction),
    ("no-device adapter is explicit", TestNoDeviceAdapter),
    ("packaged Engine executable is preferred", TestPackagedEngineOptions),
    ("production Engine fallback is refused", TestProductionEngineFallback),
};
if (Environment.GetEnvironmentVariable("GOA_TEST_ENGINE") == "1")
{
    tests.Add(("real Python Engine lifecycle", TestPythonEngine));
}

var failures = new List<string>();
foreach (var test in tests)
{
    try
    {
        await test.Run();
        Console.WriteLine($"PASS {test.Name}");
    }
    catch (Exception exception)
    {
        failures.Add($"FAIL {test.Name}: {exception}");
    }
}

foreach (var failure in failures)
{
    Console.Error.WriteLine(failure);
}
Console.WriteLine($"{tests.Count - failures.Count}/{tests.Count} infrastructure smoke tests passed.");
return failures.Count == 0 ? 0 : 1;

Task TestAppPaths()
{
    var paths = AppPaths.Create(Path.Combine(testRoot, "appdata"));
    foreach (var path in new[] { paths.Data, paths.Database, paths.Reports, paths.Logs, paths.Runtime, paths.WebView2 })
    {
        Assert(Directory.Exists(path), $"Missing directory: {path}");
    }
    return Task.CompletedTask;
}

Task TestRollingLogRedaction()
{
    var logDirectory = Path.Combine(testRoot, "logs");
    using (var logger = new RollingFileLogger(logDirectory))
    {
        logger.Information("json", "{\"patient_id\":\"P-SECRET\",\"age\":52}");
        logger.Information("text", "patient_id=P-SECRET message=ok");
    }

    var content = string.Join(Environment.NewLine, Directory.EnumerateFiles(logDirectory).Select(File.ReadAllText));
    Assert(!content.Contains("P-SECRET", StringComparison.Ordinal), "Sensitive patient ID leaked to logs.");
    Assert(content.Contains("52", StringComparison.Ordinal), "Safe diagnostic value was removed.");
    return Task.CompletedTask;
}

async Task TestNoDeviceAdapter()
{
    await using IDeviceAdapter adapter = new NoDeviceAdapter();
    var devices = await adapter.DiscoverAsync(CancellationToken.None);
    Assert(devices.Count == 0, "No-device adapter invented hardware.");
    await AssertThrowsAsync<NotSupportedException>(
        () => adapter.ConnectAsync("unknown", CancellationToken.None));
}

async Task TestPackagedEngineOptions()
{
    var applicationRoot = Path.Combine(testRoot, "packaged-app");
    var engineRoot = Path.Combine(applicationRoot, "Runtime", "Engine");
    Directory.CreateDirectory(engineRoot);
    var executable = Path.Combine(engineRoot, "goa-ai-engine.exe");
    await File.WriteAllBytesAsync(executable, []);
    var options = PythonEngineOptions.CreateDevelopment(applicationRoot, testRoot);
    Assert(options.PythonExecutable == executable, "Packaged Engine executable was not selected.");
    Assert(options.WorkingDirectory == engineRoot, "Packaged Engine working directory is incorrect.");
    Assert(options.BootstrapArguments?.Count == 0, "Packaged Engine received Python module arguments.");
}

Task TestProductionEngineFallback()
{
    var applicationRoot = Path.Combine(testRoot, "production-without-engine");
    Directory.CreateDirectory(applicationRoot);
    AssertThrows<FileNotFoundException>(() =>
        PythonEngineOptions.CreateDevelopment(
            applicationRoot,
            testRoot,
            allowDevelopmentFallback: false));
    return Task.CompletedTask;
}

async Task TestPythonEngine()
{
    var packagedEngine = Environment.GetEnvironmentVariable("GOA_DESKTOP_ENGINE_EXECUTABLE");
    var python = Environment.GetEnvironmentVariable("GOA_DESKTOP_PYTHON");
    var repository = Environment.GetEnvironmentVariable("GOA_DESKTOP_ENGINE_ROOT");
    PythonEngineOptions options;
    if (!string.IsNullOrWhiteSpace(packagedEngine))
    {
        var executable = Path.GetFullPath(packagedEngine);
        if (!File.Exists(executable))
        {
            throw new FileNotFoundException("Packaged Engine executable is missing.", executable);
        }
        options = new PythonEngineOptions(
            executable,
            Path.GetDirectoryName(executable)!,
            TimeSpan.FromMinutes(3),
            TimeSpan.FromMinutes(2),
            BootstrapArguments: Array.Empty<string>());
    }
    else if (!string.IsNullOrWhiteSpace(python) && !string.IsNullOrWhiteSpace(repository))
    {
        options = new PythonEngineOptions(
            python,
            repository,
            TimeSpan.FromMinutes(3),
            TimeSpan.FromMinutes(2));
    }
    else
    {
        throw new InvalidOperationException(
            "Engine smoke requires GOA_DESKTOP_ENGINE_EXECUTABLE or both GOA_DESKTOP_PYTHON and GOA_DESKTOP_ENGINE_ROOT.");
    }

    var internalModels = Environment.GetEnvironmentVariable("GOA_TEST_INTERNAL_MODELS") == "1";
    options = options with
    {
        EnvironmentVariables = new Dictionary<string, string>
        {
            ["GOA_ENABLE_INTERNAL_ORAL_ADENOMA"] = internalModels ? "1" : "0",
            ["GOA_ENABLE_INTERNAL_PAIRED_GNN"] = internalModels ? "1" : "0",
            ["GOA_ENABLE_SYNTHETIC_RESEARCH_INDEX"] = "0",
            ["GOA_MODEL_BACKEND"] = "ac_icam_v8",
        },
    };
    using var logger = new RollingFileLogger(Path.Combine(testRoot, "engine-logs"));
    await using var engine = new PythonEngineManager(options, logger);
    await engine.StartAsync();
    Assert(engine.IsRunning, "Engine did not reach running state.");

    var bridge = new BridgeRouter(engine);
    async Task<JsonElement> RequestAsync(string operation, object? payload = null, int expectedStatus = 200)
    {
        var requestId = Guid.NewGuid().ToString("N");
        var message = JsonSerializer.Serialize(new
        {
            type = "goa.request", version = 1, requestId, operation, payload,
        }, BridgeJson.Options);
        var response = await bridge.RouteAsync(message, CancellationToken.None);
        using var document = JsonDocument.Parse(response);
        var root = document.RootElement;
        Assert(root.GetProperty("type").GetString() == "goa.response" &&
            root.GetProperty("version").GetInt32() == 1 &&
            root.GetProperty("requestId").GetString() == requestId, $"{operation}: invalid bridge envelope.");
        var status = root.GetProperty("status").GetInt32();
        Assert(status == expectedStatus, $"{operation}: expected {expectedStatus}, received {status}.");
        var body = root.GetProperty("payload");
        Assert(body.GetProperty("status").GetString() == (status == 200 ? "success" : "error"),
            $"{operation}: unexpected engine envelope.");
        return body.Clone();
    }

    var pharmacy = await RequestAsync("analyze", new
    {
        clinical = new { age = 52, sex = "Female" },
        microbes = new { },
        metabolites = new { },
        metadata = new
        {
            task = "pharmacy",
            current_medications = new[] { "ciprofloxacin", "tizanidine" },
            drug_allergies = new[] { "ciprofloxacin" },
        },
    });
    AssertWithheld(pharmacy, "task_not_requested");
    var assessment = pharmacy.GetProperty("pharmacy_assessment");
    var context = assessment.GetProperty("inference_context");
    Assert(context.GetProperty("safety_screening_independent_of_pfs").GetBoolean() &&
        context.GetProperty("risk_source").ValueKind == JsonValueKind.Null &&
        !context.GetProperty("synthetic_research_index_used").GetBoolean() &&
        assessment.GetProperty("summary").GetProperty("high_priority_interaction_match_count").GetInt32() == 1 &&
        assessment.GetProperty("drug_knowledge").GetProperty("allergy_screening").GetProperty("match_count").GetInt32() == 1,
        "Independent pharmacy screening did not produce the expected interaction and allergy checks.");
    Console.WriteLine("  PASS independent pharmacy without PFS");

    // Match the locked clinical-core fixture in tests/test_unified_inference.py.
    var payload = JsonSerializer.SerializeToNode(new
    {
        microbes = new Dictionary<string, double>
        {
            ["Fusobacterium"] = 0.18,
            ["Porphyromonas"] = 0.15,
            ["Prevotella"] = 0.10,
            ["Streptococcus"] = 0.09,
            ["Lactobacillus"] = 0.02,
        },
        clinical = new
        {
            age = 62,
            sex = "Female",
            stage = 3,
            path_t = 3,
            path_n = 1,
            path_m = 0,
            tumor_location = "Colon Sigmoideum",
            tumor_morphology = "Adenocarcinoma",
        },
        metabolites = new
        {
            bile_acids = 0.8,
            scfa = 0.3,
            tryptophan_metabolism = 0.7,
        },
        metadata = new
        {
            diagnosis_status = "confirmed_crc",
            current_medications = Array.Empty<string>(),
            drug_allergies = Array.Empty<string>(),
        },
    })!;
    var standardized = await RequestAsync("standardize", payload);
    var analysis = await RequestAsync("analyze", standardized.GetProperty("standardized_payload"));
    var risk = analysis.GetProperty("risk_result");
    var pfs = risk.GetProperty("pfs_probability");
    Assert(risk.GetProperty("prediction_available").GetBoolean() &&
        risk.GetProperty("model_release").GetString() == "ac_icam_real_outcome_pfs_v8" &&
        risk.GetProperty("endpoint").GetString() == "PFS" &&
        risk.GetProperty("ensemble_size").GetInt32() == 5 &&
        risk.GetProperty("risk_score").GetDecimal() == 63.41m &&
        pfs.GetProperty("36").GetDecimal() == 0.723103m && pfs.GetProperty("60").GetDecimal() == 0.692087m &&
        analysis.GetProperty("inference_contract").GetProperty("eligibility").GetProperty("eligible").GetBoolean() &&
        JsonElement.DeepEquals(risk, analysis.GetProperty("report").GetProperty("risk_result")),
        "Confirmed complete pathology did not reproduce the locked V8 PFS result.");

    payload["metadata"]!.AsObject().Remove("diagnosis_status");
    AssertWithheld(await RequestAsync("analyze", payload), "diagnosis_not_confirmed");
    payload["metadata"]!["diagnosis_status"] = "confirmed_crc";
    payload["clinical"]!.AsObject().Remove("path_m");
    var incomplete = await RequestAsync("analyze", payload);
    AssertWithheld(incomplete, "missing_oncology_fields");
    Assert(incomplete.GetProperty("general_risk_result").GetProperty("not_available_reason").GetString()
        == "synthetic_research_disabled", "Synthetic research fallback was not disabled.");
    Console.WriteLine("  PASS V8 PFS numeric parity and diagnosis/pathology eligibility");

    if (internalModels)
    {
        var oral = await RequestAsync("oralAdenoma.schema");
        var taxa = oral.GetProperty("taxonomies");
        var count = taxa.GetArrayLength();
        Assert(oral.GetProperty("research_only").GetBoolean() && oral.GetProperty("input_unit").GetString() == "percent" &&
            count > 0 && count == oral.GetProperty("feature_count").GetInt32(), "Invalid oral research schema.");
        var oralAnalysis = await RequestAsync("oralAdenoma.analyze", new
        {
            sample_type = "buccal_swab",
            oral_abundances = taxa.EnumerateArray().ToDictionary(item => item.GetString()!, _ => 100.0 / count),
        });
        var oralResult = oralAnalysis.GetProperty("oral_adenoma_result");
        Assert(oralResult.GetProperty("research_only").GetBoolean() &&
            oralResult.GetProperty("model_release").GetString() == oral.GetProperty("model_release").GetString() &&
            oralResult.GetProperty("adenoma_probability").GetDouble() is >= 0 and <= 1,
            "Invalid oral research inference.");
        Console.WriteLine("  PASS oralAdenoma.schema + oralAdenoma.analyze");

        var paired = await RequestAsync("pairedGnn.schema");
        Assert(paired.GetProperty("research_only").GetBoolean(), "Paired GNN is not marked research-only.");
        var template = JsonObject.Create(paired.GetProperty("template"))!;
        const string pairKey = "synthetic_pair";
        foreach (var site in new[] { "oral", "gut" })
        {
            var sample = template[site]!;
            sample["subject_key"] = pairKey;
            var rows = sample["abundances"]!.AsArray();
            Assert(rows.Count == paired.GetProperty("feature_count_per_site").GetInt32(), "Invalid pair template.");
            for (var i = 0; i < rows.Count; i++)
            {
                rows[i]![1] = i == (site == "oral" ? 1 : 2) ? 1.0 : 0.0;
            }
        }
        var pairedAnalysis = await RequestAsync("pairedGnn.analyze", template);
        var pairedResult = pairedAnalysis.GetProperty("paired_gnn_result");
        Assert(pairedResult.GetProperty("research_only").GetBoolean() &&
            pairedResult.GetProperty("model_release").GetString() == paired.GetProperty("model_release").GetString() &&
            pairedResult.GetProperty("active_graphs").GetInt32() == 5 &&
            pairedResult.GetProperty("members").GetArrayLength() == 5 &&
            pairedResult.GetProperty("paired_score").GetDouble() is >= 0 and <= 1 &&
            !pairedResult.TryGetProperty("pfs_probability", out _) &&
            !pairedResult.GetRawText().Contains(pairKey, StringComparison.Ordinal), "Invalid paired research inference.");
        Console.WriteLine("  PASS pairedGnn.schema + pairedGnn.analyze");
    }
    else
    {
        foreach (var operation in new[] { "oralAdenoma.schema", "pairedGnn.schema" })
        {
            var disabled = await RequestAsync(operation, expectedStatus: 404);
            Assert(disabled.GetProperty("error_code").GetString() == "FEATURE_DISABLED", $"{operation} not disabled.");
        }
        Console.WriteLine("  PASS internal research models disabled");
    }

    await engine.StopAsync();
    Assert(!engine.IsRunning, "Engine process remained running after StopAsync.");
}

static void AssertWithheld(JsonElement analysis, string reason)
{
    var risk = analysis.GetProperty("risk_result");
    var contract = analysis.GetProperty("inference_contract");
    var pfs = risk.GetProperty("pfs_probability");
    Assert(!risk.GetProperty("prediction_available").GetBoolean() &&
        risk.GetProperty("not_available_reason").GetString() == reason &&
        risk.GetProperty("risk_score").ValueKind == JsonValueKind.Null &&
        pfs.GetProperty("36").ValueKind == JsonValueKind.Null && pfs.GetProperty("60").ValueKind == JsonValueKind.Null &&
        contract.GetProperty("status").GetString() == "not_available" &&
        !contract.GetProperty("eligibility").GetProperty("eligible").GetBoolean() &&
        JsonElement.DeepEquals(risk, analysis.GetProperty("report").GetProperty("risk_result")),
        $"PFS was not correctly withheld for {reason}.");
}

static void Assert(bool condition, string message)
{
    if (!condition)
    {
        throw new InvalidOperationException(message);
    }
}

static async Task AssertThrowsAsync<TException>(Func<Task> action)
    where TException : Exception
{
    try
    {
        await action();
    }
    catch (TException)
    {
        return;
    }
    throw new InvalidOperationException($"Expected {typeof(TException).Name}.");
}

static void AssertThrows<TException>(Action action)
    where TException : Exception
{
    try
    {
        action();
    }
    catch (TException)
    {
        return;
    }
    throw new InvalidOperationException($"Expected {typeof(TException).Name}.");
}
