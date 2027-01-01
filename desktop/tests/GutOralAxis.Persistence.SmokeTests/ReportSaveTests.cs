using System.Text.Json;
using System.Text.Json.Nodes;
using GutOralAxis.Core.Logging;
using GutOralAxis.Core.Messaging;
using GutOralAxis.Desktop;
using GutOralAxis.Infrastructure.Database;
using GutOralAxis.Infrastructure.Devices;
using GutOralAxis.Infrastructure.Engine;
using GutOralAxis.Infrastructure.Logging;
using GutOralAxis.Infrastructure.Reports;
using Microsoft.Data.Sqlite;

internal sealed class ReportSaveTests(string testRoot)
{
    public async Task LinkageAsync()
    {
        var (database, store, _) = await CreateAsync();
        var report = Snapshot();
        var saved = await store.SaveJsonAsync(JsonSerializer.SerializeToElement(report), "linked.json");
        var file = JsonNode.Parse(await File.ReadAllTextAsync(saved.FullPath));
        Check(JsonNode.DeepEquals(file, report), "A valid analysis was changed on disk.");
        Check(await CountAsync(database, """
            SELECT COUNT(*) FROM reports r
            JOIN patients p ON p.id = r.patient_id
            JOIN predictions v ON v.id = r.prediction_id AND v.patient_id = p.id
            JOIN samples s ON s.id = v.sample_id AND s.patient_id = p.id
            JOIN recommendations c ON c.prediction_id = v.id
            JOIN audit_logs a ON a.entity_id = r.id AND a.entity_type = 'report'
            WHERE v.id = $id AND p.external_id IS NULL AND p.age = 52 AND p.sex = 'Female'
              AND s.id != 'CANARY-sample' AND json_extract(s.payload_json, '$.metadata.sample_id') = 'CANARY-sample'
              AND s.collected_utc IS NULL AND v.created_utc = '2026-12-16T01:23:45.1234560+00:00'
              AND v.model_version = 'release-v8' AND v.risk_score = 63.41 AND v.risk_level = 'medium'
              AND json_extract(v.result_json, '$.endpoint') = 'PFS'
              AND c.category = 'review' AND c.priority = '0.94'
              AND json_extract(c.recommendation_json, '$.evidence_source_ids[0]') = 'source-1'
              AND a.event_type = 'report.saved' AND a.outcome = 'success'
              AND json_extract(a.detail_json, '$.linked') = 1
              AND (SELECT COUNT(*) FROM test_results t WHERE t.sample_id = s.id
                   AND json(t.result_json) = json(json_extract(s.payload_json, '$.' || t.result_type))) = 3;
            """, report["analysis_id"]!.ToString()) == 1, "Incomplete report-to-analysis linkage.");
        Check(await CountAsync(database, "SELECT COUNT(*) FROM pragma_foreign_key_check;") == 0, "Broken links.");
    }

    public async Task IsolationAsync()
    {
        var (database, store, root) = await CreateAsync();
        var report = Snapshot();
        var original = JsonSerializer.SerializeToElement(report);
        var both = await Task.WhenAll(store.SaveJsonAsync(original, "first"), store.SaveJsonAsync(original, "retry"));
        Check(both[0] == both[1], "Retry did not return the first stored report.");
        report["input_snapshot"]!["clinical"]!["age"] = 51;
        await ThrowsAsync<InvalidDataException>(() => store.SaveJsonAsync(JsonSerializer.SerializeToElement(report), "conflict"));
        await store.SaveJsonAsync(JsonSerializer.SerializeToElement(Snapshot()), "second");
        Check(await CountAsync(database, "SELECT COUNT(*) FROM patients WHERE external_id IS NULL;") == 2 &&
              await CountAsync(database, "SELECT COUNT(DISTINCT patient_id) FROM reports;") == 2 &&
              await CountAsync(database, "SELECT COUNT(*) FROM samples;") == 2 &&
              Directory.GetFiles(root, "*", SearchOption.AllDirectories).Length == 2,
            "Identical demographic and sample labels were merged, or a retry left extra records.");

        var now = DateTimeOffset.UtcNow;
        var patients = new PatientRepository(database);
        await patients.UpsertAsync(new PatientRecord("trusted", "verified", 44, null, now, now));
        await store.SaveJsonAsync(JsonSerializer.SerializeToElement(Snapshot()), "explicit", patientId: "trusted");
        Check((await patients.GetAsync("trusted"))?.Age == 44 &&
              await CountAsync(database, "SELECT COUNT(*) FROM predictions WHERE patient_id = 'trusted';") == 1,
            "Explicit patient link was ignored or overwrote the patient.");
    }

    public async Task WithheldAsync()
    {
        var (database, store, _) = await CreateAsync();
        foreach (var reason in new[] { "disabled", "contract", "eligibility", "pharmacy", "unknown" })
        {
            var report = Snapshot();
            var risk = report["risk_result"]!;
            switch (reason)
            {
                case "disabled": risk["prediction_available"] = false; break;
                case "contract": report["inference_contract"]!["status"] = "not_available"; break;
                case "eligibility": risk["inference_contract"]!["eligibility"]!["eligible"] = false; break;
                case "pharmacy": report["input_snapshot"]!["metadata"]!["task"] = "pharmacy"; break;
                case "unknown": risk.AsObject().Remove("prediction_available"); break;
            }
            report["input_snapshot"]!["microbes"] = new JsonObject();
            report["input_snapshot"]!["metabolites"] = new JsonObject();
            report.Remove("recommendations");
            var saved = await store.SaveJsonAsync(JsonSerializer.SerializeToElement(report), reason);
            var file = JsonNode.Parse(await File.ReadAllTextAsync(saved.FullPath))!;
            Check(file["risk_result"]!["risk_score"] is null &&
                  file["inference_contract"]!["result"]!["risk_percentile"] is null,
                "A withheld result remained in the report file.");
            Check(await CountAsync(database, """
                SELECT COUNT(*) FROM predictions p JOIN recommendations c ON c.prediction_id = p.id
                WHERE p.id = $id AND p.risk_score IS NULL AND p.risk_level IS NULL
                  AND json_extract(p.result_json, '$.prediction_available') = 0
                  AND json_extract(p.result_json, '$.risk_score') IS NULL
                  AND json_extract(p.result_json, '$.raw_model_risk') IS NULL
                  AND json_extract(p.result_json, '$.pfs_probability.36') IS NULL
                  AND json_extract(p.result_json, '$.inference_contract.result.risk_percentile') IS NULL
                  AND (SELECT COUNT(*) FROM test_results t WHERE t.sample_id = p.sample_id) = 1;
                """, report["analysis_id"]!.ToString()) == 1, "Withheld risk was stored or independent advice was lost.");
        }
    }

    public async Task RollbackAsync()
    {
        foreach (var trigger in new[]
        {
            """
            CREATE TRIGGER reject_audit BEFORE INSERT ON audit_logs
            BEGIN SELECT RAISE(ABORT, 'audit failed'); END;
            """,
            // Force COMMIT itself to fail after the final file has been moved into place.
            """
            CREATE TABLE deferred_check (id TEXT REFERENCES patients(id) DEFERRABLE INITIALLY DEFERRED);
            CREATE TRIGGER reject_commit AFTER INSERT ON reports
            BEGIN INSERT INTO deferred_check VALUES('missing'); END;
            """,
        })
        {
            var (database, store, root) = await CreateAsync();
            await ExecuteAsync(database, trigger);
            await ThrowsAsync<SqliteException>(() => store.SaveJsonAsync(JsonSerializer.SerializeToElement(Snapshot()), "reject"));
            Check(await CountAsync(database, """
                SELECT (SELECT COUNT(*) FROM patients) + (SELECT COUNT(*) FROM samples)
                     + (SELECT COUNT(*) FROM test_results) + (SELECT COUNT(*) FROM predictions)
                     + (SELECT COUNT(*) FROM recommendations) + (SELECT COUNT(*) FROM reports)
                     + (SELECT COUNT(*) FROM audit_logs);
                """) == 0 && !Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories).Any(),
                "Partial report or database state survived a failed transaction.");
        }
    }

    public async Task BridgeAsync()
    {
        var logDir = Path.Combine(testRoot, "report-logs");
        using (var logger = new RollingFileLogger(logDir))
        {
            await CheckDispatcherAsync(logger);
        }
        var logs = string.Join("", Directory.GetFiles(logDir).Select(File.ReadAllText));
        Check(logs.Contains("host.operation_failed") && !logs.Contains("CANARY"), "Private data leaked to technical logs.");
    }

    private async Task CheckDispatcherAsync(IAppLogger logger)
    {
        var (database, store, root) = await CreateAsync(logger);
        await using var engine = new PythonEngineManager(
            new PythonEngineOptions("unused", testRoot, TimeSpan.FromSeconds(1), TimeSpan.FromSeconds(1)), logger);
        await using var adapter = new NoDeviceAdapter();
        var dispatcher = new DesktopOperationDispatcher(engine, store, new AuditRepository(database), adapter, null!, "", logger);

        Task<OperationResult> Save(JsonObject report, CancellationToken token = default) =>
            dispatcher.HandleAsync(new BridgeRequest("save", "report.save",
                JsonSerializer.SerializeToElement(new { report, suggested_name = "CANARY-file.json" })), token);

        var success = await Save(Snapshot());
        Check(success.Status == 200 && success.Payload.GetProperty("sha256").GetString()!.Length == 64 &&
              !success.Payload.TryGetProperty("patient_id", out _) && !success.Payload.TryGetProperty("full_path", out _),
            "Bridge save contract changed.");
        var malformed = Snapshot();
        malformed["analysis_id"] = "CANARY-invalid";
        Check((await Save(malformed)).Status == 400, "Invalid snapshot silently fell back to a legacy save.");
        await ThrowsAsync<OperationCanceledException>(() => Save(Snapshot(), new CancellationToken(true)));
        await ExecuteAsync(database, """
            CREATE TRIGGER fail_report BEFORE INSERT ON reports BEGIN SELECT RAISE(ABORT, 'CANARY-private'); END;
            """);
        var failure = await Save(Snapshot());
        Check(failure.Status == 500 && !failure.Payload.GetRawText().Contains("CANARY") &&
              Directory.GetFiles(root, "*", SearchOption.AllDirectories).Length == 1 &&
              await CountAsync(database, "SELECT COUNT(*) FROM patients;") == 1,
            "Bridge leaked internal failure details or left a partial report.");
        Check(await CountAsync(database, """
            SELECT COUNT(*) FROM audit_logs WHERE event_type = 'desktop.bridge_operation'
              AND entity_id = 'report.save' AND outcome IN ('error', 'cancelled');
            """) == 3, "Missing validation, cancellation or error audit.");
        Check(await CountAsync(database, """
            SELECT COUNT(*) FROM audit_logs WHERE detail_json LIKE '%CANARY%' OR entity_id LIKE '%CANARY%';
            """) == 0, "Audit disclosed submitted data.");
    }

    public async Task EngineAsync()
    {
        var (database, store, _) = await CreateAsync();
        var logger = new NullAppLogger();
        var options = PythonEngineOptions.CreateDevelopment(testRoot,
            Environment.GetEnvironmentVariable("GOA_DESKTOP_ENGINE_ROOT") ?? Directory.GetCurrentDirectory());
        await using var engine = new PythonEngineManager(options, logger);
        await using var adapter = new NoDeviceAdapter();
        var dispatcher = new DesktopOperationDispatcher(engine, store, new AuditRepository(database), adapter, null!, "", logger);
        await engine.StartAsync();
        foreach (var task in new[] { "pfs", "pharmacy" })
        {
            var payload = JsonSerializer.SerializeToElement(new
            {
                clinical = new { age = 62, sex = "Female", stage = 3, path_t = 3, path_n = 1, path_m = 0,
                    tumor_location = "Colon Sigmoideum", tumor_morphology = "Adenocarcinoma" },
                metadata = new { task, diagnosis_status = "confirmed_crc", sample_id = "same-label" },
                microbes = new { }, metabolites = new { },
            });
            var analyzed = await dispatcher.HandleAsync(new BridgeRequest("run", "analyze", payload), CancellationToken.None);
            Check(analyzed.Status == 200, $"Engine analysis failed for {task}: {analyzed.Status}.");
            var report = analyzed.Payload.GetProperty("report");
            var saved = await dispatcher.HandleAsync(new BridgeRequest("save", "report.save",
                JsonSerializer.SerializeToElement(new { report })), CancellationToken.None);
            Check(saved.Status == 200 && await CountAsync(database, """
                SELECT COUNT(*) FROM predictions p JOIN samples s ON s.id = p.sample_id
                JOIN reports r ON r.prediction_id = p.id AND r.patient_id = p.patient_id
                WHERE p.id = $id AND EXISTS (SELECT 1 FROM recommendations c WHERE c.prediction_id = p.id)
                  AND CASE json_extract(s.payload_json, '$.metadata.task')
                    WHEN 'pfs' THEN p.risk_score = 63.41
                    WHEN 'pharmacy' THEN p.risk_score IS NULL AND p.risk_level IS NULL END;
                """, report.GetProperty("analysis_id").GetString()) == 1, $"Incorrect persisted {task} report.");
        }
    }

    private static JsonObject Snapshot()
    {
        var report = JsonNode.Parse("""
            {
              "analyzed_at": "2026-12-16T01:23:45.123456+00:00",
              "input_snapshot": {
                "clinical": { "age": 52, "sex": "Female", "name": "CANARY-name" },
                "metadata": { "sample_id": "CANARY-sample", "patient_id": "CANARY-id", "diagnosis_status": "confirmed_crc" },
                "microbes": { "Prevotella": 0.1 }, "metabolites": { "scfa": 0.3 }
              },
              "risk_result": {
                "model_release": "release-v8", "endpoint": "PFS", "prediction_available": true,
                "risk_score": 63.41, "risk_level": "medium", "raw_model_risk": 0.421,
                "pfs_probability": { "36": 0.7 },
                "inference_contract": { "status": "available", "eligibility": { "eligible": true },
                                        "result": { "risk_percentile": 63.41 } }
              },
              "general_risk_result": { "prediction_available": true, "risk_score": 99 },
              "recommendations": [{ "recommendation_id": "repeatable", "category": "review",
                                    "priority": 0.94, "evidence_source_ids": ["source-1"] }]
            }
            """)!.AsObject();
        report["analysis_id"] = Guid.NewGuid().ToString("N");
        report["inference_contract"] = report["risk_result"]!["inference_contract"]!.DeepClone();
        report["pharmacy_assessment"] = new JsonObject { ["recommendations"] = report["recommendations"]!.DeepClone() };
        return report;
    }

    private async Task<(SqliteDatabase, ReportStore, string)> CreateAsync(IAppLogger? logger = null)
    {
        logger ??= new NullAppLogger();
        var directory = Path.Combine(testRoot, Guid.NewGuid().ToString("N"));
        var database = new SqliteDatabase(Path.Combine(directory, "test.db"), logger);
        await database.InitializeAsync();
        var reports = Path.Combine(directory, "reports");
        return (database, new ReportStore(reports, database, logger), reports);
    }

    private static async Task<long> CountAsync(SqliteDatabase database, string sql, string? id = null)
    {
        await using var connection = await database.OpenAsync();
        await using var command = connection.CreateCommand();
        command.CommandText = sql;
        if (id is not null) command.Parameters.AddWithValue("$id", id);
        return Convert.ToInt64(await command.ExecuteScalarAsync());
    }

    private static async Task ExecuteAsync(SqliteDatabase database, string sql)
    {
        await using var connection = await database.OpenAsync();
        await using var command = connection.CreateCommand();
        command.CommandText = sql;
        await command.ExecuteNonQueryAsync();
    }

    private static void Check(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }

    private static async Task ThrowsAsync<T>(Func<Task> action) where T : Exception
    {
        try
        {
            await action();
        }
        catch (T)
        {
            return;
        }
        throw new InvalidOperationException($"Expected {typeof(T).Name}.");
    }
}
