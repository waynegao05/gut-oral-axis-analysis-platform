using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using GutOralAxis.Core.Logging;
using GutOralAxis.Core.Messaging;
using GutOralAxis.Desktop;
using GutOralAxis.Infrastructure.Database;
using GutOralAxis.Infrastructure.Devices;
using GutOralAxis.Infrastructure.Engine;
using GutOralAxis.Infrastructure.Reports;

internal sealed class OralAxisTests(string testRoot) : IWindowSystemServices
{
    private string? exported;

    public async Task RunAsync()
    {
        var logger = new NullAppLogger();
        var database = new SqliteDatabase(Path.Combine(testRoot, "oral-axis.db"), logger);
        await database.InitializeAsync();
        var reports = new ReportStore(Path.Combine(testRoot, "oral-reports"), database, logger);
        var options = PythonEngineOptions.CreateDevelopment(testRoot,
            Environment.GetEnvironmentVariable("GOA_DESKTOP_ENGINE_ROOT") ?? Directory.GetCurrentDirectory());
        await using var engine = new PythonEngineManager(options, logger);
        await using var adapter = new NoDeviceAdapter();
        var router = new BridgeRouter(new DesktopOperationDispatcher(
            engine, reports, new AuditRepository(database), adapter, this, "", logger));

        async Task<JsonElement> Send(string operation, string? body = null, int expected = 200)
        {
            var id = Guid.NewGuid().ToString("N");
            var prefix = $$"""{"type":"goa.request","version":1,"requestId":"{{id}}","operation":""";
            var message = prefix + JsonSerializer.Serialize(operation) + (body is null ? "}" : ",\"payload\":" + body + "}");
            var reply = JsonElement.Parse(await router.RouteAsync(message, CancellationToken.None));
            var status = reply.GetProperty("status").GetInt32();
            Check(reply.GetProperty("requestId").GetString() == id && status == expected,
                $"{operation}: expected correlated {expected}, received {status}.");
            return reply.GetProperty("payload");
        }

        foreach (var operation in new[] { "oralAxis.schema", "oralAxis.examples", "oralAxis.analyze" })
        {
            var offline = await Send(operation, operation == "oralAxis.analyze" ? """{"genus":[1]}""" : null, 503);
            Check(offline.GetProperty("error_code").GetString() == "PYTHON_ENGINE_OFFLINE", "Engine bypassed.");
        }

        var result = JsonElement.Parse("""{"oral_axis_result":{"samples":[{"sample_id":"PRIVATE-1"}]}}""");
        if (Environment.GetEnvironmentVariable("GOA_TEST_ORAL_AXIS") == "1")
        {
            await engine.StartAsync();
            var schema = await Send("oralAxis.schema");
            const int limit = 16 * 1024 * 1024;
            Check(schema.GetProperty("model_release").GetString() == "phase15-oral-research" &&
                schema.GetProperty("folds").GetInt32() == 25 && schema.GetProperty("max_request_bytes").GetInt32() == limit,
                "Incorrect oral research schema.");
            Check(schema.GetProperty("available").GetBoolean(), "Phase 15 research bundle unavailable.");
            var examples = (await Send("oralAxis.examples")).GetProperty("examples").EnumerateArray()
                .ToDictionary(item => item.GetProperty("id").GetString()!, item => item.GetProperty("payload"));
            foreach (var (id, mode) in new[] { ("stat_low", "stat"), ("stat_high", "stat"), ("native", "native"), ("paired", "paired") })
            {
                var panel = examples[id].GetRawText();
                if (id == "stat_low")
                {
                    // Match JSON.stringify's escaped quotes. A second .NET encoding pass would exceed 16 MiB.
                    var file = JsonSerializer.Serialize(new { format = "json", content = panel },
                        new JsonSerializerOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping });
                    panel = file.Insert(file.Length - 2, new string(' ', limit - Encoding.UTF8.GetByteCount(file)));
                }
                else if (id == "native")
                {
                    panel = JsonSerializer.Serialize(new { files = new[] { new { name = "面板.json", content = panel } } });
                }
                result = await Send("oralAxis.analyze", panel);
                var axis = result.GetProperty("oral_axis_result");
                var sample = axis.GetProperty("samples")[0];
                Check(axis.GetProperty("model_release").GetString() == "phase15-oral-research" &&
                    axis.GetProperty("mode").GetString() == mode && axis.GetProperty("folds").GetInt32() == 25 &&
                    axis.GetProperty("synthetic").GetBoolean() && !string.IsNullOrWhiteSpace(axis.GetProperty("boundary").GetString()) &&
                    sample.GetProperty("top_genera").ValueKind == JsonValueKind.Array &&
                    sample.GetProperty("coverage").GetProperty("strict_total").GetInt32() == 140,
                    $"Invalid {id} result.");
                var models = sample.GetProperty("models");
                foreach (var name in new[] { "A1", "O", "Oeq", "Oraw", "S", "M", "Moff" })
                {
                    if (mode != "paired" && name is "M" or "Moff") continue;
                    var model = models.GetProperty(name);
                    Check(model.GetProperty("positive_votes").GetInt32() is >= 0 and <= 25 &&
                        double.IsFinite(model.GetProperty("mean_margin_sd").GetDouble()) &&
                        model.GetProperty("positive").ValueKind is JsonValueKind.True or JsonValueKind.False,
                        $"Invalid {id}/{name} vote.");
                }
                Console.WriteLine($"  PASS oralAxis {id} ({Encoding.UTF8.GetByteCount(panel)} bytes)");
            }

            const int count = 32;
            var paired = examples["paired"];
            var batch = JsonSerializer.Serialize(new
            {
                site = "Y", same_subject = true, synthetic = true,
                sample_ids = Enumerable.Range(1, count).Select(i => $"测试-{i}"),
                genus = Enumerable.Repeat(paired.GetProperty("genus"), count),
                fine = Enumerable.Repeat(paired.GetProperty("fine"), count),
                local = Enumerable.Repeat(paired.GetProperty("local"), count),
                stool_genus = Enumerable.Repeat(paired.GetProperty("stool_genus"), count),
                stool_local = Enumerable.Repeat(paired.GetProperty("stool_local"), count),
            });
            Check(Encoding.UTF8.GetByteCount(batch) > BridgeRequestParser.MaxMessageBytes, "Batch no longer tests large arrays.");
            result = await Send("oralAxis.analyze", batch);
            var samples = result.GetProperty("oral_axis_result").GetProperty("samples");
            Check(samples.GetArrayLength() == count && samples[count - 1].GetProperty("sample_id").GetString() == $"测试-{count}",
                "Paired batch was truncated or altered.");
            Console.WriteLine($"  PASS oralAxis {count}-row paired batch ({Encoding.UTF8.GetByteCount(batch)} bytes)");

            var invalid = await Send("oralAxis.analyze", "{}", 400);
            Check(invalid.GetProperty("error_code").GetString() == "INVALID_INPUT", "Engine error lost.");
        }

        await using var connection = await database.OpenAsync();
        await using var command = connection.CreateCommand();
        command.CommandText = """
            SELECT (SELECT COUNT(*) FROM audit_logs) + (SELECT COUNT(*) FROM patients)
                 + (SELECT COUNT(*) FROM samples) + (SELECT COUNT(*) FROM test_results)
                 + (SELECT COUNT(*) FROM predictions) + (SELECT COUNT(*) FROM recommendations)
                 + (SELECT COUNT(*) FROM reports);
            """;
        Check(Convert.ToInt64(await command.ExecuteScalarAsync()) == 0 && exported is null,
            "A research request was persisted or auto-exported.");

        var saved = await Send("file.saveJson", JsonSerializer.Serialize(new { suggested_name = "axis.json", content = result }));
        Check(!saved.GetProperty("cancelled").GetBoolean() && saved.GetProperty("file_name").GetString() == "axis.json" &&
            exported is not null && JsonElement.DeepEquals(JsonElement.Parse(exported), result) &&
            (await reports.ListAsync()).Count == 0, "Export changed the result or wrote a clinical report.");
    }

    public Task<SavedHostFile?> SaveJsonAsync(string suggestedName, string content, CancellationToken cancellationToken)
    {
        exported = content;
        return Task.FromResult<SavedHostFile?>(new SavedHostFile(suggestedName));
    }

    public Task<OpenedJsonFile?> OpenJsonAsync(CancellationToken cancellationToken) => throw new NotSupportedException();
    public Task<SavedHostFile?> ExportPdfAsync(CancellationToken cancellationToken) => throw new NotSupportedException();
    public Task PrintAsync(CancellationToken cancellationToken) => throw new NotSupportedException();

    private static void Check(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
