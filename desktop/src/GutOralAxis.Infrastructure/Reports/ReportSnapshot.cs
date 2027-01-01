using System.Text.Json;
using System.Text.Json.Nodes;
using GutOralAxis.Infrastructure.Database;

namespace GutOralAxis.Infrastructure.Reports;

internal sealed record ReportSnapshot(
    JsonElement Report,
    PatientRecord? NewPatient,
    AnalysisPersistenceRequest Analysis)
{
    public static ReportSnapshot? Read(JsonElement report, string? patientId)
    {
        if (report.ValueKind != JsonValueKind.Object)
        {
            throw new InvalidDataException("Expected a structured report.");
        }
        if (!report.TryGetProperty("input_snapshot", out var input))
        {
            return null; // Reports from before the snapshot contract are file-only.
        }

        var time = Field(report, "analyzed_at");
        var clinical = Field(input, "clinical");
        var metadata = Field(input, "metadata");
        var risk = Field(report, "risk_result");
        if (!Guid.TryParseExact(Text(report, "analysis_id"), "N", out var analysisId) || analysisId == Guid.Empty ||
            time.ValueKind != JsonValueKind.String || !time.TryGetDateTimeOffset(out var analyzedAt) ||
            !(time.GetString()!.EndsWith('Z') || time.GetString()!.EndsWith("+00:00", StringComparison.Ordinal)) ||
            clinical.ValueKind != JsonValueKind.Object || risk.ValueKind != JsonValueKind.Object ||
            metadata.ValueKind is not (JsonValueKind.Object or JsonValueKind.Undefined))
        {
            throw new InvalidDataException("Invalid analysis snapshot.");
        }

        // Only the host can supply an existing patient key. Sample labels stay in the snapshot.
        PatientRecord? patient = null;
        if (patientId is null)
        {
            var age = Field(clinical, "age");
            int? years = age.ValueKind == JsonValueKind.Number && age.TryGetDouble(out var value) &&
                value is >= 18 and <= 75 && double.IsInteger(value) ? (int)value : null;
            patientId = NewId();
            patient = new PatientRecord(patientId, null, years, Text(clinical, "sex"), analyzedAt, analyzedAt);
        }

        var tests = new List<TestResultDraft>();
        foreach (var name in new[] { "clinical", "microbes", "metabolites" })
        {
            if (!input.TryGetProperty(name, out var section))
            {
                continue;
            }
            if (section.ValueKind != JsonValueKind.Object)
            {
                throw new InvalidDataException("Invalid test result section.");
            }
            if (section.EnumerateObject().Any())
            {
                tests.Add(new TestResultDraft(NewId(), name, section));
            }
        }

        var contract = Field(report, "inference_contract");
        var model = Text(risk, "model_release") ?? Text(risk, "model_version") ??
            Text(Field(risk, "inference_contract"), "model_id") ?? Text(contract, "model_id") ??
            Text(risk, "backend") ?? "unknown";
        double? score = null;
        string? level = null;
        if (Field(risk, "prediction_available").ValueKind == JsonValueKind.True &&
            Text(metadata, "task") != "pharmacy" && Text(risk, "not_available_reason") is null &&
            Text(risk, "risk_level") != "not_available" && Text(risk, "model_variant") != "not_calculated" &&
            AllowsPrediction(contract) && AllowsPrediction(Field(risk, "inference_contract")))
        {
            var number = Field(risk, "risk_score");
            if (number.ValueKind != JsonValueKind.Number || !number.TryGetDouble(out var value) ||
                !double.IsFinite(value) || value is < 0 or > 100)
            {
                throw new InvalidDataException("Invalid risk score.");
            }
            score = value;
            level = Text(risk, "risk_level");
        }
        else
        {
            // Withholding applies to both SQL and the saved JSON, including stale contract copies.
            var json = JsonObject.Create(report)!;
            var result = json["risk_result"]!.AsObject();
            result["prediction_available"] = false;
            result["risk_level"] = "not_available";
            ClearScores(result);
            foreach (var owner in new[] { json, result })
            {
                if (owner["inference_contract"] is JsonObject copy)
                {
                    copy["status"] = "not_available";
                    if (copy["result"] is JsonObject values)
                    {
                        ClearScores(values);
                    }
                }
            }
            report = JsonSerializer.SerializeToElement(json);
            risk = report.GetProperty("risk_result");
        }

        var analysis = new AnalysisPersistenceRequest(
            patientId, NewId(), Text(metadata, "sample_type") ?? "unspecified", null, null, input, tests,
            new PredictionDraft(analysisId.ToString("N"), model, score, level, risk),
            Recommendations(report), analyzedAt);
        return new ReportSnapshot(report, patient, analysis);
    }

    private static bool AllowsPrediction(JsonElement contract) =>
        contract.ValueKind == JsonValueKind.Undefined ||
        (contract.ValueKind == JsonValueKind.Object && Text(contract, "status") is null or "available" &&
         Field(Field(contract, "eligibility"), "eligible").ValueKind is JsonValueKind.Undefined or JsonValueKind.True);

    private static void ClearScores(JsonObject result)
    {
        foreach (var name in new[] { "risk_score", "risk_percentile", "raw_model_risk", "pfs_probability", "progression_probability" })
        {
            if (result[name] is JsonObject horizons)
            {
                foreach (var key in horizons.Select(pair => pair.Key).ToArray())
                {
                    horizons[key] = null;
                }
            }
            else if (result[name] is not null)
            {
                result[name] = null;
            }
        }
    }

    private static List<RecommendationDraft> Recommendations(JsonElement report)
    {
        if (!report.TryGetProperty("recommendations", out var cards))
        {
            cards = Field(Field(report, "pharmacy_assessment"), "recommendations");
        }
        if (cards.ValueKind == JsonValueKind.Undefined)
        {
            return [];
        }
        if (cards.ValueKind != JsonValueKind.Array)
        {
            throw new InvalidDataException("Expected a recommendation list.");
        }

        var recommendations = new List<RecommendationDraft>();
        foreach (var card in cards.EnumerateArray())
        {
            if (card.ValueKind != JsonValueKind.Object)
            {
                throw new InvalidDataException("Invalid recommendation.");
            }
            var priority = Field(card, "priority");
            recommendations.Add(new RecommendationDraft(
                NewId(), Text(card, "category") ?? "uncategorized",
                priority.ValueKind == JsonValueKind.Number ? priority.GetRawText() : Text(card, "priority"), card));
        }
        return recommendations;
    }

    private static string NewId() => Guid.NewGuid().ToString("N");

    private static JsonElement Field(JsonElement obj, string name) =>
        obj.ValueKind == JsonValueKind.Object && obj.TryGetProperty(name, out var field) ? field : default;

    private static string? Text(JsonElement obj, string name) =>
        Field(obj, name) is { ValueKind: JsonValueKind.String } field && !string.IsNullOrWhiteSpace(field.GetString())
            ? field.GetString() : null;
}
