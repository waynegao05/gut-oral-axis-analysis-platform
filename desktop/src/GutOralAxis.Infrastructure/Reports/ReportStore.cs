using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using GutOralAxis.Core.Logging;
using GutOralAxis.Core.Messaging;
using GutOralAxis.Core.Security;
using GutOralAxis.Infrastructure.Database;
using Microsoft.Data.Sqlite;

namespace GutOralAxis.Infrastructure.Reports;

public sealed record StoredReport(
    string Id,
    string DisplayName,
    string FullPath,
    string Sha256,
    DateTimeOffset CreatedUtc);

public sealed class ReportStore(
    string reportRoot,
    SqliteDatabase database,
    IAppLogger logger)
{
    private readonly string reportRoot = Path.GetFullPath(reportRoot);

    public async Task<StoredReport> SaveJsonAsync(
        JsonElement report,
        string requestedName,
        string? patientId = null,
        string? predictionId = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var snapshot = ReportSnapshot.Read(report, patientId);
        if (snapshot is not null && predictionId is not null && predictionId != snapshot.Analysis.Prediction.Id)
        {
            throw new InvalidDataException("Conflicting prediction reference.");
        }

        var id = Guid.NewGuid().ToString("N");
        var createdUtc = DateTimeOffset.UtcNow;
        var safeName = PathPolicy.SafeFileName(requestedName, ".json");
        var relativePath = Path.Combine(createdUtc.ToString("yyyy"), createdUtc.ToString("MM"), $"{id}-{safeName}");
        var fullPath = PathPolicy.ResolveWithin(reportRoot, relativePath);
        var json = JsonSerializer.Serialize(snapshot?.Report ?? report, new JsonSerializerOptions(BridgeJson.Options)
        {
            WriteIndented = true,
        }) + Environment.NewLine;
        var bytes = Encoding.UTF8.GetBytes(json);
        var digest = Convert.ToHexStringLower(SHA256.HashData(bytes));
        var stored = new StoredReport(id, safeName, fullPath, digest, createdUtc);

        // A transaction is rolled back on disposal. Only remove files created by this attempt.
        string? uncommittedPath = null;
        try
        {
            var directory = Directory.CreateDirectory(Path.GetDirectoryName(fullPath)!);
            var temporaryPath = Path.Combine(directory.FullName, $"{id}.tmp");
            await using (var stream = new FileStream(temporaryPath, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                uncommittedPath = temporaryPath;
                await stream.WriteAsync(bytes, cancellationToken).ConfigureAwait(false);
            }

            await using var connection = await database.OpenAsync(cancellationToken).ConfigureAwait(false);
            await using var transaction = (SqliteTransaction)await connection
                .BeginTransactionAsync(cancellationToken).ConfigureAwait(false);
            if (snapshot is not null)
            {
                predictionId = snapshot.Analysis.Prediction.Id;
                var previous = await FindRetryAsync(connection, transaction, predictionId, patientId, digest,
                    cancellationToken).ConfigureAwait(false);
                if (previous is not null)
                {
                    return previous;
                }
                if (snapshot.NewPatient is { } patient)
                {
                    await PatientRepository.WriteAsync(connection, transaction, patient, updateExisting: false,
                        cancellationToken).ConfigureAwait(false);
                }
                patientId = snapshot.Analysis.PatientId;
                await AnalysisRepository.InsertAsync(connection, transaction, snapshot.Analysis, cancellationToken)
                    .ConfigureAwait(false);
            }
            else if (predictionId is not null)
            {
                // The two legacy foreign keys alone do not ensure the same patient owns both.
                await using var owner = connection.CreateCommand();
                owner.Transaction = transaction;
                owner.CommandText = "SELECT patient_id FROM predictions WHERE id = $id;";
                owner.Parameters.AddWithValue("$id", predictionId);
                if (await owner.ExecuteScalarAsync(cancellationToken).ConfigureAwait(false) is not string existingId ||
                    (patientId is not null && patientId != existingId))
                {
                    throw new InvalidDataException("Invalid patient and prediction reference.");
                }
                patientId = existingId;
            }

            await InsertReportAsync(connection, transaction, stored, relativePath, patientId, predictionId,
                cancellationToken).ConfigureAwait(false);
            await AuditRepository.InsertAsync(connection, transaction, "report.saved", "success", null, "report", id,
                JsonSerializer.SerializeToElement(new { operation = "report.save", status = 200, linked = predictionId is not null }),
                cancellationToken).ConfigureAwait(false);

            cancellationToken.ThrowIfCancellationRequested();
            File.Move(temporaryPath, fullPath);
            uncommittedPath = fullPath;
            await transaction.CommitAsync(cancellationToken).ConfigureAwait(false);
            uncommittedPath = null;
        }
        finally
        {
            if (uncommittedPath is not null)
            {
                try
                {
                    File.Delete(uncommittedPath);
                }
                catch (Exception error) when (error is IOException or UnauthorizedAccessException)
                {
                    TryLog(() => logger.Warning("report.cleanup_failed", $"Could not remove uncommitted report. report_id={id}"));
                }
            }
        }

        TryLog(() => logger.Information("report.saved", $"Structured report saved. report_id={id}"));
        return stored;
    }

    private static void TryLog(Action write)
    {
        try
        {
            write();
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            // A diagnostic log failure must not change the outcome of the database transaction.
        }
    }

    private async Task<StoredReport?> FindRetryAsync(
        SqliteConnection connection,
        SqliteTransaction transaction,
        string analysisId,
        string? patientId,
        string digest,
        CancellationToken cancellationToken)
    {
        await using var command = connection.CreateCommand();
        command.Transaction = transaction;
        command.CommandText = """
            SELECT r.id, r.display_name, r.relative_path, r.sha256, r.created_utc, p.patient_id
            FROM predictions p LEFT JOIN reports r
                ON r.patient_id = p.patient_id AND r.prediction_id = p.id AND r.sha256 = $digest
            WHERE p.id = $analysisId LIMIT 1;
            """;
        command.Parameters.AddWithValue("$analysisId", analysisId);
        command.Parameters.AddWithValue("$digest", digest);
        await using var reader = await command.ExecuteReaderAsync(cancellationToken).ConfigureAwait(false);
        if (!await reader.ReadAsync(cancellationToken).ConfigureAwait(false))
        {
            return null;
        }
        if (reader.IsDBNull(0) || (patientId is not null && patientId != reader.GetString(5)))
        {
            throw new InvalidDataException("Analysis identifier already belongs to a different record.");
        }
        var previous = ReadReport(reader);
        await using var file = File.OpenRead(previous.FullPath);
        var hash = await SHA256.HashDataAsync(file, cancellationToken).ConfigureAwait(false);
        if (Convert.ToHexStringLower(hash) != digest)
        {
            throw new IOException("Stored report integrity check failed.");
        }
        return previous;
    }

    private static async Task InsertReportAsync(
        SqliteConnection connection,
        SqliteTransaction transaction,
        StoredReport stored,
        string relativePath,
        string? patientId,
        string? predictionId,
        CancellationToken cancellationToken)
    {
        await using var command = connection.CreateCommand();
        command.Transaction = transaction;
        command.CommandText = """
            INSERT INTO reports(
                id, patient_id, prediction_id, display_name, relative_path, sha256, created_utc)
            VALUES($id, $patientId, $predictionId, $displayName, $relativePath, $sha256, $createdUtc);
            """;
        command.Parameters.AddWithValue("$id", stored.Id);
        command.Parameters.AddWithValue("$patientId", (object?)patientId ?? DBNull.Value);
        command.Parameters.AddWithValue("$predictionId", (object?)predictionId ?? DBNull.Value);
        command.Parameters.AddWithValue("$displayName", stored.DisplayName);
        command.Parameters.AddWithValue("$relativePath", relativePath.Replace('\\', '/'));
        command.Parameters.AddWithValue("$sha256", stored.Sha256);
        command.Parameters.AddWithValue("$createdUtc", stored.CreatedUtc.ToString("O"));
        await command.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);
    }

    public async Task<IReadOnlyList<StoredReport>> ListAsync(
        int limit = 100,
        CancellationToken cancellationToken = default)
    {
        if (limit is < 1 or > 1_000)
        {
            throw new ArgumentOutOfRangeException(nameof(limit));
        }

        await using var connection = await database.OpenAsync(cancellationToken).ConfigureAwait(false);
        await using var command = connection.CreateCommand();
        command.CommandText = """
            SELECT id, display_name, relative_path, sha256, created_utc
            FROM reports ORDER BY created_utc DESC LIMIT $limit;
            """;
        command.Parameters.AddWithValue("$limit", limit);
        var reports = new List<StoredReport>();
        await using var reader = await command.ExecuteReaderAsync(cancellationToken).ConfigureAwait(false);
        while (await reader.ReadAsync(cancellationToken).ConfigureAwait(false))
        {
            reports.Add(ReadReport(reader));
        }
        return reports;
    }

    private StoredReport ReadReport(SqliteDataReader reader) => new(
        reader.GetString(0),
        reader.GetString(1),
        PathPolicy.ResolveWithin(reportRoot, reader.GetString(2).Replace('/', Path.DirectorySeparatorChar)),
        reader.GetString(3),
        DateTimeOffset.Parse(reader.GetString(4)));
}
