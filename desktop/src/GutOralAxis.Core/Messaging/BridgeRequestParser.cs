using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;

namespace GutOralAxis.Core.Messaging;

public static class BridgeRequestParser
{
    public const int MaxMessageBytes = 2 * 1024 * 1024;
    public const int MaxOralAxisPayloadBytes = 16 * 1024 * 1024;
    private const int MaxEnvelopeBytes = 1024;
    private const int MaxRequestIdLength = 128;

    public static int MaxPayloadBytes(string? operation) =>
        operation == "oralAxis.analyze" ? MaxOralAxisPayloadBytes : MaxMessageBytes;

    public static bool TryParse(
        string json,
        out BridgeRequest? request,
        out BridgeResponse? error)
    {
        request = null;
        error = null;
        if (string.IsNullOrWhiteSpace(json))
        {
            error = BridgeResponse.Error("unknown", 400, "INVALID_MESSAGE", "桌面消息不能为空。");
            return false;
        }

        var messageBytes = Encoding.UTF8.GetByteCount(json);
        try
        {
            if (messageBytes > MaxOralAxisPayloadBytes + MaxEnvelopeBytes)
            {
                error = TooLarge(ReadRequestIdPrefix(json));
                return false;
            }

            // Keep the parsed payload alive without cloning a large numeric panel.
            var root = JsonElement.Parse(
                json,
                new JsonDocumentOptions { MaxDepth = 64, CommentHandling = JsonCommentHandling.Disallow });
            if (root.ValueKind != JsonValueKind.Object)
            {
                error = BridgeResponse.Error("unknown", 400, "INVALID_MESSAGE", "桌面消息必须是 JSON 对象。");
                return false;
            }

            var requestId = ReadString(root, "requestId");
            if (!IsValidRequestId(requestId))
            {
                error = BridgeResponse.Error("unknown", 400, "INVALID_REQUEST_ID", "桌面请求 ID 不合法。");
                return false;
            }

            if (ReadString(root, "type") != "goa.request" || ReadInt(root, "version") != 1)
            {
                error = BridgeResponse.Error(requestId!, 400, "UNSUPPORTED_PROTOCOL", "桌面消息协议版本不受支持。");
                return false;
            }

            var operation = ReadString(root, "operation");
            var hasPayload = root.TryGetProperty("payload", out var payload);
            if (messageBytes > MaxMessageBytes)
            {
                // Count the exact bytes sent to the Engine. Envelope space is not extra body capacity.
                var limit = MaxPayloadBytes(operation);
                var payloadBytes = hasPayload ? JsonMarshal.GetRawUtf8Value(payload).Length : 0;
                if (limit == MaxMessageBytes || payloadBytes > limit || messageBytes - payloadBytes > MaxEnvelopeBytes)
                {
                    error = TooLarge(requestId!);
                    return false;
                }
            }

            if (operation is null || !BridgeOperationCatalog.IsAllowed(operation))
            {
                error = BridgeResponse.Error(requestId!, 403, "OPERATION_NOT_ALLOWED", "该桌面操作未被允许。");
                return false;
            }

            request = new BridgeRequest(requestId!, operation, hasPayload ? payload : null);
            return true;
        }
        catch (JsonException)
        {
            error = messageBytes > MaxMessageBytes
                ? TooLarge("unknown")
                : BridgeResponse.Error("unknown", 400, "INVALID_JSON", "桌面消息不是有效 JSON。");
            return false;
        }
    }

    private static BridgeResponse TooLarge(string requestId) =>
        BridgeResponse.Error(requestId, 413, "REQUEST_TOO_LARGE", "提交的数据超过桌面消息大小限制。");

    // WebViewTransport writes the ID before the payload. Correlate 413 without parsing an unbounded body.
    private static string ReadRequestIdPrefix(string json)
    {
        var prefix = Encoding.UTF8.GetBytes(json[..MaxEnvelopeBytes]);
        var reader = new Utf8JsonReader(prefix, isFinalBlock: false, state: default);
        while (reader.Read())
        {
            if (reader.CurrentDepth == 1 && reader.TokenType == JsonTokenType.PropertyName &&
                reader.ValueTextEquals("requestId"u8) && reader.Read() &&
                reader.TokenType == JsonTokenType.String && !reader.ValueIsEscaped)
            {
                var id = reader.GetString();
                return IsValidRequestId(id) ? id! : "unknown";
            }
        }
        return "unknown";
    }

    private static string? ReadString(JsonElement element, string name) =>
        element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String
            ? value.GetString()
            : null;

    private static int? ReadInt(JsonElement element, string name) =>
        element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number
            && value.TryGetInt32(out var result)
            ? result
            : null;

    private static bool IsValidRequestId(string? value)
    {
        if (string.IsNullOrWhiteSpace(value) || value.Length > MaxRequestIdLength)
        {
            return false;
        }

        return value.All(character =>
            char.IsAsciiLetterOrDigit(character) || character is '-' or '_' or '.');
    }
}
