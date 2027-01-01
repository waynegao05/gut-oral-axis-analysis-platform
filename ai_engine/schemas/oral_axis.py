"""HTTP request handling shared by Flask and FastAPI, without API dependencies."""

from __future__ import annotations

import json
from typing import Any, NoReturn

from ai_engine.errors import InvalidInputError, RequestTooLargeError


def oral_axis_max_bytes() -> int:
    try:
        from src.oral_axis_phase15_bridge import MAX_REQUEST_BYTES
    except ImportError:
        # Keep the availability endpoint usable without the optional release.
        return 16 * 1024 * 1024
    return MAX_REQUEST_BYTES


def check_oral_axis_size(size: int, limit: int) -> None:
    if size > limit:
        raise RequestTooLargeError(
            f"口腔菌群研究请求不能超过 {limit / (1024 * 1024):g} MiB，请减小文件或分批提交。"
        )


def _distinct_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # A normal JSON decoder silently overwrites duplicate feature IDs.
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise InvalidInputError("JSON 中有重复的字段或特征编号。")
    return fields


def _invalid_constant(value: str) -> NoReturn:
    raise InvalidInputError(f"JSON 中不能使用 {value}，请提供有限数值。")


def oral_axis_payload(body: bytes | bytearray, content_type: str) -> dict[str, Any]:
    media_type = content_type.partition(";")[0].strip().lower()
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidInputError("请求内容需要使用 UTF-8 编码。") from exc

    if media_type in {"text/csv", "text/tab-separated-values"}:
        return {"format": "csv" if media_type == "text/csv" else "tsv", "content": text}

    try:
        payload = json.loads(text, object_pairs_hook=_distinct_fields, parse_constant=_invalid_constant)
    except (ValueError, RecursionError) as exc:
        raise InvalidInputError("请提交有效的 JSON 对象，或使用 CSV、TSV 文本格式。") from exc
    if not isinstance(payload, dict):
        raise InvalidInputError("输入必须是 JSON 对象。")
    return payload
