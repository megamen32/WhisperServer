"""JSON-RPC 2.0 dispatch for MCP. Pure: the tool caller is passed in, nothing is read or written."""
from __future__ import annotations

import json
from typing import Any, Callable, Iterable, Optional

DEFAULT_PROTOCOL = "2024-11-05"
SERVER_INFO = {"name": "stt-mcp", "version": "0.1.0"}
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602


def ok_response(request_id: Any, result: Any) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def error_response(request_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def tool_result(payload: dict, is_error: bool = False) -> dict:
    result = {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]}
    if is_error:
        result["isError"] = True
    return result


def initialize_result(params: dict) -> dict:
    requested = params.get("protocolVersion")
    version = requested if isinstance(requested, str) and requested else DEFAULT_PROTOCOL
    return {"protocolVersion": version, "capabilities": {"tools": {}}, "serverInfo": SERVER_INFO}


def dispatch(
    message: Any,
    call_tool: Callable[[str, dict], dict],
    tools: Iterable[dict],
) -> Optional[dict]:
    """Returns the response to send, or None for notifications and stray responses."""
    if not isinstance(message, dict):
        return error_response(None, INVALID_REQUEST, "invalid request")
    if "method" not in message:
        return None
    method = message.get("method")
    if "id" not in message:
        return None
    request_id = message["id"]
    if not isinstance(method, str):
        return error_response(request_id, INVALID_REQUEST, "invalid request")
    params = message.get("params") or {}
    if not isinstance(params, dict):
        return error_response(request_id, INVALID_PARAMS, "params must be an object")
    if method == "initialize":
        return ok_response(request_id, initialize_result(params))
    if method == "ping":
        return ok_response(request_id, {})
    if method == "tools/list":
        return ok_response(request_id, {"tools": list(tools)})
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        known = {tool["name"] for tool in tools}
        if not isinstance(name, str) or name not in known:
            return error_response(request_id, INVALID_PARAMS, "unknown tool")
        if not isinstance(arguments, dict):
            return error_response(request_id, INVALID_PARAMS, "arguments must be an object")
        return ok_response(request_id, call_tool(name, arguments))
    return error_response(request_id, METHOD_NOT_FOUND, "method not found")
