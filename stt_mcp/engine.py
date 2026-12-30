"""OpenAI-compatible transcription engine. Pure request and reply rules, plus the HTTP calls."""
from __future__ import annotations

import http.client
import json
import ssl
import time
import uuid
from typing import Callable, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from jobs import JobError
from multipart import build_body, content_type_header

ATTEMPTS = 3
RETRY_PAUSE_SECONDS = 0.5


class EngineError(JobError):
    def __init__(self, message: str, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


def endpoint_path(base_url: str) -> str:
    return urlsplit(base_url).path.rstrip("/") + "/audio/transcriptions"


def model_for(settings: dict, language: Optional[str]) -> str:
    """The default model knows Russian; other named languages go to other_model."""
    if language and not language.lower().startswith("ru"):
        return settings["other_model"]
    return settings["model"]


def request_fields(model: str, language: Optional[str]) -> List[Tuple[str, str]]:
    fields = [("model", model), ("response_format", "json")]
    if language:
        fields.append(("language", language))
    return fields


def request_headers(content_type: str, key: Optional[str]) -> dict:
    headers = {"Content-Type": content_type, "Accept": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    return headers


def status_problem(status: int) -> Optional[EngineError]:
    if 200 <= status < 300:
        return None
    if status >= 500:
        return EngineError(f"engine error: HTTP {status}", True)
    return EngineError(f"engine rejected the request: HTTP {status}", False)


def reply_text(raw: bytes) -> str:
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise EngineError("engine sent a bad reply", False) from exc
    if not isinstance(data, dict) or not isinstance(data.get("text"), str):
        raise EngineError("engine sent a bad reply", False)
    return data["text"].strip()


def should_retry(attempt: int, error: EngineError) -> bool:
    return error.retryable and attempt < ATTEMPTS


def key_problem(content: str) -> Optional[str]:
    return None if content.strip() else "key file is empty"


def read_key(path: Optional[str]) -> Optional[str]:
    """Effect: reads the bearer key file. The key is never put into an error message."""
    if path is None:
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            content = handle.read()
    except OSError as exc:
        raise EngineError("cannot read key file", False) from exc
    problem = key_problem(content)
    if problem:
        raise EngineError(problem, False)
    return content.strip()


def _read_reply(resp, deadline: float) -> bytes:
    """Effect: reads the whole reply, but never past the deadline."""
    chunks = []
    while True:
        chunk = resp.read1(65536)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)
        if time.monotonic() > deadline:
            raise EngineError("engine reply took too long", True)


def _send_once(base_url: str, body: bytes, headers: dict, timeout: int) -> bytes:
    parts = urlsplit(base_url)
    if parts.scheme == "https":
        conn = http.client.HTTPSConnection(
            parts.hostname, parts.port, timeout=timeout, context=ssl.create_default_context()
        )
    else:
        conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
    try:
        conn.request("POST", endpoint_path(base_url), body=body, headers=headers)
        resp = conn.getresponse()
        raw = _read_reply(resp, time.monotonic() + timeout)
        problem = status_problem(resp.status)
        if problem is not None:
            raise problem
        return raw
    except (OSError, http.client.HTTPException) as exc:
        raise EngineError("engine unreachable", True) from exc
    finally:
        conn.close()


Sender = Callable[[str, bytes, dict, int], bytes]


def transcribe_part(
    settings: dict,
    data: bytes,
    language: Optional[str],
    key: Optional[str],
    send: Sender = _send_once,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Effect: sends one audio part; retries connection errors and 5xx answers."""
    boundary = uuid.uuid4().hex
    body = build_body(
        boundary,
        request_fields(model_for(settings, language), language),
        "part.mp3",
        "audio/mpeg",
        data,
    )
    headers = request_headers(content_type_header(boundary), key)
    attempt = 1
    while True:
        try:
            return reply_text(send(settings["base_url"], body, headers, settings["request_timeout"]))
        except EngineError as error:
            if not should_retry(attempt, error):
                raise
            sleep(RETRY_PAUSE_SECONDS * attempt)
            attempt += 1
