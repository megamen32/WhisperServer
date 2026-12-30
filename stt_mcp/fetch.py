"""Download a link safely. Pure checks come from netsafe; this module does DNS, the pinned
connection (no second lookup), redirects and the streamed write to disk."""
from __future__ import annotations

import http.client
import socket
import ssl
import time
from typing import Optional, Sequence, Tuple

from jobs import JobError
from netsafe import (
    HttpTarget,
    UrlError,
    addresses_allowed,
    addresses_from_infos,
    parse_http_url,
    redirect_target,
)

REDIRECT_CODES = (301, 302, 303, 307, 308)
CHUNK_BYTES = 65536
USER_AGENT = "stt-mcp/0.1"
HTML_MESSAGE = "the link gives a web page, not an audio file; pass a direct file link"
TOO_LARGE_MESSAGE = "file is larger than max_bytes"
PRIVATE_MESSAGE = "the link points to a private or local address; not allowed"


def response_problem(
    content_type: Optional[str], content_length: Optional[str], max_bytes: int
) -> Optional[str]:
    mime = (content_type or "").split(";", 1)[0].strip().lower()
    if mime in ("text/html", "application/xhtml+xml"):
        return HTML_MESSAGE
    if content_length is not None:
        try:
            declared = int(content_length)
        except ValueError:
            return None
        if declared > max_bytes:
            return TOO_LARGE_MESSAGE
    return None


def length_problem(content_length: Optional[str], received: int) -> Optional[str]:
    try:
        declared = int(content_length) if content_length is not None else None
    except ValueError:
        return None
    if declared is not None and received < declared:
        return "download was cut off; try again"
    return None


def _connect_first(addresses: Sequence[str], port: int, timeout: float) -> socket.socket:
    for address in addresses:
        try:
            return socket.create_connection((address, port), timeout=timeout)
        except OSError:
            continue
    raise JobError("cannot connect to the link's server")


class _PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, host: str, port: int, addresses: Sequence[str], timeout: float) -> None:
        super().__init__(host, port, timeout=timeout)
        self._addresses = list(addresses)

    def connect(self) -> None:
        self.sock = _connect_first(self._addresses, self.port, self.timeout)


class _PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host: str, port: int, addresses: Sequence[str], timeout: float) -> None:
        super().__init__(host, port, timeout=timeout, context=ssl.create_default_context())
        self._addresses = list(addresses)

    def connect(self) -> None:
        raw = _connect_first(self._addresses, self.port, self.timeout)
        self.sock = self._context.wrap_socket(raw, server_hostname=self.host)


def resolve_host(host: str, port: int) -> list:
    """Effect: DNS lookup. Returns unique IP texts."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as exc:
        raise JobError("cannot resolve the link's host") from exc
    return addresses_from_infos(infos)


def _open(target: HttpTarget, addresses: Sequence[str], timeout: float):
    if target.scheme == "https":
        conn = _PinnedHTTPS(target.host, target.port, addresses, timeout)
    else:
        conn = _PinnedHTTP(target.host, target.port, addresses, timeout)
    conn.request(
        "GET",
        target.path,
        headers={"User-Agent": USER_AGENT, "Accept": "*/*", "Accept-Encoding": "identity"},
    )
    return conn, conn.getresponse()


def _save_body(resp, dest: str, max_bytes: int, deadline: float) -> None:
    declared = resp.getheader("Content-Length")
    total = 0
    with open(dest, "wb") as out:
        while True:
            chunk = resp.read1(CHUNK_BYTES)
            if not chunk:
                break
            if time.monotonic() > deadline:
                raise JobError("download took too long")
            total += len(chunk)
            if total > max_bytes:
                raise JobError(TOO_LARGE_MESSAGE)
            out.write(chunk)
    problem = length_problem(declared, total)
    if problem:
        raise JobError(problem)


def download(
    url: str, dest: str, max_bytes: int, allow: Sequence[str], timeout: float
) -> None:
    """Effect: fetches url into dest, re-checking every redirect hop."""
    current = url
    hops = 0
    while True:
        try:
            target = parse_http_url(current)
        except UrlError as exc:
            raise JobError(str(exc)) from exc
        addresses = resolve_host(target.host, target.port)
        if not addresses_allowed(addresses, target.host, allow):
            raise JobError(PRIVATE_MESSAGE)
        conn = None
        try:
            conn, resp = _open(target, addresses, timeout)
            if resp.status in REDIRECT_CODES:
                try:
                    current = redirect_target(current, resp.getheader("Location"), hops)
                except UrlError as exc:
                    raise JobError(str(exc)) from exc
                hops += 1
                continue
            if resp.status != 200:
                raise JobError(f"download failed: HTTP {resp.status}")
            problem = response_problem(
                resp.getheader("Content-Type"), resp.getheader("Content-Length"), max_bytes
            )
            if problem:
                raise JobError(problem)
            _save_body(resp, dest, max_bytes, time.monotonic() + timeout)
            return
        except (OSError, http.client.HTTPException) as exc:
            raise JobError("download failed: connection error") from exc
        finally:
            if conn is not None:
                conn.close()
