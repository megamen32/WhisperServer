"""Pure multipart/form-data body builder. The boundary is chosen by the caller."""
from __future__ import annotations

import re
from typing import Sequence, Tuple

_BOUNDARY_RE = re.compile(r"[A-Za-z0-9]{8,70}")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def content_type_header(boundary: str) -> str:
    return f"multipart/form-data; boundary={boundary}"


def build_body(
    boundary: str,
    fields: Sequence[Tuple[str, str]],
    file_name: str,
    file_type: str,
    file_bytes: bytes,
) -> bytes:
    if not _BOUNDARY_RE.fullmatch(boundary):
        raise ValueError("bad boundary")
    if boundary.encode("ascii") in file_bytes:
        raise ValueError("boundary occurs in the file")
    if not _TOKEN_RE.fullmatch(file_name) or not _TOKEN_RE.fullmatch(file_type.replace("/", "_")):
        raise ValueError("bad file name or type")
    marker = f"--{boundary}\r\n".encode("ascii")
    out = bytearray()
    for name, value in fields:
        if not _TOKEN_RE.fullmatch(name) or "\r" in value or "\n" in value:
            raise ValueError("bad form field")
        out += marker
        out += f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("ascii")
        out += value.encode("utf-8") + b"\r\n"
    out += marker
    out += (
        f'Content-Disposition: form-data; name="file"; filename="{file_name}"\r\n'
        f"Content-Type: {file_type}\r\n\r\n"
    ).encode("ascii")
    out += file_bytes + b"\r\n"
    out += f"--{boundary}--\r\n".encode("ascii")
    return bytes(out)
