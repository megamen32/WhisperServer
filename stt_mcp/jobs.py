"""Job rules as pure functions: ids, status decisions, paging, results, expiry."""
from __future__ import annotations

import re
from typing import Any, Iterable, List, Optional, Tuple

PAGE_CHARS = 12000
WORKER_GRACE_SECONDS = 60.0
SECONDS_PER_DAY = 86400.0
TERMINAL_STATUSES = ("done", "failed")
WORKER_STOPPED = "worker stopped, start again"
_JOB_ID_RE = re.compile(r"[0-9a-f]{1,64}")


class JobError(Exception):
    """A failure of one job. The message is short and never contains a key."""


def valid_job_id(value: Any) -> bool:
    return isinstance(value, str) and _JOB_ID_RE.fullmatch(value) is not None


def new_job_record(job_id: str, source: str, language: Optional[str], created: float) -> dict:
    return {
        "job_id": job_id,
        "status": "queued",
        "progress": "",
        "error": None,
        "pid": None,
        "source": source,
        "language": language,
        "created": created,
    }


def is_terminal(status: str) -> bool:
    return status in TERMINAL_STATUSES


def in_start_grace(job: dict, now: float) -> bool:
    """A job whose worker has not written its pid yet still gets a short grace period."""
    return now - float(job.get("created", 0.0)) < WORKER_GRACE_SECONDS


def effective_status(job: dict, worker_alive: bool) -> Tuple[str, Optional[str]]:
    status = job.get("status", "failed")
    if status in ("queued", "running") and not worker_alive:
        return "failed", WORKER_STOPPED
    return status, job.get("error")


def progress_text(done: int, total: int) -> str:
    return f"{done}/{total} parts"


def page_text(text: str, offset: int, size: int = PAGE_CHARS) -> Tuple[str, Optional[int]]:
    """Returns (chunk, next_offset); next_offset is None when the text is finished."""
    if offset >= len(text):
        return "", None
    end = offset + size
    if end >= len(text):
        return text[offset:], None
    return text[offset:end], end


def build_result(
    job_id: str,
    status: str,
    progress: str,
    error: Optional[str],
    text: Optional[str],
    offset: int,
    transcript_path: Optional[str],
) -> dict:
    out: dict = {"job_id": job_id, "status": status, "progress": progress}
    if text is not None:
        chunk, next_offset = page_text(text, offset)
        out["text"] = chunk
        if next_offset is not None:
            out["next_offset"] = next_offset
    if status == "done" and transcript_path:
        out["transcript_file"] = transcript_path
    if error:
        out["error"] = error
    return out


def expired_job_ids(entries: Iterable[Tuple[str, float]], now: float, keep_days: int) -> List[str]:
    """Entries are (name, mtime). Only valid job ids are ever selected."""
    cutoff = now - keep_days * SECONDS_PER_DAY
    return [name for name, mtime in entries if valid_job_id(name) and mtime < cutoff]
