"""MCP tool logic. Parsing is pure; run_* do the effects through an injected Env."""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import audio
import store
from jobs import build_result, effective_status, is_terminal, new_job_record, valid_job_id

DEFAULT_WAIT_SECONDS = 40
MAX_WAIT_SECONDS = 50
POLL_SECONDS = 0.5
_LANGUAGE_RE = re.compile(r"[A-Za-z]{2,3}(-[A-Za-z]{2,8})?")


class ToolError(Exception):
    """A bad call; the message is shown to the client."""


@dataclass(frozen=True)
class Env:
    settings: dict
    jobs_root: str
    now: Callable[[], float]
    sleep: Callable[[float], None]
    spawn: Callable[[str], None]
    reap: Callable[[], None]
    new_id: Callable[[], str]


@dataclass(frozen=True)
class TranscribeArgs:
    source: str
    language: Optional[str]
    wait: int


@dataclass(frozen=True)
class ResultArgs:
    job_id: str
    offset: int
    wait: int


def parse_wait(value: Any) -> int:
    if value is None:
        return DEFAULT_WAIT_SECONDS
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError("wait_seconds must be an integer")
    if not 0 <= value <= MAX_WAIT_SECONDS:
        raise ToolError(f"wait_seconds must be between 0 and {MAX_WAIT_SECONDS}")
    return value


def parse_transcribe_args(args: dict) -> TranscribeArgs:
    source = args.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ToolError("source is required: an http(s) URL or an absolute file path")
    source = source.strip()
    if audio.source_kind(source) == "file" and not os.path.isabs(source):
        raise ToolError("source must be an http(s) URL or an absolute file path")
    language = args.get("language")
    if language in (None, ""):
        language = None
    elif not isinstance(language, str) or not _LANGUAGE_RE.fullmatch(language):
        raise ToolError("language must be a code such as ru or en")
    return TranscribeArgs(source, language, parse_wait(args.get("wait_seconds")))


def parse_result_args(args: dict) -> ResultArgs:
    job_id = args.get("job_id")
    if not valid_job_id(job_id):
        raise ToolError("job_id must be the hex id returned by transcribe")
    offset = args.get("offset", 0)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ToolError("offset must be an integer >= 0")
    return ResultArgs(job_id, offset, parse_wait(args.get("wait_seconds")))


def _snapshot(folder: str, env: Env) -> dict:
    job = store.read_job(folder)
    status, error = effective_status(job, store.worker_alive(job, env.now()))
    return {
        "status": status,
        "error": error,
        "progress": job.get("progress", ""),
        "text": store.read_transcript(folder),
    }


def _wait_for_job(folder: str, env: Env, wait: int) -> dict:
    deadline = env.now() + wait
    while True:
        env.reap()
        view = _snapshot(folder, env)
        remaining = deadline - env.now()
        if is_terminal(view["status"]) or remaining <= 0:
            return view
        env.sleep(min(POLL_SECONDS, remaining))


def _finish(job_id: str, folder: str, offset: int, wait: int, env: Env) -> dict:
    view = _wait_for_job(folder, env, wait)
    return build_result(
        job_id,
        view["status"],
        view["progress"],
        view["error"],
        view["text"],
        offset,
        os.path.join(folder, store.TRANSCRIPT_FILE),
    )


def run_transcribe(args: dict, env: Env) -> dict:
    parsed = parse_transcribe_args(args)
    if audio.source_kind(parsed.source) == "file":
        real = store.real_path(parsed.source)
        roots = [store.real_path(d) for d in env.settings["file_dirs"]]
        problem = audio.dirs_problem(real, roots) or audio.source_problem(
            real, store.stat_info(real), env.settings["max_bytes"]
        )
        if problem:
            raise ToolError(problem)
    store.prune_expired(env.jobs_root, env.now(), env.settings["keep_days"])
    job_id = env.new_id()
    record = new_job_record(job_id, parsed.source, parsed.language, env.now())
    folder = store.create_job(env.jobs_root, job_id, env.settings, record)
    env.spawn(folder)
    return _finish(job_id, folder, 0, parsed.wait, env)


def run_result(args: dict, env: Env) -> dict:
    parsed = parse_result_args(args)
    folder = store.job_dir(env.jobs_root, parsed.job_id)
    if not os.path.isdir(folder):
        raise ToolError("unknown job_id")
    return _finish(parsed.job_id, folder, parsed.offset, parsed.wait, env)


TOOLS = {"transcribe": run_transcribe, "transcribe_result": run_result}
