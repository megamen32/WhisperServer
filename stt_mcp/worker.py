"""Detached worker: `server.py worker <job_dir>`. Gets the file, splits it, sends each part,
appends the text, and records the state in job.json. Its stdio is detached."""
from __future__ import annotations

import os
import time

import audio
import engine
import fetch
import store
from jobs import JobError, progress_text


def _obtain_audio(folder: str, job: dict, settings: dict) -> str:
    source = job["source"]
    if audio.source_kind(source) == "url":
        store.update_job(folder, progress="downloading")
        path = os.path.join(folder, store.SOURCE_NAME)
        fetch.download(
            source,
            path,
            settings["max_bytes"],
            settings["allow_private_hosts"],
            settings["request_timeout"],
        )
        return path
    real = store.real_path(source)
    roots = [store.real_path(d) for d in settings["file_dirs"]]
    problem = audio.dirs_problem(real, roots) or audio.source_problem(
        real, store.stat_info(real), settings["max_bytes"]
    )
    if problem:
        raise JobError(problem)
    copied = os.path.join(folder, store.SOURCE_NAME)
    try:
        store.copy_checked(real, copied)
    except OSError as exc:
        raise JobError("cannot read the local file") from exc
    return copied


def _work(folder: str, job: dict, settings: dict) -> None:
    path = _obtain_audio(folder, job, settings)
    store.update_job(folder, progress="splitting")
    audio.split_audio(path, folder, settings["chunk_seconds"])
    parts = store.list_parts(folder)
    key = engine.read_key(settings["key_file"])
    if len(parts) < settings["long_parts"]:
        _send_parts(folder, job, settings, parts, key)
        return
    lock = os.path.join(settings["state_dir"], "long.lock")
    store.update_job(folder, progress="waiting for another long recording")
    with store.long_job_lock(lock):
        _send_parts(folder, job, settings, parts, key)


def _send_parts(folder: str, job: dict, settings: dict, parts: list, key) -> None:
    """Sends the parts one by one, with a pause so that other callers get a turn."""
    store.update_job(folder, progress=progress_text(0, len(parts)))
    for done, part in enumerate(parts, start=1):
        if done > 1:
            time.sleep(settings["pause_seconds"])
        text = engine.transcribe_part(settings, store.read_bytes(part), job.get("language"), key)
        store.append_transcript(folder, text)
        store.update_job(folder, progress=progress_text(done, len(parts)))


def run(folder: str) -> None:
    try:
        settings = store.read_settings(folder)
        job = store.read_job(folder)
    except (OSError, ValueError):
        return
    store.update_job(
        folder,
        status="running",
        pid=os.getpid(),
        pid_started=store.process_started(os.getpid()),
        progress="starting",
    )
    try:
        _work(folder, job, settings)
        store.remove_work_files(folder)
        store.update_job(folder, status="done")
    except JobError as exc:
        store.update_job(folder, status="failed", error=str(exc))
    except Exception:
        store.update_job(folder, status="failed", error="internal error")
    finally:
        store.remove_work_files(folder)
