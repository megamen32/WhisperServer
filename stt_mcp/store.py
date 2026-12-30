"""File-system edge: job folders, atomic job.json writes, transcript and cleanup."""
from __future__ import annotations

import glob
import json
import contextlib
import fcntl
import os
import shutil
import stat
from typing import Optional, Tuple

import audio
from jobs import (
    effective_status,
    expired_job_ids,
    in_start_grace,
    is_terminal,
    valid_job_id,
)

SOURCE_NAME = "source.bin"
JOB_FILE = "job.json"
SETTINGS_FILE = "settings.json"
TRANSCRIPT_FILE = "transcript.txt"


def job_dir(root: str, job_id: str) -> str:
    return os.path.join(root, job_id)


def write_json_atomic(path: str, data: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def create_job(root: str, job_id: str, settings: dict, record: dict) -> str:
    folder = job_dir(root, job_id)
    os.makedirs(folder, mode=0o700)
    write_json_atomic(os.path.join(folder, SETTINGS_FILE), settings)
    write_json_atomic(os.path.join(folder, JOB_FILE), record)
    open(os.path.join(folder, TRANSCRIPT_FILE), "a", encoding="utf-8").close()
    return folder


def read_job(folder: str) -> dict:
    return read_json(os.path.join(folder, JOB_FILE))


def read_settings(folder: str) -> dict:
    return read_json(os.path.join(folder, SETTINGS_FILE))


def update_job(folder: str, **changes) -> None:
    path = os.path.join(folder, JOB_FILE)
    merged = {**read_json(path), **changes}
    write_json_atomic(path, merged)


def read_transcript(folder: str) -> str:
    try:
        with open(os.path.join(folder, TRANSCRIPT_FILE), encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except FileNotFoundError:
        return ""


def append_transcript(folder: str, text: str) -> None:
    piece = text.strip()
    if not piece:
        return
    path = os.path.join(folder, TRANSCRIPT_FILE)
    prefix = "\n" if os.path.exists(path) and os.path.getsize(path) > 0 else ""
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(prefix + piece + "\n")


def list_parts(folder: str) -> list:
    return [os.path.join(folder, name) for name in audio.list_parts(os.listdir(folder))]


def read_bytes(path: str) -> bytes:
    with open(path, "rb") as handle:
        return handle.read()


def real_path(path: str) -> str:
    """Effect: resolves symlinks and '..'."""
    return os.path.realpath(path)


def stat_info(path: str) -> Optional[Tuple[bool, int]]:
    try:
        info = os.stat(path)
    except OSError:
        return None
    return stat.S_ISREG(info.st_mode), info.st_size


def remove_work_files(folder: str) -> None:
    """Deletes the downloaded and split audio; transcript.txt stays."""
    paths = [os.path.join(folder, SOURCE_NAME)] + glob.glob(os.path.join(folder, "part_*.mp3"))
    for path in paths:
        try:
            os.remove(path)
        except OSError:
            pass


def _try_lock(handle) -> bool:
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def lock_is_free(path: str) -> bool:
    with open(path, "a") as handle:
        return _try_lock(handle)


@contextlib.contextmanager
def long_job_lock(path: str):
    """Effect: holds the one place for a long recording; waits for it."""
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield True


def copy_checked(path: str, dest: str) -> None:
    """Effect: copies the very file that was checked; a symlink swapped in is refused."""
    handle = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(handle, "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise OSError("not a regular file")
        with open(dest, "wb") as out:
            shutil.copyfileobj(source, out)


def process_started(pid: int) -> Optional[str]:
    """Effect: the kernel's start time of a process, so a reused pid is not mistaken."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            return handle.read().rsplit(b")", 1)[1].split()[19].decode()
    except (OSError, IndexError):
        return None


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def worker_alive(job: dict, now: float) -> bool:
    pid = job.get("pid")
    if pid is None:
        return in_start_grace(job, now)
    started = job.get("pid_started")
    if started is not None and process_started(int(pid)) != started:
        return False
    return pid_alive(int(pid))


def job_active(folder: str, now: float) -> bool:
    """Effect: True while a queued or running job still has its worker."""
    try:
        job = read_job(folder)
    except (OSError, ValueError):
        return False
    status, _ = effective_status(job, worker_alive(job, now))
    return not is_terminal(status)


def prune_expired(root: str, now: float, keep_days: int) -> None:
    """Removes job folders older than keep_days (by folder mtime)."""
    if not os.path.isdir(root):
        return
    entries = []
    with os.scandir(root) as scan:
        for entry in scan:
            if entry.is_dir(follow_symlinks=False) and valid_job_id(entry.name):
                entries.append((entry.name, entry.stat(follow_symlinks=False).st_mtime))
    for name in expired_job_ids(entries, now, keep_days):
        folder = os.path.join(root, name)
        if not job_active(folder, now):
            shutil.rmtree(folder, ignore_errors=True)
