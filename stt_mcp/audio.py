"""Audio rules (pure) and the ffmpeg split (the only effect here)."""
from __future__ import annotations

import os
import re
import subprocess
from typing import Iterable, List, Optional, Sequence, Tuple

from jobs import JobError

AUDIO_FORMATS = (
    "ogg,mp3,wav,flac,mov,mp4,m4a,matroska,webm,aac,amr,mpeg,mpegts,avi,aiff,caf,opus"
)
PART_PATTERN = "part_%04d.mp3"
PART_RE = re.compile(r"part_\d{4,}\.mp3")
SPLIT_TIMEOUT_SECONDS = 1800


def source_kind(source: str) -> str:
    return "url" if source.lower().startswith(("http://", "https://")) else "file"


def path_allowed(real_path: str, roots: Sequence[str]) -> bool:
    """real_path and roots are already resolved (no symlinks, no '..')."""
    return any(real_path.startswith(root.rstrip("/") + "/") for root in roots)


def dirs_problem(real_path: str, roots: Sequence[str]) -> Optional[str]:
    if path_allowed(real_path, roots):
        return None
    return "local files are read only from: " + ", ".join(roots) + "; copy the file there or pass a link"


def source_problem(path: str, info: Optional[Tuple[bool, int]], max_bytes: int) -> Optional[str]:
    """info is (is_regular_file, size) from stat, or None when the path does not exist."""
    if not os.path.isabs(path):
        return "source must be an absolute file path or an http(s) URL"
    if info is None:
        return "local file not found"
    is_regular, size = info
    if not is_regular:
        return "source is not a regular file"
    if size > max_bytes:
        return "file is larger than max_bytes"
    return None


def split_args(input_path: str, out_pattern: str, chunk_seconds: int) -> List[str]:
    return [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-format_whitelist",
        AUDIO_FORMATS,
        "-i",
        input_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "32k",
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-reset_timestamps",
        "1",
        out_pattern,
    ]


def list_parts(names: Iterable[str]) -> List[str]:
    return sorted(
        (name for name in names if PART_RE.fullmatch(name)), key=lambda name: int(name[5:-4])
    )


def split_audio(input_path: str, out_dir: str, chunk_seconds: int) -> None:
    """Effect: runs ffmpeg; segments land in out_dir."""
    args = split_args(input_path, os.path.join(out_dir, PART_PATTERN), chunk_seconds)
    try:
        proc = subprocess.run(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=SPLIT_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as exc:
        raise JobError("ffmpeg is not installed on the server") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise JobError("audio split failed") from exc
    if proc.returncode != 0:
        raise JobError("cannot read this audio or video file")
