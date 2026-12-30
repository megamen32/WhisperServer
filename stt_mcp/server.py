"""stt-mcp: speech-to-text over MCP stdio (newline-delimited JSON-RPC 2.0).

Usage:
  python3 server.py                 run the MCP server on stdin/stdout
  python3 server.py worker <dir>    internal: run one detached transcription job
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
import traceback
import uuid
from typing import List

import config
import rpc
import schemas
import tools
import worker

log = logging.getLogger("stt-mcp")


def make_env(settings: dict) -> tools.Env:
    children: List[subprocess.Popen] = []

    def spawn(folder: str) -> None:
        proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "worker", folder],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
        children.append(proc)

    def reap() -> None:
        # Reaping our own finished workers keeps a dead pid from looking alive.
        for proc in list(children):
            if proc.poll() is not None:
                children.remove(proc)

    return tools.Env(
        settings=settings,
        jobs_root=os.path.join(settings["state_dir"], "jobs"),
        now=time.time,
        sleep=time.sleep,
        spawn=spawn,
        reap=reap,
        new_id=lambda: uuid.uuid4().hex,
    )


def call_tool(env: tools.Env, name: str, arguments: dict) -> dict:
    try:
        payload = tools.TOOLS[name](arguments, env)
        return rpc.tool_result(payload)
    except tools.ToolError as exc:
        return rpc.tool_result({"error": str(exc)}, is_error=True)
    except Exception:
        log.error("tool %s failed: %s", name, traceback.format_exc(limit=3))
        return rpc.tool_result({"error": "internal error"}, is_error=True)


def handle_line(env: tools.Env, line: str):
    try:
        message = json.loads(line)
    except (ValueError, RecursionError):
        return rpc.error_response(None, rpc.PARSE_ERROR, "parse error")
    return rpc.dispatch(message, lambda n, a: call_tool(env, n, a), schemas.tool_schemas(env.settings["file_dirs"]))


def serve(env: tools.Env) -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        response = handle_line(env, line)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def main(argv: List[str]) -> int:
    os.umask(0o077)  # transcripts and links are private
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="stt-mcp %(levelname)s %(message)s")
    if len(argv) == 2 and argv[0] == "worker":
        worker.run(argv[1])
        return 0
    try:
        settings = config.load_settings(os.environ.get("STT_MCP_CONFIG"), os.path.expanduser("~"))
    except (OSError, ValueError) as exc:
        log.error("settings: %s", exc)
        return 2
    serve(make_env(settings))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
