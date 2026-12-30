"""End to end: the MCP server over stdio, a fake OpenAI-compatible engine on localhost,
and a real audio file made by ffmpeg. Each test uses its own temp folder."""
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER = os.path.join(ROOT, "server.py")
KEY = "sekret-key-123"
HAS_FFMPEG = shutil.which("ffmpeg") is not None


class FakeEngine:
    """Serves /v1/audio/transcriptions and, for URL tests, /audio.wav."""

    def __init__(self, audio_bytes: bytes, fail_first: int) -> None:
        self.audio_bytes = audio_bytes
        self.fail_first = fail_first
        self.auth_headers = []
        self.successes = 0
        self.audio_gets = 0
        engine = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _send(self, status, ctype, body):
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                engine.auth_headers.append(self.headers.get("Authorization"))
                if engine.fail_first > 0:
                    engine.fail_first -= 1
                    self._send(503, "application/json", b'{"error": "busy"}')
                    return
                engine.successes += 1
                text = json.dumps({"text": f"part {engine.successes}"}).encode("utf-8")
                self._send(200, "application/json", text)

            def do_GET(self):
                if self.path == "/audio.wav":
                    engine.audio_gets += 1
                    self._send(200, "audio/wav", engine.audio_bytes)
                    return
                self._send(404, "text/plain", b"not found")

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class StdioClient:
    def __init__(self, config_path: str) -> None:
        env = dict(os.environ, STT_MCP_CONFIG=config_path)
        self.proc = subprocess.Popen(
            [sys.executable, "-u", SERVER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
            encoding="utf-8",
        )
        self.next_id = 0
        self.raw_lines = []

    def call(self, method: str, params=None) -> dict:
        self.next_id += 1
        message = {"jsonrpc": "2.0", "id": self.next_id, "method": method}
        if params is not None:
            message["params"] = params
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        self.raw_lines.append(line)
        return json.loads(line)

    def tool(self, name: str, arguments: dict):
        reply = self.call("tools/call", {"name": name, "arguments": arguments})
        result = reply["result"]
        payload = json.loads(result["content"][0]["text"])
        return payload, bool(result.get("isError"))

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)
        for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            pipe.close()


def _write_config(folder: str, data: dict) -> str:
    path = os.path.join(folder, "config.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle)
    return path


def _wait_done(client: StdioClient, job_id: str, rounds: int = 12) -> dict:
    payload = {}
    for _ in range(rounds):
        payload, error = client.tool("transcribe_result", {"job_id": job_id, "wait_seconds": 20})
        if error:
            raise AssertionError(payload)
        if payload["status"] in ("done", "failed"):
            break
    return payload


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
class IntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.mkdtemp(prefix="stt-it-")
        self.addCleanup(shutil.rmtree, self.folder, True)
        self.wav = os.path.join(self.folder, "talk.wav")
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-y",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=25",
                "-ac", "1", "-ar", "16000", self.wav,
            ],
            check=True,
        )
        with open(self.wav, "rb") as handle:
            self.wav_bytes = handle.read()

    def test_local_file_split_into_parts_with_retry_and_key(self):
        key_file = os.path.join(self.folder, "key.txt")
        with open(key_file, "w", encoding="utf-8") as handle:
            handle.write(KEY + "\n")
        engine = FakeEngine(self.wav_bytes, fail_first=1)
        engine.start()
        self.addCleanup(engine.stop)
        config_path = _write_config(self.folder, {
            "base_url": f"http://127.0.0.1:{engine.port}/v1",
            "key_file": key_file,
            "state_dir": os.path.join(self.folder, "state"),
            "chunk_seconds": 10,
        })
        client = StdioClient(config_path)
        self.addCleanup(client.close)

        init = client.call("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}})
        self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
        names = [t["name"] for t in client.call("tools/list")["result"]["tools"]]
        self.assertEqual(names, ["transcribe", "transcribe_result"])

        started, error = client.tool("transcribe", {"source": self.wav, "wait_seconds": 0})
        self.assertFalse(error)
        self.assertIn(started["status"], ("queued", "running"))
        final = _wait_done(client, started["job_id"])

        self.assertEqual(final["status"], "done", final)
        self.assertEqual(final["progress"], "3/3 parts")
        self.assertIn("part 1", final["text"])
        self.assertIn("part 3", final["text"])
        self.assertNotIn("next_offset", final)
        self.assertEqual(engine.successes, 3)
        self.assertEqual(set(engine.auth_headers), {"Bearer " + KEY})

        job_dir = os.path.join(self.folder, "state", "jobs", started["job_id"])
        self.assertTrue(os.path.isfile(os.path.join(job_dir, "transcript.txt")))
        leftovers = [n for n in os.listdir(job_dir) if n.startswith("part_") or n == "source.bin"]
        self.assertEqual(leftovers, [])
        self.assertNotIn(KEY, "".join(client.raw_lines))

    def test_localhost_link_refused_then_allowed_by_allowlist(self):
        engine = FakeEngine(self.wav_bytes, fail_first=0)
        engine.start()
        self.addCleanup(engine.stop)
        url = f"http://127.0.0.1:{engine.port}/audio.wav"
        state = os.path.join(self.folder, "state")

        refused_config = _write_config(self.folder, {
            "base_url": f"http://127.0.0.1:{engine.port}/v1",
            "state_dir": state,
        })
        client = StdioClient(refused_config)
        payload, error = client.tool("transcribe", {"source": url, "wait_seconds": 30})
        client.close()
        self.assertFalse(error)
        self.assertEqual(payload["status"], "failed", payload)
        self.assertIn("private or local address", payload["error"])
        self.assertEqual(engine.audio_gets, 0)

        allowed_config = _write_config(self.folder, {
            "base_url": f"http://127.0.0.1:{engine.port}/v1",
            "state_dir": state,
            "allow_private_hosts": ["127.0.0.1"],
            "chunk_seconds": 60,
        })
        client = StdioClient(allowed_config)
        self.addCleanup(client.close)
        started, error = client.tool("transcribe", {"source": url, "wait_seconds": 0})
        self.assertFalse(error)
        final = _wait_done(client, started["job_id"])
        self.assertEqual(final["status"], "done", final)
        self.assertEqual(final["progress"], "1/1 parts")
        self.assertIn("part 1", final["text"])
        self.assertEqual(engine.audio_gets, 1)


if __name__ == "__main__":
    unittest.main()
