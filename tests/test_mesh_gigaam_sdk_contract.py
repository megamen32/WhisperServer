"""Exercise the archived compute_client, not a mock of its multipart protocol.

The production release archives compute_client.py from a separately pinned
source revision. Set PYTHONPATH to that checkout's python/ directory to run
this test in a source-only environment.
"""
import io
import wave
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from mesh_gigaam import ComputeTranscribe


def test_actual_sdk_gigaam_wire_contract(tmp_path):
    sdk = pytest.importorskip("compute_client")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0\0" * 3200)
    prepared = output.getvalue()
    path = tmp_path / "prepared.wav"
    path.write_bytes(prepared)
    requests = []

    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            envelope = (
                b"Content-Type: " + self.headers["Content-Type"].encode("ascii")
                + b"\r\nMIME-Version: 1.0\r\n\r\n" + data
            )
            fields = {}
            for part in BytesParser(policy=policy.default).parsebytes(envelope).iter_parts():
                fields[part.get_param("name", header="content-disposition")] = (
                    part.get_filename(), part.get_content_type(), part.get_payload(decode=True)
                )
            requests.append((self.path, self.headers["Authorization"], fields))
            response = b'{"text":"wire fixture"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            client = sdk.HTTPClient(sdk.HTTPOptions(
                base_url=f"http://127.0.0.1:{server.server_port}",
                api_key="fixture-token", timeout_seconds=2.0,
                max_input_bytes=1024*1024, max_response_bytes=1024*1024,
            ))
            assert ComputeTranscribe(client).transcribe(str(path)) == "wire fixture"
        finally:
            server.shutdown()
            worker.join(timeout=3)

    assert len(requests) == 1
    route, auth, fields = requests[0]
    assert route == "/v1/audio/transcriptions"
    assert auth == "Bearer fixture-token"
    assert set(fields) == {"model", "response_format", "file"}
    assert fields["model"][2] == b"gigaam-v3"
    assert fields["response_format"][2] == b"json"
    assert fields["file"] == ("prepared.wav", "application/octet-stream", prepared)
