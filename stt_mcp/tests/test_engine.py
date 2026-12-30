import unittest

import engine
from jobs import JobError

SETTINGS = {
    "base_url": "http://127.0.0.1:9/v1",
    "model": "whisper-1", "other_model": "whisper-1",
    "request_timeout": 5,
}


class EngineRuleTests(unittest.TestCase):
    def test_endpoint_path_keeps_prefix(self):
        self.assertEqual(engine.endpoint_path("https://h.example/v1"), "/v1/audio/transcriptions")
        self.assertEqual(engine.endpoint_path("http://h:8/v1/"), "/v1/audio/transcriptions")

    def test_request_fields_language_is_optional(self):
        self.assertEqual(
            engine.request_fields("m", None), [("model", "m"), ("response_format", "json")]
        )
        self.assertEqual(
            engine.request_fields("m", "ru")[-1], ("language", "ru")
        )

    def test_authorization_only_with_key(self):
        with_key = engine.request_headers("multipart/form-data; boundary=x", "sekret")
        self.assertEqual(with_key["Authorization"], "Bearer sekret")
        without = engine.request_headers("multipart/form-data; boundary=x", None)
        self.assertNotIn("Authorization", without)

    def test_status_problem_classes(self):
        self.assertIsNone(engine.status_problem(200))
        retry = engine.status_problem(503)
        self.assertTrue(retry.retryable)
        self.assertEqual(str(retry), "engine error: HTTP 503")
        final = engine.status_problem(401)
        self.assertFalse(final.retryable)
        self.assertEqual(str(final), "engine rejected the request: HTTP 401")

    def test_reply_text(self):
        self.assertEqual(engine.reply_text(b'{"text": " hi "}'), "hi")
        for raw in [b"not json", b"[]", b'{"text": 5}']:
            with self.subTest(raw=raw):
                with self.assertRaises(JobError):
                    engine.reply_text(raw)

    def test_retry_policy(self):
        retryable = engine.EngineError("x", True)
        final = engine.EngineError("y", False)
        self.assertTrue(engine.should_retry(1, retryable))
        self.assertTrue(engine.should_retry(2, retryable))
        self.assertFalse(engine.should_retry(3, retryable))
        self.assertFalse(engine.should_retry(1, final))

    def test_key_problem_for_empty_file(self):
        self.assertEqual(engine.key_problem("  \n"), "key file is empty")
        self.assertIsNone(engine.key_problem("abc\n"))

    def test_transcribe_part_retries_then_returns_text(self):
        calls = []
        pauses = []

        def send(base_url, body, headers, timeout):
            calls.append((base_url, headers, timeout, body))
            if len(calls) == 1:
                raise engine.EngineError("engine unreachable", True)
            return b'{"text": "hello"}'

        text = engine.transcribe_part(
            SETTINGS, b"mp3-bytes", "en", "k1", send=send, sleep=pauses.append
        )
        self.assertEqual(text, "hello")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][1]["Authorization"], "Bearer k1")
        self.assertEqual(calls[1][2], 5)
        self.assertIn(b"mp3-bytes", calls[1][3])
        self.assertEqual(len(pauses), 1)

    def test_transcribe_part_gives_up_after_attempts(self):
        def send(base_url, body, headers, timeout):
            raise engine.EngineError("engine error: HTTP 500", True)

        with self.assertRaisesRegex(JobError, "HTTP 500"):
            engine.transcribe_part(SETTINGS, b"x", None, None, send=send, sleep=lambda s: None)

    def test_transcribe_part_does_not_retry_client_errors(self):
        calls = []

        def send(base_url, body, headers, timeout):
            calls.append(1)
            raise engine.EngineError("engine rejected the request: HTTP 400", False)

        with self.assertRaises(JobError):
            engine.transcribe_part(SETTINGS, b"x", None, None, send=send, sleep=lambda s: None)
        self.assertEqual(len(calls), 1)
