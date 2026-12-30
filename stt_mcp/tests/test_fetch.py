import unittest

import fetch


class ResponseProblemTests(unittest.TestCase):
    def test_html_is_refused_with_clear_message(self):
        self.assertEqual(
            fetch.response_problem("text/html; charset=utf-8", None, 10),
            "the link gives a web page, not an audio file; pass a direct file link",
        )
        self.assertIsNotNone(fetch.response_problem("Text/HTML", None, 10))

    def test_audio_passes(self):
        self.assertIsNone(fetch.response_problem("audio/mpeg", "5", 10))
        self.assertIsNone(fetch.response_problem(None, None, 10))

    def test_declared_size_over_limit_is_refused(self):
        self.assertEqual(fetch.response_problem("audio/wav", "11", 10), fetch.TOO_LARGE_MESSAGE)

    def test_bad_content_length_is_ignored(self):
        self.assertIsNone(fetch.response_problem("audio/wav", "abc", 10))
