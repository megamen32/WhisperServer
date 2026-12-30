import unittest

import tools
from tools import ToolError


class ToolParsingTests(unittest.TestCase):
    def test_wait_defaults_and_bounds(self):
        self.assertEqual(tools.parse_wait(None), 40)
        self.assertEqual(tools.parse_wait(0), 0)
        self.assertEqual(tools.parse_wait(50), 50)
        for bad in [-1, 51, True, "10", 1.5]:
            with self.subTest(bad=bad):
                with self.assertRaises(ToolError):
                    tools.parse_wait(bad)

    def test_transcribe_args_accept_url_and_absolute_path(self):
        parsed = tools.parse_transcribe_args({"source": " https://x/a.mp3 "})
        self.assertEqual(parsed.source, "https://x/a.mp3")
        self.assertIsNone(parsed.language)
        self.assertEqual(parsed.wait, 40)
        self.assertEqual(tools.parse_transcribe_args({"source": "/a/b.ogg"}).source, "/a/b.ogg")

    def test_transcribe_args_refuse_relative_path_and_empty_source(self):
        for args in [{}, {"source": ""}, {"source": "  "}, {"source": "rel/a.mp3"}, {"source": 5}]:
            with self.subTest(args=args):
                with self.assertRaises(ToolError):
                    tools.parse_transcribe_args(args)

    def test_language_code_checked(self):
        self.assertEqual(tools.parse_transcribe_args({"source": "/a", "language": "ru"}).language, "ru")
        self.assertEqual(tools.parse_transcribe_args({"source": "/a", "language": ""}).language, None)
        with self.assertRaises(ToolError):
            tools.parse_transcribe_args({"source": "/a", "language": "../etc"})

    def test_result_args_need_hex_job_id_and_offset(self):
        parsed = tools.parse_result_args({"job_id": "ab12", "offset": 12000})
        self.assertEqual((parsed.job_id, parsed.offset, parsed.wait), ("ab12", 12000, 40))
        for args in [{"job_id": "../x"}, {"job_id": "AB"}, {}, {"job_id": "ab", "offset": -1}]:
            with self.subTest(args=args):
                with self.assertRaises(ToolError):
                    tools.parse_result_args(args)
