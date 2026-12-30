import os
import unittest

import audio


class AudioRuleTests(unittest.TestCase):
    def test_source_kind(self):
        self.assertEqual(audio.source_kind("https://x/a.mp3"), "url")
        self.assertEqual(audio.source_kind("HTTP://x/a.mp3"), "url")
        self.assertEqual(audio.source_kind("/data/a.mp3"), "file")
        self.assertEqual(audio.source_kind("a.mp3"), "file")

    def test_source_problem_rules(self):
        self.assertIsNone(audio.source_problem("/a.wav", (True, 10), 100))
        self.assertIn("absolute", audio.source_problem("a.wav", (True, 10), 100))
        self.assertIn("not found", audio.source_problem("/a.wav", None, 100))
        self.assertIn("regular", audio.source_problem("/dev/x", (False, 0), 100))
        self.assertIn("larger", audio.source_problem("/a.wav", (True, 101), 100))

    def test_split_args_whitelists_and_chunking(self):
        args = audio.split_args("/in/a.wav", "/job/part_%04d.mp3", 600)
        self.assertEqual(args[0], "ffmpeg")
        self.assertIn("-nostdin", args)
        self.assertEqual(args[args.index("-protocol_whitelist") + 1], "file,pipe")
        formats = args[args.index("-format_whitelist") + 1].split(",")
        self.assertIn("mp3", formats)
        self.assertNotIn("hls", formats)
        self.assertNotIn("concat", formats)
        self.assertEqual(args[args.index("-i") + 1], "/in/a.wav")
        self.assertEqual(args[args.index("-segment_time") + 1], "600")
        self.assertEqual(args[args.index("-ar") + 1], "16000")
        self.assertEqual(args[args.index("-ac") + 1], "1")
        self.assertEqual(args[-1], os.path.join("/job", "part_%04d.mp3"))

    def test_list_parts_keeps_only_part_names_sorted(self):
        names = ["source.bin", "part_0002.mp3", "part_0000.mp3", "transcript.txt", "part_0001.mp3", "x.mp3"]
        self.assertEqual(
            audio.list_parts(names), ["part_0000.mp3", "part_0001.mp3", "part_0002.mp3"]
        )
