import unittest

import audio
import config


class PathAllowed(unittest.TestCase):
    def test_inside(self):
        self.assertTrue(audio.path_allowed("/tmp/a.ogg", ["/tmp"]))

    def test_outside_and_sibling_prefix(self):
        self.assertFalse(audio.path_allowed("/home/u/a.ogg", ["/tmp"]))
        self.assertFalse(audio.path_allowed("/tmpx/a.ogg", ["/tmp"]))

    def test_defaults_expand_home(self):
        cfg = config.merge_config(config.DEFAULTS, {}, "/home/u")
        self.assertEqual(cfg["file_dirs"], ["/tmp", "/home/u/stt-inbox"])
