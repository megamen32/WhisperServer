"""The speech server is shared: a long recording must not keep others waiting."""
import os
import tempfile
import unittest

import config
import engine
import store


class Defaults(unittest.TestCase):
    def test_short_parts_with_a_pause(self):
        self.assertLessEqual(config.DEFAULTS["chunk_seconds"], 60)
        self.assertGreater(config.DEFAULTS["pause_seconds"], 0)

    def test_model_by_language(self):
        cfg = config.merge_config(config.DEFAULTS, {}, "/h")
        self.assertEqual(engine.model_for(cfg, None), "gigaam-v3")
        self.assertEqual(engine.model_for(cfg, "ru"), "gigaam-v3")
        self.assertEqual(engine.model_for(cfg, "en"), "whisper-1")


class OneLongJob(unittest.TestCase):
    def test_second_holder_waits(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "long.lock")
            with store.long_job_lock(path) as first:
                self.assertTrue(first)
                self.assertFalse(store.lock_is_free(path))
            self.assertTrue(store.lock_is_free(path))


class CheckedCopy(unittest.TestCase):
    def test_symlink_is_not_followed(self):
        with tempfile.TemporaryDirectory() as folder:
            link = os.path.join(folder, "link")
            os.symlink("/etc/hostname", link)
            with self.assertRaises(OSError):
                store.copy_checked(link, os.path.join(folder, "copy"))
