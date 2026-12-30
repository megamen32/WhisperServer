import unittest

import audio
import config
import fetch
import netsafe


class ReviewTwo(unittest.TestCase):
    def test_parts_in_numeric_order(self):
        self.assertEqual(audio.list_parts(["part_10000.mp3", "part_1001.mp3"]),
                         ["part_1001.mp3", "part_10000.mp3"])

    def test_cut_off_download(self):
        self.assertIsNotNone(fetch.length_problem("10", 5))
        self.assertIsNone(fetch.length_problem("5", 5))
        self.assertIsNone(fetch.length_problem(None, 5))

    def test_cyrillic_path_is_encoded_once(self):
        target = netsafe.parse_http_url("https://example.com/%D0%B0 б.mp3?x=я&y=%20")
        self.assertEqual(target.path, "/%D0%B0%20%D0%B1.mp3?x=%D1%8F&y=%20")

    def test_site_local_ipv6(self):
        self.assertFalse(netsafe.is_public_address("fec0::1"))

    def test_key_never_over_remote_plain_http(self):
        with self.assertRaises(config.ConfigError):
            config.merge_config(config.DEFAULTS, {"base_url": "http://speech.example/v1", "key_file": "/k"}, "/h")
        config.merge_config(config.DEFAULTS, {"base_url": "http://127.0.0.1:7653/v1", "key_file": "/k"}, "/h")
