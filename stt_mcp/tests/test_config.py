import unittest

import config

HOME = "/home/alice"


class ConfigTests(unittest.TestCase):
    def test_defaults_when_no_overrides(self):
        cfg = config.merge_config(config.DEFAULTS, {}, HOME)
        self.assertEqual(cfg["base_url"], "https://whisper.bezrabotnyi.com/v1")
        self.assertEqual(cfg["model"], "whisper-1")
        self.assertEqual(cfg["max_bytes"], 1_500_000_000)
        self.assertEqual(cfg["chunk_seconds"], 600)
        self.assertEqual(cfg["request_timeout"], 900)
        self.assertEqual(cfg["keep_days"], 7)
        self.assertEqual(cfg["allow_private_hosts"], [])
        self.assertIsNone(cfg["key_file"])
        self.assertEqual(cfg["state_dir"], "/home/alice/.local/state/stt-mcp")

    def test_overrides_win_and_base_url_loses_trailing_slash(self):
        cfg = config.merge_config(
            config.DEFAULTS,
            {"base_url": "http://127.0.0.1:9/v1/", "chunk_seconds": 10, "key_file": "~/k.txt"},
            HOME,
        )
        self.assertEqual(cfg["base_url"], "http://127.0.0.1:9/v1")
        self.assertEqual(cfg["chunk_seconds"], 10)
        self.assertEqual(cfg["key_file"], "/home/alice/k.txt")

    def test_unknown_key_is_an_error(self):
        with self.assertRaisesRegex(config.ConfigError, "unknown setting: colour"):
            config.merge_config(config.DEFAULTS, {"colour": "red"}, HOME)

    def test_bool_is_not_an_integer(self):
        with self.assertRaises(config.ConfigError):
            config.merge_config(config.DEFAULTS, {"chunk_seconds": True}, HOME)

    def test_minimum_values_enforced(self):
        with self.assertRaises(config.ConfigError):
            config.merge_config(config.DEFAULTS, {"chunk_seconds": 0}, HOME)
        cfg = config.merge_config(config.DEFAULTS, {"keep_days": 0}, HOME)
        self.assertEqual(cfg["keep_days"], 0)

    def test_base_url_must_be_http(self):
        with self.assertRaises(config.ConfigError):
            config.merge_config(config.DEFAULTS, {"base_url": "ftp://x/v1"}, HOME)

    def test_allow_list_must_be_strings(self):
        with self.assertRaises(config.ConfigError):
            config.merge_config(config.DEFAULTS, {"allow_private_hosts": "nas.local"}, HOME)
        with self.assertRaises(config.ConfigError):
            config.merge_config(config.DEFAULTS, {"allow_private_hosts": [1]}, HOME)

    def test_config_path_prefers_env_value(self):
        self.assertEqual(config.config_path("/x/c.json", HOME), "/x/c.json")
        self.assertEqual(
            config.config_path(None, HOME), "/home/alice/.config/stt-mcp/config.json"
        )
        self.assertEqual(config.config_path("", HOME), "/home/alice/.config/stt-mcp/config.json")

    def test_expand_home_only_touches_leading_tilde(self):
        self.assertEqual(config.expand_home("~", HOME), HOME)
        self.assertEqual(config.expand_home("~/a", HOME), "/home/alice/a")
        self.assertEqual(config.expand_home("/abs/~/a", HOME), "/abs/~/a")

    def test_parse_config_text_requires_object(self):
        self.assertEqual(config.parse_config_text('{"model": "m"}'), {"model": "m"})
        with self.assertRaises(config.ConfigError):
            config.parse_config_text("[1, 2]")
        with self.assertRaises(config.ConfigError):
            config.parse_config_text("{nope")
