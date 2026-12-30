import unittest

import netsafe
from netsafe import UrlError


class AddressTests(unittest.TestCase):
    def test_private_and_local_addresses_are_not_public(self):
        for text in [
            "127.0.0.1",
            "10.1.2.3",
            "169.254.169.254",
            "::1",
            "::ffff:127.0.0.1",
            "100.64.0.1",
            "100.127.255.254",
            "192.168.1.1",
            "172.16.0.5",
            "0.0.0.0",
            "224.0.0.1",
            "fe80::1",
            "fd00::1",
            "not-an-ip",
        ]:
            with self.subTest(text=text):
                self.assertFalse(netsafe.is_public_address(text))

    def test_public_addresses_pass(self):
        for text in ["8.8.8.8", "93.184.216.34", "2606:4700:4700::1111", "::ffff:8.8.8.8"]:
            with self.subTest(text=text):
                self.assertTrue(netsafe.is_public_address(text))

    def test_zone_id_is_ignored(self):
        self.assertFalse(netsafe.is_public_address("fe80::1%eth0"))

    def test_unwrap_mapped_address(self):
        self.assertEqual(str(netsafe.unwrap_address("::ffff:127.0.0.1")), "127.0.0.1")


class AllowlistTests(unittest.TestCase):
    def test_exact_name_matches_case_insensitively(self):
        self.assertTrue(netsafe.host_allowed("NAS.local", ["nas.local"]))
        self.assertTrue(netsafe.host_allowed("nas.local.", ["nas.local"]))
        self.assertFalse(netsafe.host_allowed("x.nas.local", ["nas.local"]))

    def test_wildcard_matches_subdomains_only(self):
        self.assertTrue(netsafe.host_allowed("files.lab.home", ["*.lab.home"]))
        self.assertFalse(netsafe.host_allowed("lab.home", ["*.lab.home"]))
        self.assertFalse(netsafe.host_allowed("evillab.home", ["*.lab.home"]))

    def test_empty_list_matches_nothing(self):
        self.assertFalse(netsafe.host_allowed("localhost", []))

    def test_addresses_allowed_rules(self):
        self.assertTrue(netsafe.addresses_allowed(["8.8.8.8"], "a.com", []))
        self.assertFalse(netsafe.addresses_allowed(["8.8.8.8", "127.0.0.1"], "a.com", []))
        self.assertFalse(netsafe.addresses_allowed([], "a.com", []))
        self.assertTrue(netsafe.addresses_allowed(["127.0.0.1"], "nas.local", ["nas.local"]))


class UrlTests(unittest.TestCase):
    def test_parse_defaults_and_path(self):
        target = netsafe.parse_http_url("https://Example.COM/a/b.mp3?x=1#frag")
        self.assertEqual(target, ("https", "example.com", 443, "/a/b.mp3?x=1"))
        self.assertEqual(netsafe.parse_http_url("http://h:8080").port, 8080)
        self.assertEqual(netsafe.parse_http_url("http://h").path, "/")

    def test_refuses_other_schemes_userinfo_and_no_host(self):
        for url in [
            "ftp://h/x",
            "file:///etc/passwd",
            "https://user:pw@h/x",
            "https://user@h/x",
            "http:///x",
            "http://h:99999/x",
        ]:
            with self.subTest(url=url):
                with self.assertRaises(UrlError):
                    netsafe.parse_http_url(url)

    def test_redirect_resolution_is_relative_and_checked(self):
        self.assertEqual(
            netsafe.redirect_target("https://a.com/x/y", "../z.wav", 0), "https://a.com/z.wav"
        )
        self.assertEqual(
            netsafe.redirect_target("https://a.com/", "http://b.com/f", 2), "http://b.com/f"
        )

    def test_redirect_limits_and_bad_targets(self):
        with self.assertRaises(UrlError):
            netsafe.redirect_target("https://a.com/", "/x", 5)
        with self.assertRaises(UrlError):
            netsafe.redirect_target("https://a.com/", None, 0)
        with self.assertRaises(UrlError):
            netsafe.redirect_target("https://a.com/", "file:///etc/passwd", 0)

    def test_addresses_from_infos_unique_in_order(self):
        infos = [
            (2, 1, 6, "", ("1.2.3.4", 443)),
            (2, 1, 6, "", ("1.2.3.4", 443)),
            (10, 1, 6, "", ("2001:db8::1", 443, 0, 0)),
        ]
        self.assertEqual(netsafe.addresses_from_infos(infos), ["1.2.3.4", "2001:db8::1"])
