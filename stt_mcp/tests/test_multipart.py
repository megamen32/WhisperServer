import email.parser
import email.policy
import unittest

import multipart

BOUNDARY = "abcdef0123456789"


def _parse(body: bytes, ctype: str):
    raw = b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body
    message = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw)
    return [
        (part.get_param("name", header="content-disposition"), part.get_filename(), part.get_payload(decode=True))
        for part in message.iter_parts()
    ]


class MultipartTests(unittest.TestCase):
    def test_header_carries_boundary(self):
        self.assertEqual(
            multipart.content_type_header(BOUNDARY), "multipart/form-data; boundary=abcdef0123456789"
        )

    def test_body_round_trips_fields_and_file(self):
        data = b"\x00\x01binary\xff"
        body = multipart.build_body(
            BOUNDARY,
            [("model", "whisper-1"), ("language", "ru")],
            "part.mp3",
            "audio/mpeg",
            data,
        )
        parts = _parse(body, multipart.content_type_header(BOUNDARY))
        self.assertEqual(parts[0], ("model", None, b"whisper-1"))
        self.assertEqual(parts[1], ("language", None, b"ru"))
        self.assertEqual(parts[2], ("file", "part.mp3", data))

    def test_body_ends_with_closing_boundary(self):
        body = multipart.build_body(BOUNDARY, [], "p.mp3", "audio/mpeg", b"x")
        self.assertTrue(body.endswith(b"--" + BOUNDARY.encode() + b"--\r\n"))

    def test_cyrillic_field_value_is_utf8(self):
        body = multipart.build_body(BOUNDARY, [("prompt", "привет")], "p.mp3", "audio/mpeg", b"x")
        self.assertIn("привет".encode("utf-8"), body)

    def test_rejects_boundary_inside_file(self):
        with self.assertRaises(ValueError):
            multipart.build_body(BOUNDARY, [], "p.mp3", "audio/mpeg", b"..abcdef0123456789..")

    def test_rejects_bad_boundary_field_and_file_name(self):
        with self.assertRaises(ValueError):
            multipart.build_body("bad boundary!", [], "p.mp3", "audio/mpeg", b"x")
        with self.assertRaises(ValueError):
            multipart.build_body(BOUNDARY, [("model", "a\r\nb")], "p.mp3", "audio/mpeg", b"x")
        with self.assertRaises(ValueError):
            multipart.build_body(BOUNDARY, [], 'p"; x', "audio/mpeg", b"x")
