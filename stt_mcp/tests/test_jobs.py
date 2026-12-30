import unittest

import jobs


class JobRuleTests(unittest.TestCase):
    def test_job_id_must_be_lowercase_hex(self):
        self.assertTrue(jobs.valid_job_id("a1b2c3"))
        for bad in ["", "../x", "ABC", "xyz", "a/b", None, 12, "a" * 65]:
            with self.subTest(bad=bad):
                self.assertFalse(jobs.valid_job_id(bad))

    def test_new_record_starts_queued(self):
        record = jobs.new_job_record("ab", "https://x/a.mp3", "ru", 5.0)
        self.assertEqual(record["status"], "queued")
        self.assertIsNone(record["pid"])
        self.assertEqual(record["source"], "https://x/a.mp3")

    def test_terminal_states(self):
        self.assertTrue(jobs.is_terminal("done"))
        self.assertTrue(jobs.is_terminal("failed"))
        self.assertFalse(jobs.is_terminal("running"))
        self.assertFalse(jobs.is_terminal("queued"))

    def test_dead_worker_turns_active_job_failed(self):
        status, error = jobs.effective_status({"status": "running"}, worker_alive=False)
        self.assertEqual((status, error), ("failed", "worker stopped, start again"))
        status, error = jobs.effective_status({"status": "queued"}, worker_alive=False)
        self.assertEqual(status, "failed")

    def test_alive_or_finished_jobs_keep_their_status(self):
        self.assertEqual(jobs.effective_status({"status": "running"}, True), ("running", None))
        self.assertEqual(
            jobs.effective_status({"status": "done"}, False), ("done", None)
        )
        self.assertEqual(
            jobs.effective_status({"status": "failed", "error": "boom"}, False), ("failed", "boom")
        )

    def test_start_grace_window(self):
        job = {"created": 100.0}
        self.assertTrue(jobs.in_start_grace(job, 120.0))
        self.assertFalse(jobs.in_start_grace(job, 100.0 + jobs.WORKER_GRACE_SECONDS))

    def test_progress_text(self):
        self.assertEqual(jobs.progress_text(3, 6), "3/6 parts")

    def test_page_text_pages_and_stops(self):
        text = "a" * 25
        self.assertEqual(jobs.page_text(text, 0, 10), ("a" * 10, 10))
        self.assertEqual(jobs.page_text(text, 10, 10), ("a" * 10, 20))
        self.assertEqual(jobs.page_text(text, 20, 10), ("a" * 5, None))
        self.assertEqual(jobs.page_text(text, 25, 10), ("", None))
        self.assertEqual(jobs.page_text(text, 99, 10), ("", None))
        self.assertEqual(jobs.page_text("", 0, 10), ("", None))

    def test_default_page_is_12000_characters(self):
        chunk, nxt = jobs.page_text("x" * 12001, 0)
        self.assertEqual(len(chunk), 12000)
        self.assertEqual(nxt, 12000)
        self.assertEqual(jobs.PAGE_CHARS, 12000)

    def test_build_result_shape(self):
        result = jobs.build_result("ab", "running", "1/3 parts", None, "x" * 12005, 0, "/s/t.txt")
        self.assertEqual(result["job_id"], "ab")
        self.assertEqual(result["progress"], "1/3 parts")
        self.assertEqual(result["next_offset"], 12000)
        self.assertNotIn("transcript_file", result)
        self.assertNotIn("error", result)

    def test_build_result_done_has_file_and_no_next_offset(self):
        result = jobs.build_result("ab", "done", "2/2 parts", None, "hi", 0, "/s/t.txt")
        self.assertEqual(result["text"], "hi")
        self.assertNotIn("next_offset", result)
        self.assertEqual(result["transcript_file"], "/s/t.txt")

    def test_build_result_failed_carries_error_without_text(self):
        result = jobs.build_result("ab", "failed", "", "boom", None, 0, "/s/t.txt")
        self.assertEqual(result, {"job_id": "ab", "status": "failed", "progress": "", "error": "boom"})

    def test_expiry_selects_old_valid_ids_only(self):
        now = 10 * jobs.SECONDS_PER_DAY
        entries = [
            ("aa", now - 8 * jobs.SECONDS_PER_DAY),
            ("bb", now - 1 * jobs.SECONDS_PER_DAY),
            ("../x", 0.0),
            ("cc", now - 7 * jobs.SECONDS_PER_DAY - 1),
        ]
        self.assertEqual(jobs.expired_job_ids(entries, now, 7), ["aa", "cc"])
