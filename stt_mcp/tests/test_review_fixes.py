import os
import tempfile
import unittest

import config
import jobs
import store


class PruneKeepsActiveJobs(unittest.TestCase):
    def test_running_job_survives_zero_day_retention(self):
        with tempfile.TemporaryDirectory() as root:
            running, finished = "a" * 32, "b" * 32
            for job_id, status in ((running, "running"), (finished, "done")):
                record = jobs.new_job_record(job_id, "/tmp/x", None, 0.0)
                record.update(status=status, pid=os.getpid())
                store.create_job(root, job_id, {}, record)
            store.prune_expired(root, 10**10, 0)
            self.assertEqual(os.listdir(root), [running])


class BaseUrlNeedsHost(unittest.TestCase):
    def test_rejected(self):
        for url in ("http://", "https:///v1", "http://host:notaport/v1", "http://host:99999"):
            with self.assertRaises(config.ConfigError, msg=url):
                config.merge_config(config.DEFAULTS, {"base_url": url}, "/h")
