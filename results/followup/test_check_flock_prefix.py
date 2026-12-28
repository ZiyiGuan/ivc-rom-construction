#!/usr/bin/env python3
"""Regression tests for the release order of check_flock_prefix.py (standard library only, no Flock build).

At 2^20 hashes, a release every 100, there are 10,486 releases. An earlier version of the check sorted the names
pfx-%04d.bin as text, which puts pfx-10000.bin between pfx-1000.bin and pfx-1001.bin, so it failed on its
file-name list although every release passed its own checks. The driver's verify-prefixes sorted them the same
way, so its logs listed release 10,000 right after 1,000, which the check did not notice: VerifierLogOrder
covers that.

  python3 -I -B results/followup/test_check_flock_prefix.py -v

The FileList and VerifierLogOrder tests each write 10,486 empty files in a temporary directory (under TMPDIR)
and remove it at the end.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import unittest
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_flock_prefix as K  # noqa: E402

RELEASES_2P20 = len(K.publications(1 << 20, 100))
AROUND = [1, 2, 998, 999, 1000, 1001, 1002, 9998, 9999, 10000, 10001, 10485, 10486]
# Names that start with pfx- and end with .bin but carry no release number; int() would accept the last four.
ODD = ["pfx-.bin", "pfx-12a.bin", "pfx-0x12.bin", "pfx- 12.bin", "pfx-+12.bin", "pfx-1_000.bin",
       "pfx-\u0661\u0662.bin"]


class ReleaseOrder(unittest.TestCase):
    def test_2p20_has_10486_releases(self):
        self.assertEqual(RELEASES_2P20, 10486)

    def test_names_around_the_fifth_digit(self):
        for t, name in [(999, "pfx-0999.bin"), (1000, "pfx-1000.bin"), (9999, "pfx-9999.bin"),
                        (10000, "pfx-10000.bin"), (10486, "pfx-10486.bin")]:
            self.assertEqual(K.release_file(t), name)
            self.assertEqual(K.release_number(name), t)

    def test_text_order_is_wrong_from_release_1001(self):
        # The order before the fix.
        names = [K.release_file(t) for t in range(1, RELEASES_2P20 + 1)]
        text = sorted(names)
        self.assertEqual(next(i for i, (x, y) in enumerate(zip(text, names)) if x != y) + 1, 1001)
        self.assertEqual(text[999:1002], ["pfx-1000.bin", "pfx-10000.bin", "pfx-10001.bin"])

    def test_release_order_of_every_release_at_2p20(self):
        names = [K.release_file(t) for t in range(1, RELEASES_2P20 + 1)]
        shuffled = list(names)
        random.Random(20261223).shuffle(shuffled)
        for start in (sorted(names), names[::-1], shuffled):
            self.assertEqual(K.in_release_order(start), names)

    def test_release_order_around_999_1000_9999_10000_10486(self):
        around = [K.release_file(t) for t in AROUND]
        self.assertEqual(K.in_release_order(sorted(around)), around)
        self.assertEqual([K.release_number(x) for x in K.in_release_order(reversed(around))], AROUND)

    def test_names_without_a_release_number_come_last_as_text(self):
        for name in ODD:
            self.assertIsNone(K.release_number(name), name)
        around = [K.release_file(t) for t in AROUND]
        self.assertEqual(K.in_release_order(ODD + around[::-1]), around + sorted(ODD))


class FileList(unittest.TestCase):
    """The check's file-name test on a directory of empty files for releases 1..10,486. The check runs with
    every = 1 and n = 10,486, which gives 10,486 releases and a short hashlib trace. Empty files fail to parse,
    so only the failures that name no release (t = None, the file-name test) are looked at."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="check-flock-prefix-")
        # Written in text order, the order of the bug (some file systems list in creation order).
        for name in sorted(K.release_file(t) for t in range(1, RELEASES_2P20 + 1)):
            open(os.path.join(cls.dir, name), "wb").close()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def path(self, name):
        return os.path.join(self.dir, name)

    def file_list_failures(self):
        a = argparse.Namespace(dir=self.dir, n=RELEASES_2P20, every=1, min_hashes=0, max_hashes=0, opt=False,
                               hash="sha256", h0=None, prover_log=None, verifier_log=None)
        with warnings.catch_warnings():
            # check() reads each file with open(path, "rb").read(), and unittest shows a ResourceWarning for each.
            warnings.simplefilter("ignore", ResourceWarning)
            res = K.check(a)
        self.assertEqual(res["releases"], RELEASES_2P20)
        return [f["check"] for f in res["failures"] if f["t"] is None]

    def assert_file_list_fails(self):
        got = self.file_list_failures()
        self.assertEqual(len(got), 1, got)
        self.assertTrue(got[0].startswith("files "), got)

    def test_complete_list_passes(self):
        self.assertEqual(self.file_list_failures(), [])

    def test_other_files_are_ignored(self):
        others = ["notes.txt", "pfx-0001.bin.tmp", "pfx-0001.json"]
        for name in others:
            open(self.path(name), "wb").close()
        try:
            self.assertEqual(self.file_list_failures(), [])
        finally:
            for name in others:
                os.remove(self.path(name))

    def test_missing_release_fails(self):
        os.remove(self.path("pfx-10000.bin"))
        try:
            self.assert_file_list_fails()
        finally:
            open(self.path("pfx-10000.bin"), "wb").close()

    def test_extra_release_fails(self):
        open(self.path("pfx-10487.bin"), "wb").close()
        try:
            self.assert_file_list_fails()
        finally:
            os.remove(self.path("pfx-10487.bin"))

    def test_extra_name_without_a_number_fails(self):
        open(self.path("pfx-notes.bin"), "wb").close()
        try:
            self.assert_file_list_fails()
        finally:
            os.remove(self.path("pfx-notes.bin"))

    def test_unpadded_name_fails(self):
        # pfx-999.bin has release number 999, but the driver names release 999 pfx-0999.bin.
        os.rename(self.path("pfx-0999.bin"), self.path("pfx-999.bin"))
        try:
            self.assert_file_list_fails()
        finally:
            os.rename(self.path("pfx-999.bin"), self.path("pfx-0999.bin"))


# Text order: the releases of the file names in text order, as an earlier verify-prefixes listed them with
# files.sort(). Both verifier logs of the two runs at 2^20 (l20-flock-prefix-2p20) list the releases in this order.
TEXT_ORDER = [K.release_number(x) for x in sorted(K.release_file(t) for t in range(1, RELEASES_2P20 + 1))]


class VerifierLogOrder(unittest.TestCase):
    """The check's release-order test of the verifier logs (verify-prefixes --out). Every log line is one the check
    accepts: accepted, the release's count and digest, the bytes of its file. So whatever the order, the per-line
    test passes and the log covers every release once; only the order test can fail. As in FileList, the check runs
    with every = 1 and n = 10,486 on empty files, which fail to parse; those failures name their release."""

    LOG = "verify-follow.jsonl"

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="check-flock-prefix-log-")
        for t in range(1, RELEASES_2P20 + 1):
            open(os.path.join(cls.dir, K.release_file(t)), "wb").close()
        # With every = 1, release t ends at hash t of the SHA-256 chain from 32 zero bytes.
        empty, h, cls.lines = hashlib.sha256(b"").hexdigest(), bytes(32), {}
        for t in range(1, RELEASES_2P20 + 1):
            h = hashlib.sha256(h).digest()
            cls.lines[t] = json.dumps({"file": K.release_file(t), "sha256": empty, "accepted": True,
                                       "report": {"t": t, "hashes": t, "digest": h.hex(), "replay_hashes": t,
                                                  "proved_hashes": 0}}) + "\n"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def run_check(self, logs):
        """Writes each log (name: releases in line order) and runs the check with them. Returns the check's verifier
        entries, the failures that name no release, and the failures of single log lines."""
        paths = [os.path.join(self.dir, name) for name in logs]
        for path, order in zip(paths, logs.values()):
            with open(path, "w") as f:
                f.writelines(self.lines[t] for t in order)
        a = argparse.Namespace(dir=self.dir, n=RELEASES_2P20, every=1, min_hashes=0, max_hashes=0, opt=False,
                               hash="sha256", h0=None, prover_log=None, verifier_log=paths)
        try:
            with warnings.catch_warnings():
                # check() leaves the release files and the logs to be closed by the garbage collector (see FileList).
                warnings.simplefilter("ignore", ResourceWarning)
                res = K.check(a)
        finally:
            for path in paths:
                os.remove(path)
        self.assertEqual(res["releases"], RELEASES_2P20)
        lines = [f for f in res["failures"] if f["t"] is not None and f["check"].startswith("verifier log")]
        return res["verifier_logs"], [f["check"] for f in res["failures"] if f["t"] is None], lines

    def entry(self, log, in_order):
        """The verifier entry of a complete log."""
        return {"log": log, "releases": RELEASES_2P20, "complete": True, "in_release_order": in_order}

    def order_failure(self, log):
        return "verifier log %s does not list releases 1..%d in release order" % (log, RELEASES_2P20)

    def test_text_order_of_the_2p20_logs(self):
        # Line 1,001 is release 10,000, then come 10,001..10,009 and 1,001. Every release is there once.
        self.assertEqual(TEXT_ORDER[998:1012], [999, 1000] + list(range(10000, 10010)) + [1001, 10010])
        self.assertEqual(sorted(TEXT_ORDER), list(range(1, RELEASES_2P20 + 1)))

    def test_release_order_passes(self):
        logs, unnamed, lines = self.run_check({self.LOG: range(1, RELEASES_2P20 + 1)})
        self.assertEqual(logs, [self.entry(self.LOG, True)])
        self.assertEqual(unnamed, [])
        self.assertEqual(lines, [])

    def test_text_order_fails(self):
        # The steady log in release order, the follower's in text order: only the follower's log fails.
        logs, unnamed, lines = self.run_check({"verify-steady.jsonl": range(1, RELEASES_2P20 + 1),
                                               self.LOG: TEXT_ORDER})
        self.assertEqual(unnamed, [self.order_failure(self.LOG)])
        self.assertEqual(lines, [])
        self.assertEqual(logs, [self.entry("verify-steady.jsonl", True), self.entry(self.LOG, False)])

    def test_two_neighbours_swapped_fails(self):
        order = list(range(1, RELEASES_2P20 + 1))
        order[4999], order[5000] = order[5000], order[4999]
        logs, unnamed, lines = self.run_check({self.LOG: order})
        self.assertEqual(unnamed, [self.order_failure(self.LOG)])
        self.assertEqual(lines, [])
        self.assertEqual(logs, [self.entry(self.LOG, False)])


if __name__ == "__main__":
    unittest.main()
