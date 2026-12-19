import json
from pathlib import Path
import struct
import tempfile
import unittest

from tools.hutter_audit import audit, linux_x86_elf, strict_one_percent_target


class AuditTests(unittest.TestCase):
    def test_strict_threshold_uses_exact_integer_arithmetic(self):
        for baseline in [100, 101, 100424672, 100367271]:
            target = strict_one_percent_target(baseline)
            self.assertLess(100 * target, 99 * baseline)
            self.assertGreaterEqual(100 * (target + 1), 99 * baseline)
        self.assertEqual(strict_one_percent_target(100367271), 99363598)

    def test_arm_or_macho_artifacts_are_not_submission_binaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "binary"
            data = bytearray(20)
            data[:4] = b"\x7fELF"; data[4] = 2; data[5] = 1
            struct.pack_into("<H", data, 18, 183)
            p.write_bytes(data)
            self.assertFalse(linux_x86_elf(p))
            struct.pack_into("<H", data, 18, 62)
            p.write_bytes(data)
            self.assertTrue(linux_x86_elf(p))
            p.write_bytes(b"\xcf\xfa\xed\xfe" + bytes(16))
            self.assertFalse(linux_x86_elf(p))

    def test_small_roundtrip_without_resource_evidence_cannot_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for name in ["comp", "archive", "decoded"]:
                (p / name).write_bytes(b"small fixture")
            r = audit(p / "comp", p / "archive", p / "decoded", {}, option_bytes=7)
            self.assertFalse(r["technical_checks_pass"])
            self.assertFalse(r["checks"]["full_enwik9_size"])
            self.assertFalse(r["checks"]["isolated_no_network_no_gpu"])
            self.assertEqual(r["total_submission_bytes"], 2 * len(b"small fixture") + 7)
            with self.assertRaises(ValueError):
                audit(p / "comp", p / "archive", p / "decoded", {}, option_bytes=-1)


if __name__ == "__main__":
    unittest.main()
