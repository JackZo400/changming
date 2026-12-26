"""Offline checks. No training or downloads."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from run import save_report
from summarize import read_result, result_files


class ToolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_data_check_never_starts_training(self):
        out = self.root / "unused"
        cmd = [sys.executable, str(Path(__file__).with_name("run.py")), "--check-data",
               "--py-twisted-root", str(self.root), "--c-headers-root", str(self.root),
               "--py-numpy-root", str(self.root), "--out", str(out)]
        failed = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(failed.returncode, 2)
        self.assertIn("py_twisted", failed.stderr)
        for suffix in (".py", ".h"):
            (self.root / ("sample" + suffix)).write_bytes(b"x" * 1024)
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.count("train="), 3)
        self.assertFalse(out.exists())

    def test_report_survives_encoding_failure(self):
        path = self.root / "A1.json"
        save_report(path, {"seed": 1})
        with self.assertRaises(TypeError):
            save_report(path, {"seed": object()})
        self.assertEqual(json.loads(path.read_text()), {"seed": 1})
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_only_count_final_reports(self):
        out = self.root / "out_a"
        (out / "A1").mkdir(parents=True)
        data = {"arm": "A1", "seed": 7, "stages": [{"row": [{"bpc": 1}] * 3}]}
        save_report(out / "A1" / "log.json", data)
        report = out / "A1.json"
        save_report(report, data)
        for directory in (self.root, out):
            self.assertEqual(result_files(directory), [report])
        self.assertEqual(read_result(report)["bpc"], [1] * 3)
        data["stages"][0]["row"].pop()
        save_report(report, data)
        with self.assertRaises(ValueError):
            read_result(report)


if __name__ == "__main__":
    unittest.main()
