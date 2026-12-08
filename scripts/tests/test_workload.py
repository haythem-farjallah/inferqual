"""Black-box tests of the benchmark/gate interface used by orchestration."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class WorkloadCLI(unittest.TestCase):
    def test_small_cpu_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            subprocess.run([sys.executable, "benchmarks/inference.py", "--output", str(path),
                            "--device", "cpu", "--iterations", "3", "--warmup", "1"],
                           check=True, timeout=60)
            report = json.loads(path.read_text())
            self.assertEqual(report["workload"]["device"], "cpu")
            self.assertEqual(report["workload"]["iterations"], 3)
            self.assertGreater(report["metrics"]["p50_ms"], 0)
            self.assertGreaterEqual(report["metrics"]["p95_ms"], report["metrics"]["p50_ms"])
            if "correctness" in report:
                self.assertTrue(report["correctness"]["checked"])
                self.assertTrue(report["correctness"]["passed"])
                self.assertTrue(report["correctness"]["finite_outputs"])

    def test_unavailable_xla_reports_not_run_without_cpu_fallback(self):
        help_out = subprocess.run(
            [sys.executable, "benchmarks/inference.py", "--help"],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout
        if "xla" not in help_out:
            self.skipTest("updated --device xla CLI not present in this checkout")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tpu.json"
            proc = subprocess.run(
                [sys.executable, "benchmarks/inference.py", "--output", str(path),
                 "--device", "xla", "--iterations", "3", "--warmup", "1"],
                capture_output=True, text=True, timeout=60,
            )
            if proc.returncode == 0:
                report = json.loads(path.read_text())
                self.assertIn(report["workload"]["device"], {"tpu-jax", "tpu-torch-xla"})
            else:
                self.assertEqual(proc.returncode, 2)
                report = json.loads(path.read_text())
                self.assertEqual(report["status"], "NOT_RUN")
                self.assertIsNone(report["metrics"])
