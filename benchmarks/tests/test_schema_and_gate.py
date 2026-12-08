"""Tests for v1 report schema validation, NOT_RUN guardrails, and Go gate compatibility."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.schema import (
    STATUS_FAIL,
    STATUS_NOT_RUN,
    STATUS_PASS,
    build_not_run_report,
    unsupported_telemetry,
    validate_v1_report,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class TestSchemaValidation(unittest.TestCase):
    def _valid_report(self) -> dict:
        return {
            "schema_version": 1,
            "status": STATUS_PASS,
            "workload": {
                "model": "mlp-2layer-fp32-seed42-v1",
                "batch": 32,
                "width": 256,
                "threads": 1,
                "device": "cpu",
                "runtime": "2.9.1",
                "hardware": "Test CPU",
                "iterations": 20,
                "warmup": 5,
            },
            "correctness": {"checked": True, "passed": True},
            "metrics": {
                "p50_ms": 0.5,
                "p95_ms": 0.7,
                "samples_per_second": 60000.0,
            },
        }

    def test_valid_pass_report(self) -> None:
        self.assertEqual(validate_v1_report(self._valid_report()), [])

    def test_rejects_unknown_top_level_and_metrics_fields(self) -> None:
        r = self._valid_report()
        r["extra_top"] = {}
        errs = validate_v1_report(r)
        self.assertTrue(any("unknown top-level" in e for e in errs))

        r2 = self._valid_report()
        r2["metrics"]["gflops"] = 100.0
        errs2 = validate_v1_report(r2)
        self.assertTrue(any("unknown metrics" in e for e in errs2))

    def test_rejects_checked_false_with_passed_true(self) -> None:
        r = self._valid_report()
        r["correctness"] = {"checked": False, "passed": True, "finite_outputs": True}
        errs = validate_v1_report(r)
        self.assertTrue(any("checked is false" in e for e in errs))

    def test_sanitize_command_redacts_home_paths(self) -> None:
        from benchmarks.schema import sanitize_command

        home = str(Path.home())
        cleaned = sanitize_command(
            [f"{home}/venv/bin/python3", str(REPO_ROOT / "benchmarks/inference.py"), "--output", f"{home}/secret/out.json"],
            repo_dir=REPO_ROOT,
        )
        self.assertEqual(cleaned[0], "python3")
        self.assertEqual(cleaned[1], "benchmarks/inference.py")
        self.assertNotIn(home, " ".join(cleaned))

    def test_colab_notebook_is_valid_ipynb(self) -> None:
        nb_path = REPO_ROOT / "notebooks/inferqual_tpu_colab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(nb["metadata"]["colab"]["accelerator"], "TPU")
        self.assertGreaterEqual(len(nb["cells"]), 5)

    def test_rejects_p95_less_than_p50(self) -> None:
        r = self._valid_report()
        r["metrics"]["p95_ms"] = 0.2
        errs = validate_v1_report(r)
        self.assertTrue(any("p95_ms" in e for e in errs))

    def test_rejects_non_finite_or_zero_metrics(self) -> None:
        r = self._valid_report()
        r["metrics"]["samples_per_second"] = float("nan")
        errs = validate_v1_report(r)
        self.assertTrue(any("samples_per_second" in e for e in errs))

        r2 = self._valid_report()
        r2["metrics"]["p50_ms"] = 0.0
        self.assertTrue(validate_v1_report(r2))

    def test_rejects_pass_with_failing_correctness(self) -> None:
        r = self._valid_report()
        r["correctness"] = {"checked": True, "passed": False}
        errs = validate_v1_report(r)
        self.assertTrue(any("correctness" in e for e in errs))

    def test_not_run_report_valid_and_has_null_metrics(self) -> None:
        r = build_not_run_report(
            workload=self._valid_report()["workload"],
            environment={"os": "Linux"},
            reason="No real TPU hardware detected",
        )
        self.assertEqual(r["status"], STATUS_NOT_RUN)
        self.assertIsNone(r["metrics"])
        self.assertEqual(validate_v1_report(r), [])

    def test_not_run_cannot_carry_passing_metrics(self) -> None:
        r = build_not_run_report(
            workload=self._valid_report()["workload"],
            environment={"os": "Linux"},
            reason="Unavailable hardware",
        )
        r["metrics"] = {"p50_ms": 0.5, "p95_ms": 0.7, "samples_per_second": 50000.0}
        errs = validate_v1_report(r)
        self.assertTrue(any("NOT_RUN" in e for e in errs))

    def test_fail_report_requires_reason(self) -> None:
        r = self._valid_report()
        r["status"] = STATUS_FAIL
        r["metrics"] = None
        errs = validate_v1_report(r)
        self.assertTrue(any("status_reason" in e for e in errs))

    def test_unsupported_telemetry_uses_null_not_zero(self) -> None:
        tel = unsupported_telemetry("DCGM not installed")
        self.assertFalse(tel["supported"])
        self.assertIsNone(tel["value"])
        self.assertIn("DCGM", tel["reason"])

    @unittest.skipUnless(shutil.which("go"), "go toolchain required for Go gate integration check")
    def test_python_reports_compatible_with_go_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base_path = tmp_dir / "baseline.json"
            inj_path = tmp_dir / "injected.json"
            tpu_path = tmp_dir / "tpu_not_run.json"

            # Generate real CPU baseline via preserved CLI flags
            p1 = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "benchmarks/inference.py"),
                    "--output",
                    str(base_path),
                    "--device",
                    "cpu",
                    "--batch",
                    "16",
                    "--width",
                    "64",
                    "--iterations",
                    "20",
                    "--warmup",
                    "5",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p1.returncode, 0, msg=p1.stderr)

            # Generate deliberately degraded candidate via --inject-delay-ms
            p2 = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "benchmarks/inference.py"),
                    "--output",
                    str(inj_path),
                    "--device",
                    "cpu",
                    "--batch",
                    "16",
                    "--width",
                    "64",
                    "--iterations",
                    "20",
                    "--warmup",
                    "5",
                    "--inject-delay-ms",
                    "5",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p2.returncode, 0, msg=p2.stderr)

            # Generate TPU NOT_RUN report
            p3 = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "benchmarks/inference.py"),
                    "--output",
                    str(tpu_path),
                    "--device",
                    "xla",
                    "--batch",
                    "16",
                    "--width",
                    "64",
                    "--iterations",
                    "20",
                    "--warmup",
                    "5",
                    "--allow-not-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p3.returncode, 0, msg=p3.stderr)
            tpu_data = json.loads(tpu_path.read_text(encoding="utf-8"))
            self.assertEqual(tpu_data["status"], STATUS_NOT_RUN)

            # Build inferqual binary in temp dir so we observe exact exit codes (0, 1, 2)
            gate_bin = tmp_dir / "inferqual"
            build_proc = subprocess.run(
                ["go", "build", "-o", str(gate_bin), "./cmd/inferqual"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(build_proc.returncode, 0, msg=build_proc.stderr)

            # Self-comparison passes Go gate (exit 0)
            g_pass = subprocess.run(
                [
                    str(gate_bin),
                    "--baseline",
                    str(base_path),
                    "--candidate",
                    str(base_path),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(g_pass.returncode, 0, msg=g_pass.stderr + g_pass.stdout)

            # Injected delay fails Go gate with regression (exit 1)
            g_fail = subprocess.run(
                [
                    str(gate_bin),
                    "--baseline",
                    str(base_path),
                    "--candidate",
                    str(inj_path),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(g_fail.returncode, 1, msg=g_fail.stderr + g_fail.stdout)

            # NOT_RUN report MUST be rejected by Go gate (exit 2), never pass!
            g_not_run = subprocess.run(
                [
                    str(gate_bin),
                    "--baseline",
                    str(base_path),
                    "--candidate",
                    str(tpu_path),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(g_not_run.returncode, 2, msg=g_not_run.stderr + g_not_run.stdout)

    @unittest.skipUnless(shutil.which("go"), "go toolchain required for Go gate integration check")
    def test_strict_compatibility_with_updated_go_core_engine(self) -> None:
        import os

        core_dir = Path(os.environ.get("INFERQUAL_CORE_DIR") or (REPO_ROOT.parent / "inferqual-core"))
        if not (core_dir / "internal/gate/compare.go").is_file():
            self.skipTest(f"Updated Go core engine not found at {core_dir}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            core_bin = tmp_dir / "inferqual-core"
            build_proc = subprocess.run(
                ["go", "build", "-o", str(core_bin), "./cmd/inferqual"],
                cwd=str(core_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(build_proc.returncode, 0, msg=build_proc.stderr)

            cpu_tr16 = tmp_dir / "cpu-tr-s16.json"
            cpu_tr32 = tmp_dir / "cpu-tr-s32.json"
            cpu_inj = tmp_dir / "cpu-tr-s16-inj.json"
            tpu_nr = tmp_dir / "tpu-not-run.json"

            for out_p, extra in (
                (cpu_tr16, ["--device", "cpu", "--workload", "transformer", "--seq-len", "16"]),
                (cpu_tr32, ["--device", "cpu", "--workload", "transformer", "--seq-len", "32"]),
                (cpu_inj, ["--device", "cpu", "--workload", "transformer", "--seq-len", "16", "--inject-delay-ms", "5"]),
                (tpu_nr, ["--device", "xla", "--workload", "matmul", "--allow-not-run"]),
            ):
                p = subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "benchmarks/inference.py"),
                        "--output",
                        str(out_p),
                        "--batch",
                        "8",
                        "--width",
                        "32",
                        "--iterations",
                        "12",
                        "--warmup",
                        "3",
                        *extra,
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p.returncode, 0, msg=p.stderr)

            # 1) Strict Parse + --require-correctness + --max-p50-regression passes on self-comparison (exit 0)
            r_pass = subprocess.run(
                [
                    str(core_bin),
                    "--baseline",
                    str(cpu_tr16),
                    "--candidate",
                    str(cpu_tr16),
                    "--require-correctness",
                    "--max-p50-regression",
                    "25",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_pass.returncode, 0, msg=r_pass.stderr + r_pass.stdout)

            # 2) Injected delay fails with exit 1 under strict core engine
            r_fail = subprocess.run(
                [
                    str(core_bin),
                    "--baseline",
                    str(cpu_tr16),
                    "--candidate",
                    str(cpu_inj),
                    "--require-correctness",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_fail.returncode, 1, msg=r_fail.stderr + r_fail.stdout)

            # 3) Different sequence length is rejected as incomparable (exit 2)
            r_seq = subprocess.run(
                [
                    str(core_bin),
                    "--baseline",
                    str(cpu_tr16),
                    "--candidate",
                    str(cpu_tr32),
                    "--require-correctness",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_seq.returncode, 2, msg=r_seq.stderr + r_seq.stdout)
            self.assertIn("workload.model", r_seq.stderr)

            # 4) NOT_RUN TPU report is rejected cleanly with status NOT_RUN (exit 2)
            r_nr = subprocess.run(
                [
                    str(core_bin),
                    "--baseline",
                    str(cpu_tr16),
                    "--candidate",
                    str(tpu_nr),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_nr.returncode, 2, msg=r_nr.stderr + r_nr.stdout)
            self.assertIn("NOT_RUN", r_nr.stderr)


if __name__ == "__main__":
    unittest.main()
