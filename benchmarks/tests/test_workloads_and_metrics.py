"""Tests for deterministic workloads, numerical correctness, timing, and trial aggregation."""

from __future__ import annotations

import unittest
import numpy as np

from benchmarks.inference import run_cpu_benchmark
from benchmarks.metrics import aggregate_trials, percentile, summarize_latencies
from benchmarks.schema import STATUS_PASS, validate_v1_report
from benchmarks.workloads import (
    WorkloadSpec,
    build_deterministic_parameters_numpy,
    compute_cpu_reference_numpy,
    verify_numerical_correctness,
)


class TestWorkloadsAndMetrics(unittest.TestCase):
    def test_default_mlp_model_id_and_full_workload_identity(self) -> None:
        mlp = WorkloadSpec(kind="mlp", batch=32, width=256, dtype="fp32", seed=42)
        self.assertEqual(mlp.model_id, "mlp-2layer-fp32-seed42-v1")
        self.assertEqual(mlp.flops_per_iteration, 4.0 * 32 * 256 * 256)

        mm = WorkloadSpec(kind="matmul", batch=1024, width=512, dtype="bf16", seed=7)
        self.assertEqual(mm.model_id, "matmul-gemm-m1024xk512xn512-bf16-seed7-v1")
        self.assertEqual(mm.flops_per_iteration, 2.0 * 1024 * 512 * 512)

        tr1 = WorkloadSpec(kind="transformer", batch=16, width=256, dtype="fp32", seed=42, seq_len=16)
        tr2 = WorkloadSpec(kind="transformer", batch=16, width=256, dtype="fp32", seed=42, seq_len=32)
        self.assertEqual(tr1.model_id, "transformer-1layer-h8-s16-d256-ff512-fp32-seed42-v1")
        self.assertNotEqual(tr1.model_id, tr2.model_id)
        self.assertEqual(tr1.identity_metadata["sequence_length"], 16)
        self.assertEqual(tr1.identity_metadata["dtype"], "fp32")
        self.assertEqual(tr1.identity_metadata["seed"], 42)
        self.assertIsNone(tr1.identity_metadata["computation_precision"])

    def test_matmul_precision_encodes_distinct_workload_identity(self) -> None:
        for kind in ("mlp", "matmul", "transformer"):
            base = WorkloadSpec(kind=kind, batch=16, width=64, dtype="fp32", seed=42, seq_len=16)
            p_def = WorkloadSpec(kind=kind, batch=16, width=64, dtype="fp32", seed=42, seq_len=16, matmul_precision="default")
            p_hi = WorkloadSpec(kind=kind, batch=16, width=64, dtype="fp32", seed=42, seq_len=16, matmul_precision="highest")
            self.assertNotIn("-mp_", base.model_id)
            self.assertIn("-mp_default-", p_def.model_id)
            self.assertIn("-mp_highest-", p_hi.model_id)
            self.assertNotEqual(p_def.model_id, p_hi.model_id)
            self.assertEqual(p_def.identity_metadata["computation_precision"], "default")
            self.assertEqual(p_hi.identity_metadata["computation_precision"], "highest")

    def test_deterministic_parameters_identical_across_calls(self) -> None:
        for kind in ("mlp", "matmul", "transformer"):
            spec = WorkloadSpec(kind=kind, batch=8, width=32, dtype="fp32", seed=42, seq_len=8)
            p1 = build_deterministic_parameters_numpy(spec)
            p2 = build_deterministic_parameters_numpy(spec)
            self.assertEqual(set(p1.keys()), set(p2.keys()))
            for k in p1:
                np.testing.assert_array_equal(p1[k], p2[k])

            ref1 = compute_cpu_reference_numpy(spec, p1)
            ref2 = compute_cpu_reference_numpy(spec, p2)
            np.testing.assert_array_equal(ref1, ref2)

    def test_numerical_correctness_checks(self) -> None:
        ref = np.array([[1.0, -2.0], [3.5, 0.25]], dtype=np.float32)

        ok = verify_numerical_correctness(ref + 1e-6, ref, dtype="fp32")
        self.assertTrue(ok["passed"])
        self.assertTrue(ok["finite_outputs"])

        nan_out = ref.copy()
        nan_out[0, 1] = np.nan
        bad_nan = verify_numerical_correctness(nan_out, ref, dtype="fp32")
        self.assertFalse(bad_nan["passed"])
        self.assertFalse(bad_nan["finite_outputs"])

        drifted = ref + 0.5
        bad_drift = verify_numerical_correctness(drifted, ref, dtype="fp32")
        self.assertFalse(bad_drift["passed"])
        self.assertIn("tolerance", bad_drift["reason"])

        bad_shape = verify_numerical_correctness(ref.reshape(4), ref, dtype="fp32")
        self.assertFalse(bad_shape["passed"])
        self.assertFalse(bad_shape["shape_match"])

    def test_latency_summary_and_trial_aggregation(self) -> None:
        durs = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertEqual(percentile(durs, 0.95), 5.0)
        summary = summarize_latencies(durs, batch_size=32, flops_per_iter=1e6)
        self.assertEqual(summary["p50_ms"], 3.0)
        self.assertGreaterEqual(summary["p95_ms"], summary["p50_ms"])
        self.assertGreater(summary["samples_per_second"], 0)
        self.assertGreater(summary["gflops"], 0)

        trials = [
            {
                "trial_index": i,
                "metrics": summarize_latencies([1.0 + 0.1 * i, 1.2 + 0.1 * i, 1.4 + 0.1 * i], batch_size=16, flops_per_iter=1e6),
                "startup_overhead": {"compilation_ms": None, "first_call_init_ms": 5.0 + i, "warmup_total_ms": 2.0 + i},
            }
            for i in range(5)
        ]
        agg = aggregate_trials(trials)
        self.assertEqual(agg["trials_summary"]["count"], 5)
        self.assertEqual(agg["trials_summary"]["aggregation"], "median_across_trials")
        self.assertGreaterEqual(agg["metrics"]["p95_ms"], agg["metrics"]["p50_ms"])
        self.assertEqual(set(agg["metrics"].keys()), {"p50_ms", "p95_ms", "samples_per_second"})
        self.assertIn("first_call_init_ms", agg["trials_summary"])

    def test_cpu_benchmark_workloads_and_repeated_trials(self) -> None:
        for kind in ("mlp", "matmul", "transformer"):
            spec = WorkloadSpec(kind=kind, batch=8, width=32, dtype="fp32", seed=42, seq_len=8)
            report = run_cpu_benchmark(spec=spec, iterations=15, warmup=4, trials=3, threads=1)
            self.assertEqual(report["status"], STATUS_PASS)
            self.assertEqual(validate_v1_report(report), [])
            self.assertTrue(report["correctness"]["passed"])
            self.assertTrue(report["correctness"]["finite_outputs"])
            exp = report["experiment"]
            self.assertEqual(exp["trials_summary"]["count"], 3)
            self.assertIsNone(exp["startup_overhead"]["compilation_ms"])
            self.assertFalse(exp["startup_overhead"]["compilation_applicable"])
            self.assertGreater(exp["startup_overhead"]["first_call_init_ms"], 0)
            self.assertGreater(exp["extended_metrics"]["gflops"], 0)
            self.assertFalse(exp["synthetic_delay"])
            if kind == "transformer":
                self.assertGreater(exp["extended_metrics"]["tokens_per_second"], 0)
            if kind == "matmul":
                self.assertGreater(exp["extended_metrics"]["matrices_per_second"], 0)


if __name__ == "__main__":
    unittest.main()
