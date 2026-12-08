"""Tests for NUMA locality protocol and safe CPU resource contention experiments."""

from __future__ import annotations

import unittest
from unittest import mock

from benchmarks.contention import run_contention_experiment
from benchmarks.numa.locality import (
    compute_vmstat_deltas,
    parse_numa_maps,
    run_numa_locality_experiment,
)
from benchmarks.schema import STATUS_NOT_RUN, STATUS_PASS, validate_v1_report
from benchmarks.workloads import WorkloadSpec


class TestNumaAndContention(unittest.TestCase):
    def test_parse_numa_maps_anon_pages(self) -> None:
        sample = "\n".join(
            [
                "55f123000000 default file=/usr/bin/python3 mapped=10 N0=10",
                "7f1000000000 bind:0 anon=4096 dirty=4096 N0=4096 kernelpagesize_kB=4",
                "7f2000000000 bind:1 anon=1024 dirty=1024 N0=24 N1=1000 kernelpagesize_kB=4",
            ]
        )
        parsed = parse_numa_maps(sample, anon_only=True)
        self.assertEqual(parsed["matched_mappings"], 2)
        self.assertEqual(parsed["pages_by_node"], {"0": 4120, "1": 1000})
        self.assertEqual(parsed["total_resident_pages"], 5120)
        self.assertAlmostEqual(parsed["page_share_by_node"]["0"], 4120 / 5120, places=3)

    def test_compute_vmstat_deltas(self) -> None:
        before = {"node0": {"numa_hit": 100, "numa_miss": 2}, "node1": {"numa_hit": 50, "numa_miss": 0}}
        after = {"node0": {"numa_hit": 140, "numa_miss": 2}, "node1": {"numa_hit": 75, "numa_miss": 3}}
        deltas = compute_vmstat_deltas(before, after)
        self.assertEqual(deltas["node0"], {"numa_hit": 40, "numa_miss": 0})
        self.assertEqual(deltas["node1"], {"numa_hit": 25, "numa_miss": 3})

    def test_single_node_numa_marks_not_run(self) -> None:
        fake_env = {
            "os": "Linux",
            "kernel": "6.8",
            "architecture": "x86_64",
            "python": "3.12",
            "cpu": {"model_name": "Single-Socket CPU"},
            "runtimes": {"torch": "2.9.1"},
            "numa": {
                "node_count": 1,
                "online_nodes": [0],
                "mems_allowed": [0],
                "accessible_nodes": [0],
                "multi_node_accessible": False,
                "classification": "single_node",
                "nodes": [{"node_id": 0, "memory_mib": {"free_mib": 4096.0}}],
            },
        }
        report = run_numa_locality_experiment(trials=2, iterations=10, warmup=2, environment=fake_env)
        self.assertEqual(report["status"], STATUS_NOT_RUN)
        self.assertIsNone(report["metrics"])
        self.assertIn("at least 2 accessible NUMA nodes", report["status_reason"])
        self.assertEqual(validate_v1_report(report), [])

    def test_virtual_numa_experiment_labeled_virtual_only(self) -> None:
        fake_env = {
            "os": "Linux",
            "kernel": "6.8",
            "architecture": "x86_64",
            "python": "3.12",
            "cpu": {"model_name": "QEMU Virtual CPU"},
            "runtimes": {"torch": "2.9.1"},
            "numa": {
                "node_count": 2,
                "online_nodes": [0, 1],
                "mems_allowed": [0, 1],
                "accessible_nodes": [0, 1],
                "multi_node_accessible": True,
                "classification": "virtual_numa",
                "host_type": "virtual",
                "hypervisor": "qemu",
                "nodes": [
                    {"node_id": 0, "memory_mib": {"free_mib": 4096.0}},
                    {"node_id": 1, "memory_mib": {"free_mib": 4096.0}},
                ],
            },
        }

        def fake_worker(**kwargs):
            mem_node = kwargs["mem_node"]
            is_remote = mem_node != kwargs["cpu_node"]
            lat = 1.4 if is_remote else 1.0
            bw = 12.0 if is_remote else 18.0
            return {
                "pid": 1234,
                "bandwidth": {"operation": "stream_triad_fp32", "bandwidth_gbps": bw, "median_ms": 5.0},
                "metrics": {
                    "p50_ms": lat,
                    "p95_ms": lat * 1.1,
                    "p99_ms": lat * 1.15,
                    "mean_ms": lat,
                    "min_ms": lat * 0.9,
                    "max_ms": lat * 1.2,
                    "stdev_ms": 0.05,
                    "iqr_ms": 0.05,
                    "cv_percent": 5.0,
                    "samples_per_second": 32000.0 / lat,
                    "total_measured_ms": lat * 10,
                    "measured_iterations": 10,
                },
                "startup_overhead": {"compilation_ms": None, "first_call_init_ms": 2.0, "warmup_total_ms": 1.0},
                "placement_numa_maps": {
                    "supported": True,
                    "pages_by_node": {str(mem_node): 2048},
                    "page_share_by_node": {str(mem_node): 1.0},
                },
                "correctness": {"checked": True, "passed": True, "finite_outputs": True, "reason": ""},
            }

        with (
            mock.patch("benchmarks.numa.locality.shutil.which", return_value="/usr/bin/numactl"),
            mock.patch("benchmarks.numa.locality._invoke_pinned_worker", side_effect=fake_worker),
            mock.patch("benchmarks.numa.locality.snapshot_node_vmstat", return_value={"node0": {"numa_hit": 10, "numa_miss": 0}}),
        ):
            report = run_numa_locality_experiment(trials=2, iterations=10, warmup=2, environment=fake_env)

        self.assertEqual(report["status"], STATUS_PASS)
        numa_block = report["experiment"]["numa"]
        self.assertEqual(numa_block["classification"], "virtual_numa")
        self.assertEqual(numa_block["evidence_validity"], "virtual_functionality_test_only")
        self.assertIn("does NOT prove physical", report["experiment"]["virtual_numa_disclaimer"])
        self.assertIn("NOT remote memory-access counts", report["experiment"]["vmstat_semantics_note"])
        self.assertAlmostEqual(numa_block["comparison"]["p50_latency_penalty_percent"], 40.0, places=1)
        self.assertEqual(validate_v1_report(report), [])

    def test_safe_contention_experiments_produce_valid_v1_reports(self) -> None:
        spec = WorkloadSpec(kind="mlp", batch=16, width=64, dtype="fp32", seed=42)
        for mode in ("affinity-cap", "cpu-noise"):
            res = run_contention_experiment(
                mode=mode,
                spec=spec,
                iterations=15,
                warmup=3,
                trials=2,
                threads=2,
                noise_workers=1,
                max_worker_seconds=10.0,
            )
            self.assertEqual(res["status"], STATUS_PASS)
            self.assertFalse(res["synthetic"])
            self.assertEqual(validate_v1_report(res["baseline_report"]), [])
            self.assertEqual(validate_v1_report(res["candidate_report"]), [])
            self.assertIsNotNone(res["comparison"])
            # Baseline and candidate must share identical workload keys so Go gate can compare them directly
            self.assertEqual(res["baseline_report"]["workload"], res["candidate_report"]["workload"])


if __name__ == "__main__":
    unittest.main()
