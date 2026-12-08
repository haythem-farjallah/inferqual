"""Tests for CUDA GPU and XLA/JAX TPU qualification, including strict no-CPU-fallback guarantees."""

from __future__ import annotations

import types
import unittest
from unittest import mock

import numpy as np
import torch

from benchmarks.discovery import _probe_jax_tpu, _probe_torch_xla_tpu
from benchmarks.gpu.cuda_runner import run_cuda_benchmark
from benchmarks.schema import STATUS_NOT_RUN, STATUS_PASS, validate_v1_report
from benchmarks.tpu.xla_runner import run_tpu_benchmark
from benchmarks.workloads import WorkloadSpec


class _FakeJaxDevice:
    def __init__(self, platform: str, device_kind: str = "TPU v5e", dev_id: int = 0) -> None:
        self.platform = platform
        self.device_kind = device_kind
        self.id = dev_id
        self.process_index = 0
        self.coords = (0, 0, 0)
        self.core_on_chip = 0

    def memory_stats(self) -> dict[str, int]:
        return {"bytes_in_use": 1024, "peak_bytes_in_use": 2048, "bytes_limit": 16 * 1024**3}


class _FakeJaxModule:
    __version__ = "0.4.35-mock"

    def __init__(self, devices_by_backend: dict[str, list[_FakeJaxDevice]]) -> None:
        self._devices = devices_by_backend
        self.block_calls = 0
        self.lower_calls = 0
        self.nn = types.SimpleNamespace(
            relu=lambda x: np.maximum(x, 0.0),
            softmax=lambda x, axis=-1: np.exp(x - np.max(x, axis=axis, keepdims=True))
            / np.sum(np.exp(x - np.max(x, axis=axis, keepdims=True)), axis=axis, keepdims=True),
        )

    def devices(self, backend: str | None = None) -> list[_FakeJaxDevice]:
        key = backend or "cpu"
        if key not in self._devices:
            raise RuntimeError(f"Unknown backend {key}")
        return list(self._devices[key])

    def process_count(self) -> int:
        return 1

    def device_put(self, arr: np.ndarray, device: _FakeJaxDevice) -> np.ndarray:
        return np.asarray(arr)

    def block_until_ready(self, arr: np.ndarray) -> np.ndarray:
        self.block_calls += 1
        return arr

    def jit(self, fn):
        outer = self

        class _Jitted:
            def lower(self, *args):
                outer.lower_calls += 1

                class _Lowered:
                    def compile(self):
                        return lambda *a: fn(*a)

                return _Lowered()

            def __call__(self, *args):
                return fn(*args)

        return _Jitted()


class TestAcceleratorQualification(unittest.TestCase):
    def test_cuda_unavailable_returns_not_run_no_cpu_fallback(self) -> None:
        fake_env = {
            "os": "Linux",
            "kernel": "6.8",
            "architecture": "x86_64",
            "python": "3.12",
            "runtimes": {"torch": "2.9.1"},
            "accelerators": {
                "cuda": {
                    "available": False,
                    "device_count": 0,
                    "devices": [],
                    "reason": "Simulated host without CUDA GPU",
                }
            },
        }
        spec = WorkloadSpec(kind="mlp", batch=16, width=64, dtype="fp32", seed=42)
        report = run_cuda_benchmark(spec=spec, iterations=10, warmup=2, environment=fake_env)
        self.assertEqual(report["status"], STATUS_NOT_RUN)
        self.assertIsNone(report["metrics"])
        self.assertEqual(report["workload"]["device"], "cuda")
        self.assertIn("no silent CPU fallback", report["status_reason"])
        self.assertEqual(validate_v1_report(report), [])

    @unittest.skipUnless(torch.cuda.is_available(), "Real CUDA GPU hardware required for this test")
    def test_real_cuda_gpu_mlp_and_matmul_qualification(self) -> None:
        for kind in ("mlp", "matmul"):
            spec = WorkloadSpec(kind=kind, batch=32, width=256, dtype="fp32", seed=42)
            report = run_cuda_benchmark(spec=spec, iterations=30, warmup=5, trials=2, measure_pcie=(kind == "mlp"))
            self.assertEqual(report["status"], STATUS_PASS, msg=report.get("status_reason"))
            self.assertEqual(validate_v1_report(report), [])
            self.assertEqual(report["workload"]["device"], "cuda")
            self.assertNotEqual(report["workload"]["hardware"], "unavailable")
            self.assertTrue(report["correctness"]["passed"])
            self.assertTrue(report["correctness"]["finite_outputs"])
            exp = report["experiment"]
            self.assertGreater(exp["memory"]["peak_allocated_bytes"], 0)
            self.assertIsNone(exp["startup_overhead"]["compilation_ms"])
            self.assertFalse(exp["startup_overhead"]["compilation_applicable"])
            self.assertGreater(exp["startup_overhead"]["first_call_init_ms"], 0)
            self.assertGreater(exp["trials"][0]["cuda_event_metrics"]["p50_ms"], 0)
            if kind == "mlp":
                self.assertTrue(exp["accelerator"]["pcie_transfer"]["supported"])
                self.assertGreater(exp["accelerator"]["pcie_transfer"]["h2d_bandwidth_gbps"], 0)

    def test_tpu_unavailable_returns_not_run_no_cpu_fallback(self) -> None:
        fake_env = {
            "os": "Linux",
            "kernel": "6.8",
            "architecture": "x86_64",
            "python": "3.12",
            "runtimes": {"torch": "2.9.1"},
            "accelerators": {
                "tpu": {
                    "available": False,
                    "preferred_backend": None,
                    "available_backends": [],
                    "jax": {"installed": False, "tpu_available": False, "reason": "jax not installed"},
                    "torch_xla": {"installed": False, "tpu_available": False, "reason": "torch_xla not installed"},
                    "reason": "No real TPU hardware detected.",
                }
            },
        }
        spec = WorkloadSpec(kind="matmul", batch=32, width=128, dtype="fp32", seed=42)
        report = run_tpu_benchmark(spec=spec, backend="auto", iterations=10, warmup=2, environment=fake_env)
        self.assertEqual(report["status"], STATUS_NOT_RUN)
        self.assertIsNone(report["metrics"])
        self.assertIn("no silent CPU fallback", report["status_reason"])
        self.assertEqual(validate_v1_report(report), [])

    def test_jax_cpu_only_is_rejected_as_not_tpu(self) -> None:
        fake_jax = _FakeJaxModule(devices_by_backend={"cpu": [_FakeJaxDevice(platform="cpu", device_kind="cpu")]})
        with mock.patch("benchmarks.discovery.importlib.import_module", side_effect=lambda name: fake_jax if name == "jax" else (_ for _ in ()).throw(ImportError(name))):
            res = _probe_jax_tpu()
            self.assertTrue(res["installed"])
            self.assertFalse(res["tpu_available"])

        # Even if devices("tpu") somehow returned a CPU-platform device, platform check must reject it
        fake_jax_spoof = _FakeJaxModule(devices_by_backend={"tpu": [_FakeJaxDevice(platform="cpu", device_kind="cpu")]})
        with mock.patch("benchmarks.discovery.importlib.import_module", side_effect=lambda name: fake_jax_spoof if name == "jax" else (_ for _ in ()).throw(ImportError(name))):
            res2 = _probe_jax_tpu()
            self.assertFalse(res2["tpu_available"])

    def test_torch_xla_cpu_device_is_rejected_as_not_tpu(self) -> None:
        fake_txla = types.SimpleNamespace(__version__="2.5.0-mock")
        fake_runtime = types.SimpleNamespace(device_type=lambda: "CPU")

        def fake_import(name: str):
            if name == "torch_xla":
                return fake_txla
            if name == "torch_xla.runtime":
                return fake_runtime
            raise ImportError(name)

        with mock.patch("benchmarks.discovery.importlib.import_module", side_effect=fake_import):
            res = _probe_torch_xla_tpu()
            self.assertTrue(res["installed"])
            self.assertFalse(res["tpu_available"])
            self.assertIn("refusing CPU/GPU XLA fallback", res["reason"])

    def test_mocked_jax_tpu_execution_separates_compile_and_syncs(self) -> None:
        fake_tpu_dev = _FakeJaxDevice(platform="tpu", device_kind="TPU v5e", dev_id=0)
        fake_jax = _FakeJaxModule(devices_by_backend={"tpu": [fake_tpu_dev]})
        fake_jnp = types.SimpleNamespace(
            float32=np.float32,
            float16=np.float16,
            bfloat16=np.float32,
            asarray=lambda x, dtype=None: np.asarray(x, dtype=dtype),
            matmul=np.matmul,
        )
        fake_env = {
            "os": "Linux",
            "kernel": "6.8",
            "architecture": "x86_64",
            "python": "3.12",
            "runtimes": {"jax": "0.4.35-mock", "jaxlib": "0.4.35-mock"},
            "accelerators": {
                "tpu": {
                    "available": True,
                    "preferred_backend": "jax",
                    "available_backends": ["jax"],
                    "jax": {
                        "installed": True,
                        "version": "0.4.35-mock",
                        "jaxlib_version": "0.4.35-mock",
                        "tpu_available": True,
                        "device_count": 1,
                        "process_count": 1,
                        "device_kind": "TPU v5e",
                    },
                }
            },
        }

        def fake_import(name: str):
            if name == "jax":
                return fake_jax
            if name == "jax.numpy":
                return fake_jnp
            raise ImportError(name)

        spec = WorkloadSpec(kind="mlp", batch=8, width=32, dtype="fp32", seed=42)
        with mock.patch("benchmarks.tpu.xla_runner.importlib.import_module", side_effect=fake_import):
            report = run_tpu_benchmark(
                spec=spec,
                backend="jax",
                iterations=10,
                warmup=3,
                trials=2,
                environment=fake_env,
            )

        self.assertEqual(report["status"], STATUS_PASS, msg=report.get("status_reason"))
        self.assertEqual(validate_v1_report(report), [])
        self.assertEqual(report["workload"]["device"], "tpu-jax")
        self.assertEqual(report["workload"]["hardware"], "TPU v5e")
        self.assertTrue(report["correctness"]["passed"])
        self.assertTrue(report["correctness"]["finite_outputs"])
        self.assertEqual(fake_jax.lower_calls, 2)
        # Per trial: 1 first_exec + 2 remaining warmup + 10 timed = 13 block_until_ready calls -> 26 total
        self.assertEqual(fake_jax.block_calls, 26)
        so = report["experiment"]["startup_overhead"]
        self.assertTrue(so["compilation_applicable"])
        self.assertTrue(so["compilation_separated_from_init"])
        self.assertIsNotNone(so["compilation_ms"])
        self.assertIsNotNone(so["first_call_init_ms"])
        self.assertTrue(report["experiment"]["memory"]["supported"])

    def test_mocked_torch_xla_tpu_execution_separates_compile_and_syncs(self) -> None:
        counters = {"mark_step": 0, "wait_ops": 0}

        class _FakeXM:
            @staticmethod
            def xla_device():
                return torch.device("cpu")

            @staticmethod
            def xla_device_hw(dev):
                return "TPU"

            @staticmethod
            def mark_step():
                counters["mark_step"] += 1

            @staticmethod
            def wait_device_ops():
                counters["wait_ops"] += 1

            @staticmethod
            def get_memory_info(dev):
                return {"kb_free": 8192000, "kb_total": 16384000}

        fake_env = {
            "os": "Linux",
            "kernel": "6.8",
            "architecture": "x86_64",
            "python": "3.12",
            "runtimes": {"torch": str(torch.__version__), "torch_xla": "2.5.0-mock"},
            "accelerators": {
                "tpu": {
                    "available": True,
                    "preferred_backend": "torch_xla",
                    "available_backends": ["torch_xla"],
                    "torch_xla": {
                        "installed": True,
                        "version": "2.5.0-mock",
                        "tpu_available": True,
                        "device_count": 1,
                        "device_kind": "TPU v5e (torch_xla)",
                        "pjrt_device": "TPU",
                    },
                }
            },
        }

        def fake_import(name: str):
            if name == "torch":
                return torch
            if name == "torch_xla.core.xla_model":
                return _FakeXM
            raise ImportError(name)

        spec = WorkloadSpec(kind="matmul", batch=16, width=32, dtype="fp32", seed=42)
        with mock.patch("benchmarks.tpu.xla_runner.importlib.import_module", side_effect=fake_import):
            report = run_tpu_benchmark(
                spec=spec,
                backend="torch_xla",
                iterations=10,
                warmup=3,
                trials=2,
                environment=fake_env,
            )

        self.assertEqual(report["status"], STATUS_PASS, msg=report.get("status_reason"))
        self.assertEqual(validate_v1_report(report), [])
        self.assertEqual(report["workload"]["device"], "tpu-torch-xla")
        self.assertEqual(report["workload"]["hardware"], "TPU v5e (torch_xla)")
        self.assertTrue(report["correctness"]["passed"])
        self.assertTrue(report["correctness"]["finite_outputs"])
        # Per trial: 1 setup sync + 1 cold + 2 warmup + 10 timed = 14 -> 28 total
        self.assertEqual(counters["mark_step"], 28)
        self.assertEqual(counters["wait_ops"], 28)
        so = report["experiment"]["startup_overhead"]
        self.assertTrue(so["compilation_applicable"])
        self.assertFalse(so["compilation_separated_from_init"])
        self.assertIsNone(so["compilation_ms"])
        self.assertGreater(so["first_call_init_ms"], 0)
        self.assertTrue(report["experiment"]["memory"]["supported"])


if __name__ == "__main__":
    unittest.main()
