"""Deterministic AI workloads (MLP, GEMM matmul, Transformer) and numerical correctness."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np


DTYPE_TOLERANCES: dict[str, dict[str, float]] = {
    "fp32": {"atol": 1e-4, "rtol": 1e-4},
    "fp16": {"atol": 5e-2, "rtol": 2e-2},
    "bf16": {"atol": 5e-2, "rtol": 2e-2},
}


def attention_heads_for_width(width: int) -> int:
    """Deterministically choose attention head count dividing width."""
    for candidate in (8, 4, 2, 1):
        if width % candidate == 0:
            return candidate
    return 1


@dataclass(frozen=True)
class WorkloadSpec:
    kind: str  # "mlp" | "matmul" | "transformer"
    batch: int
    width: int
    dtype: str = "fp32"
    seed: int = 42
    seq_len: int = 16
    matmul_precision: str | None = None

    @property
    def nhead(self) -> int:
        return attention_heads_for_width(self.width)

    @property
    def ffn_dim(self) -> int:
        return self.width * 2

    @property
    def model_id(self) -> str:
        """Canonical workload model string encoding config, dtype, dimensions, seq_len, and seed.

        Note: workload.batch and workload.width are also strictly compared by internal/gate.
        For default MLP FP32 seed 42, this preserves exact v0.1 model identity
        'mlp-2layer-fp32-seed42-v1' while still uniquely identifying batch/width via
        workload.batch and workload.width.
        """
        prec = f"-mp_{self.matmul_precision}" if self.matmul_precision else ""
        if self.kind == "mlp":
            return f"mlp-2layer-{self.dtype}{prec}-seed{self.seed}-v1"
        if self.kind == "matmul":
            return f"matmul-gemm-m{self.batch}xk{self.width}xn{self.width}-{self.dtype}{prec}-seed{self.seed}-v1"
        if self.kind == "transformer":
            return (
                f"transformer-1layer-h{self.nhead}-s{self.seq_len}-d{self.width}"
                f"-ff{self.ffn_dim}-{self.dtype}{prec}-seed{self.seed}-v1"
            )
        raise ValueError(f"unsupported workload kind: {self.kind}")

    @property
    def identity_metadata(self) -> dict[str, Any]:
        """Structured workload identity recorded in experiment.workload_identity."""
        if self.kind == "mlp":
            return {
                "kind": "mlp",
                "model_id": self.model_id,
                "dtype": self.dtype,
                "computation_precision": self.matmul_precision,
                "seed": self.seed,
                "dimensions": {"batch": self.batch, "in_features": self.width, "hidden": self.width, "out_features": self.width},
                "sequence_length": None,
                "model_config": {"layers": 2, "activation": "relu", "bias": True},
                "throughput_unit": "samples_per_second",
                "flop_formula": "4 * batch * width^2 (2 GEMM layers, 2*M*N*K convention)",
            }
        if self.kind == "matmul":
            return {
                "kind": "matmul",
                "model_id": self.model_id,
                "dtype": self.dtype,
                "computation_precision": self.matmul_precision,
                "seed": self.seed,
                "dimensions": {"M": self.batch, "K": self.width, "N": self.width},
                "sequence_length": None,
                "model_config": {"operation": "dense_gemm", "formula": "C[M,N] = A[M,K] @ B[K,N]"},
                "throughput_unit": "rows_per_second (M=batch; see matrices_per_second and gflops/tflops)",
                "flop_formula": "2 * M * N * K",
            }
        if self.kind == "transformer":
            return {
                "kind": "transformer",
                "model_id": self.model_id,
                "dtype": self.dtype,
                "computation_precision": self.matmul_precision,
                "seed": self.seed,
                "dimensions": {
                    "batch": self.batch,
                    "sequence_length": self.seq_len,
                    "d_model": self.width,
                    "ffn_dim": self.ffn_dim,
                },
                "sequence_length": self.seq_len,
                "model_config": {
                    "layers": 1,
                    "attention_heads": self.nhead,
                    "head_dim": self.width // self.nhead,
                    "ffn_activation": "gelu_exact",
                    "residual_connections": True,
                },
                "throughput_unit": "sequences_per_second (batch; see tokens_per_second = samples_per_second * seq_len)",
                "flop_formula": "16 * batch * seq_len * width^2 + 4 * batch * seq_len^2 * width (GEMM 2*M*N*K)",
            }
        raise ValueError(f"unsupported workload kind: {self.kind}")

    @property
    def flops_per_iteration(self) -> float:
        b = float(self.batch)
        w = float(self.width)
        if self.kind == "mlp":
            # Two Linear(w, w) GEMMs: 2 * (2 * B * W * W) = 4 * B * W^2
            return 4.0 * b * w * w
        if self.kind == "matmul":
            # C[M, N] = A[M, K] @ B[K, N] where M=B, K=W, N=W: 2 * M * N * K
            return 2.0 * b * w * w
        if self.kind == "transformer":
            # Q/K/V/O projections (8*B*S*W^2) + QK^T & Attn*V (4*B*S^2*W) + FFN 2x (8*B*S*W^2)
            s = float(self.seq_len)
            return 16.0 * b * s * w * w + 4.0 * b * s * s * w
        raise ValueError(f"unsupported workload kind: {self.kind}")


def torch_dtype_from_name(torch_mod: Any, name: str) -> Any:
    mapping = {
        "fp32": torch_mod.float32,
        "fp16": torch_mod.float16,
        "bf16": torch_mod.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"unsupported dtype: {name}")
    return mapping[name]


def build_deterministic_parameters_torch(torch_mod: Any, spec: WorkloadSpec) -> dict[str, Any]:
    """Generate deterministic FP32 reference tensors on CPU so all backends receive identical data."""
    gen = torch_mod.Generator(device="cpu")
    gen.manual_seed(spec.seed)

    if spec.kind == "mlp":
        scale = 1.0 / math.sqrt(spec.width)
        w1 = (torch_mod.rand((spec.width, spec.width), generator=gen, dtype=torch_mod.float32) * 2.0 - 1.0) * scale
        b1 = (torch_mod.rand((spec.width,), generator=gen, dtype=torch_mod.float32) * 2.0 - 1.0) * scale
        w2 = (torch_mod.rand((spec.width, spec.width), generator=gen, dtype=torch_mod.float32) * 2.0 - 1.0) * scale
        b2 = (torch_mod.rand((spec.width,), generator=gen, dtype=torch_mod.float32) * 2.0 - 1.0) * scale
        x = torch_mod.randn((spec.batch, spec.width), generator=gen, dtype=torch_mod.float32)
        return {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "x": x}

    if spec.kind == "matmul":
        scale = 1.0 / math.sqrt(spec.width)
        a = torch_mod.randn((spec.batch, spec.width), generator=gen, dtype=torch_mod.float32) * scale
        b = torch_mod.randn((spec.width, spec.width), generator=gen, dtype=torch_mod.float32) * scale
        return {"a": a, "b": b}

    if spec.kind == "transformer":
        scale = 1.0 / math.sqrt(spec.width)
        ffn_dim = spec.ffn_dim
        return {
            "x": torch_mod.randn((spec.batch, spec.seq_len, spec.width), generator=gen, dtype=torch_mod.float32),
            "wq": torch_mod.randn((spec.width, spec.width), generator=gen, dtype=torch_mod.float32) * scale,
            "wk": torch_mod.randn((spec.width, spec.width), generator=gen, dtype=torch_mod.float32) * scale,
            "wv": torch_mod.randn((spec.width, spec.width), generator=gen, dtype=torch_mod.float32) * scale,
            "wo": torch_mod.randn((spec.width, spec.width), generator=gen, dtype=torch_mod.float32) * scale,
            "w_ff1": torch_mod.randn((spec.width, ffn_dim), generator=gen, dtype=torch_mod.float32) * scale,
            "b_ff1": torch_mod.zeros((ffn_dim,), dtype=torch_mod.float32),
            "w_ff2": torch_mod.randn((ffn_dim, spec.width), generator=gen, dtype=torch_mod.float32) * (1.0 / math.sqrt(ffn_dim)),
            "b_ff2": torch_mod.zeros((spec.width,), dtype=torch_mod.float32),
        }

    raise ValueError(f"unsupported workload kind: {spec.kind}")


def build_deterministic_parameters_numpy(spec: WorkloadSpec) -> dict[str, np.ndarray]:
    """Generate identical deterministic FP32 arrays via PyTorch if available, else NumPy."""
    try:
        import torch

        tensors = build_deterministic_parameters_torch(torch, spec)
        return {k: v.detach().cpu().numpy().astype(np.float32, copy=False) for k, v in tensors.items()}
    except ImportError:
        rng = np.random.default_rng(spec.seed)
        if spec.kind == "mlp":
            scale = 1.0 / math.sqrt(spec.width)
            return {
                "w1": rng.uniform(-scale, scale, size=(spec.width, spec.width)).astype(np.float32),
                "b1": rng.uniform(-scale, scale, size=(spec.width,)).astype(np.float32),
                "w2": rng.uniform(-scale, scale, size=(spec.width, spec.width)).astype(np.float32),
                "b2": rng.uniform(-scale, scale, size=(spec.width,)).astype(np.float32),
                "x": rng.standard_normal((spec.batch, spec.width)).astype(np.float32),
            }
        if spec.kind == "matmul":
            scale = 1.0 / math.sqrt(spec.width)
            return {
                "a": (rng.standard_normal((spec.batch, spec.width)) * scale).astype(np.float32),
                "b": (rng.standard_normal((spec.width, spec.width)) * scale).astype(np.float32),
            }
        if spec.kind == "transformer":
            scale = 1.0 / math.sqrt(spec.width)
            ffn_dim = spec.ffn_dim
            return {
                "x": rng.standard_normal((spec.batch, spec.seq_len, spec.width)).astype(np.float32),
                "wq": (rng.standard_normal((spec.width, spec.width)) * scale).astype(np.float32),
                "wk": (rng.standard_normal((spec.width, spec.width)) * scale).astype(np.float32),
                "wv": (rng.standard_normal((spec.width, spec.width)) * scale).astype(np.float32),
                "wo": (rng.standard_normal((spec.width, spec.width)) * scale).astype(np.float32),
                "w_ff1": (rng.standard_normal((spec.width, ffn_dim)) * scale).astype(np.float32),
                "b_ff1": np.zeros((ffn_dim,), dtype=np.float32),
                "w_ff2": (rng.standard_normal((ffn_dim, spec.width)) * (1.0 / math.sqrt(ffn_dim))).astype(np.float32),
                "b_ff2": np.zeros((spec.width,), dtype=np.float32),
            }
        raise ValueError(f"unsupported workload kind: {spec.kind}")


def run_torch_workload_once(torch_mod: Any, spec: WorkloadSpec, params: dict[str, Any]) -> Any:
    """Execute one forward pass of the workload in PyTorch on whatever device params live on."""
    if spec.kind == "mlp":
        h = torch_mod.nn.functional.linear(params["x"], params["w1"], params["b1"])
        h = torch_mod.relu(h)
        return torch_mod.nn.functional.linear(h, params["w2"], params["b2"])

    if spec.kind == "matmul":
        return torch_mod.matmul(params["a"], params["b"])

    if spec.kind == "transformer":
        x = params["x"]
        bsz, seq_len, width = x.shape
        nhead = spec.nhead
        head_dim = width // nhead
        q = torch_mod.matmul(x, params["wq"]).view(bsz, seq_len, nhead, head_dim).transpose(1, 2)
        k = torch_mod.matmul(x, params["wk"]).view(bsz, seq_len, nhead, head_dim).transpose(1, 2)
        v = torch_mod.matmul(x, params["wv"]).view(bsz, seq_len, nhead, head_dim).transpose(1, 2)
        scores = torch_mod.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(head_dim))
        attn = torch_mod.softmax(scores, dim=-1)
        ctx = torch_mod.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, width)
        h = x + torch_mod.matmul(ctx, params["wo"])
        ff = torch_mod.nn.functional.gelu(torch_mod.matmul(h, params["w_ff1"]) + params["b_ff1"])
        return h + torch_mod.matmul(ff, params["w_ff2"]) + params["b_ff2"]

    raise ValueError(f"unsupported workload kind: {spec.kind}")


def compute_cpu_reference_numpy(spec: WorkloadSpec, params_np: dict[str, np.ndarray]) -> np.ndarray:
    """Compute FP32 CPU reference output using PyTorch CPU if available, else NumPy."""
    try:
        import torch

        with torch.inference_mode():
            t_params = {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in params_np.items()}
            ref = run_torch_workload_once(torch, spec, t_params)
            return ref.detach().cpu().numpy().astype(np.float32, copy=False)
    except ImportError:
        if spec.kind == "mlp":
            h = np.maximum(params_np["x"] @ params_np["w1"].T + params_np["b1"], 0.0)
            return (h @ params_np["w2"].T + params_np["b2"]).astype(np.float32)
        if spec.kind == "matmul":
            return (params_np["a"] @ params_np["b"]).astype(np.float32)
        if spec.kind == "transformer":
            x = params_np["x"]
            bsz, seq_len, width = x.shape
            nhead = spec.nhead
            head_dim = width // nhead
            q = (x @ params_np["wq"]).reshape(bsz, seq_len, nhead, head_dim).transpose(0, 2, 1, 3)
            k = (x @ params_np["wk"]).reshape(bsz, seq_len, nhead, head_dim).transpose(0, 2, 1, 3)
            v = (x @ params_np["wv"]).reshape(bsz, seq_len, nhead, head_dim).transpose(0, 2, 1, 3)
            scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(float(head_dim))
            scores_shift = scores - np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores_shift)
            attn = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
            ctx = (attn @ v).transpose(0, 2, 1, 3).reshape(bsz, seq_len, width)
            h = x + ctx @ params_np["wo"]
            z = h @ params_np["w_ff1"] + params_np["b_ff1"]
            gelu = 0.5 * z * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
            return (h + gelu @ params_np["w_ff2"] + params_np["b_ff2"]).astype(np.float32)
        raise ValueError(f"unsupported workload kind: {spec.kind}")


def _array_digest(arr: np.ndarray) -> str:
    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    return hashlib.sha256(arr_f32.tobytes()).hexdigest()[:16]


def verify_numerical_correctness(
    candidate_output: np.ndarray,
    reference_output: np.ndarray,
    dtype: str = "fp32",
    atol: float | None = None,
    rtol: float | None = None,
) -> dict[str, Any]:
    """Compare candidate output against CPU FP32 reference; align keys with internal/gate Correctness."""
    tols = DTYPE_TOLERANCES.get(dtype, DTYPE_TOLERANCES["fp32"])
    eff_atol = float(tols["atol"] if atol is None else atol)
    eff_rtol = float(tols["rtol"] if rtol is None else rtol)

    cand = np.asarray(candidate_output, dtype=np.float32)
    ref = np.asarray(reference_output, dtype=np.float32)

    if cand.shape != ref.shape:
        reason = f"output shape mismatch: candidate {list(cand.shape)} != reference {list(ref.shape)}"
        return {
            "checked": True,
            "passed": False,
            "finite_outputs": bool(np.isfinite(cand).all()),
            "reason": reason,
            "shape_match": False,
            "candidate_shape": list(cand.shape),
            "reference_shape": list(ref.shape),
            "atol": eff_atol,
            "rtol": eff_rtol,
        }

    all_finite = bool(np.isfinite(cand).all())
    ref_finite = bool(np.isfinite(ref).all())
    if not all_finite or not ref_finite:
        return {
            "checked": True,
            "passed": False,
            "finite_outputs": all_finite,
            "reference_finite": ref_finite,
            "reason": "non-finite output detected (NaN or Inf)",
            "shape_match": True,
            "output_shape": list(cand.shape),
            "atol": eff_atol,
            "rtol": eff_rtol,
            "max_abs_error": None,
            "mean_abs_error": None,
            "max_rel_error": None,
            "rmse": None,
        }

    abs_diff = np.abs(cand - ref)
    max_abs = float(np.max(abs_diff))
    mean_abs = float(np.mean(abs_diff))
    rmse = float(np.sqrt(np.mean(abs_diff * abs_diff)))
    denom = np.maximum(np.abs(ref), 1e-8)
    max_rel = float(np.max(abs_diff / denom))
    allclose = bool(np.allclose(cand, ref, rtol=eff_rtol, atol=eff_atol))
    reason = (
        ""
        if allclose
        else f"numerical mismatch exceeds tolerance (max_abs={max_abs:.6g}, atol={eff_atol}, rtol={eff_rtol})"
    )

    return {
        "checked": True,
        "passed": allclose,
        "finite_outputs": True,
        "reason": reason,
        "shape_match": True,
        "output_shape": list(cand.shape),
        "reference_device": "cpu-fp32",
        "dtype": dtype,
        "atol": eff_atol,
        "rtol": eff_rtol,
        "max_abs_error": max_abs,
        "mean_abs_error": mean_abs,
        "max_rel_error": max_rel,
        "rmse": rmse,
        "reference_sha256_prefix": _array_digest(ref),
        "candidate_sha256_prefix": _array_digest(cand),
    }
