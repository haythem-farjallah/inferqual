"""Shared report schema (strict v1-compatible with internal/gate) and provenance helpers."""

from __future__ import annotations

import datetime as _dt
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_NOT_RUN = "NOT_RUN"
VALID_STATUSES = {STATUS_PASS, STATUS_FAIL, STATUS_NOT_RUN}

# Exact top-level fields accepted by internal/gate/gate.go Parse().
ALLOWED_TOP_LEVEL_FIELDS = {
    "schema_version",
    "status",
    "status_reason",
    "workload",
    "metrics",
    "environment",
    "provenance",
    "experiment",
    "correctness",
}

ALLOWED_WORKLOAD_FIELDS = {
    "model",
    "batch",
    "width",
    "threads",
    "device",
    "runtime",
    "hardware",
    "iterations",
    "warmup",
}

ALLOWED_METRICS_FIELDS = {
    "p50_ms",
    "p95_ms",
    "samples_per_second",
}


def unsupported_telemetry(reason: str) -> dict[str, Any]:
    """Represent unsupported telemetry explicitly as null with a reason, never zero."""
    return {
        "supported": False,
        "value": None,
        "reason": reason,
    }


def sanitize_path_token(token: str, repo_dir: Path | None = None) -> str:
    """Redact personal home directories and convert repo-local paths to repo-relative form."""
    if not token:
        return token
    repo = (repo_dir or Path(__file__).resolve().parent.parent).resolve()
    repo_prefix = str(repo) + os.sep
    if token == str(repo):
        return "."
    if token.startswith(repo_prefix):
        return token[len(repo_prefix) :]

    home = str(Path.home().resolve())
    home_prefix = home + os.sep
    if token.startswith(home_prefix):
        rel = token[len(home_prefix) :]
        base = Path(token).name
        # Keep standard executable basenames like python3 readable without exposing user home.
        if base.startswith("python"):
            return base
        return f"<redacted-home>/{rel.split(os.sep)[-1]}"
    if token == home:
        return "<redacted-home>"
    return token


def sanitize_command(command: list[str], repo_dir: Path | None = None) -> list[str]:
    """Return a reproducible, privacy-safe command list without personal paths."""
    return [sanitize_path_token(str(tok), repo_dir=repo_dir) for tok in command]


def git_revision(repo_dir: Path | None = None) -> dict[str, Any]:
    """Capture source revision and dirty state without failing outside a git checkout."""
    cwd = str(repo_dir or Path(__file__).resolve().parent.parent)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return {
            "commit": commit,
            "branch": branch,
            "dirty": bool(status.strip()),
        }
    except (OSError, subprocess.SubprocessError):
        return {
            "commit": None,
            "branch": None,
            "dirty": None,
        }


def build_provenance(
    command: list[str] | None = None,
    repo_dir: Path | None = None,
    execution_context: str = "local",
) -> dict[str, Any]:
    """Build reproducible, sanitized run provenance metadata."""
    rev = git_revision(repo_dir)
    raw_cmd = list(command) if command is not None else list(sys.argv)
    return {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        "command": sanitize_command(raw_cmd, repo_dir=repo_dir),
        "git_commit": rev["commit"],
        "git_branch": rev["branch"],
        "git_dirty": rev["dirty"],
        "execution_context": execution_context,
    }


def _is_valid_positive_float(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def strict_v1_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Extract strictly the three v1 metrics keys accepted by internal/gate."""
    return {
        "p50_ms": float(metrics["p50_ms"]),
        "p95_ms": float(metrics["p95_ms"]),
        "samples_per_second": float(metrics["samples_per_second"]),
    }


def validate_v1_report(report: dict[str, Any]) -> list[str]:
    """Validate a report strictly against InferQual v1 gate compatibility (feat/core + main).

    Enforces:
    - Only allowed top-level keys (no unknown top-level fields).
    - Strict workload and metrics field sets.
    - Correctness invariants (`checked=false` cannot have `passed=true`; `finite_outputs`).
    - Non-PASS reports require `status_reason` and must not emit passing metrics.
    """
    errors: list[str] = []
    if not isinstance(report, dict):
        return ["report must be a JSON object"]

    unknown_top = sorted(set(report.keys()) - ALLOWED_TOP_LEVEL_FIELDS)
    if unknown_top:
        errors.append(f"unknown top-level field(s): {', '.join(unknown_top)}")

    if report.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION}")

    status = report.get("status", STATUS_PASS)
    if status not in VALID_STATUSES:
        errors.append(f"invalid status: {status!r}")

    workload = report.get("workload")
    if not isinstance(workload, dict):
        errors.append("workload must be an object")
    else:
        unknown_w = sorted(set(workload.keys()) - ALLOWED_WORKLOAD_FIELDS)
        if unknown_w:
            errors.append(f"unknown workload field(s): {', '.join(unknown_w)}")
        for str_key in ("model", "device", "runtime", "hardware"):
            val = workload.get(str_key)
            if not isinstance(val, str) or not val.strip():
                if status == STATUS_PASS:
                    errors.append(f"workload.{str_key} must be a non-empty string")
        for int_key, min_val in (
            ("batch", 1),
            ("width", 1),
            ("threads", 1),
            ("iterations", 2),
            ("warmup", 1),
        ):
            val = workload.get(int_key)
            if not isinstance(val, int) or isinstance(val, bool) or val < min_val:
                if status == STATUS_PASS:
                    errors.append(f"workload.{int_key} must be an integer >= {min_val}")

    metrics = report.get("metrics")
    if status == STATUS_PASS:
        if not isinstance(metrics, dict):
            errors.append("metrics must be an object when status is PASS")
        else:
            unknown_m = sorted(set(metrics.keys()) - ALLOWED_METRICS_FIELDS)
            if unknown_m:
                errors.append(f"unknown metrics field(s): {', '.join(unknown_m)}")
            for m_key in ("p50_ms", "p95_ms", "samples_per_second"):
                if not _is_valid_positive_float(metrics.get(m_key)):
                    errors.append(f"metrics.{m_key} must be a finite number > 0")
            if (
                _is_valid_positive_float(metrics.get("p50_ms"))
                and _is_valid_positive_float(metrics.get("p95_ms"))
                and metrics["p95_ms"] < metrics["p50_ms"]
            ):
                errors.append("metrics.p95_ms must be >= metrics.p50_ms")

        correctness = report.get("correctness")
        if isinstance(correctness, dict):
            checked = correctness.get("checked")
            passed = correctness.get("passed")
            finite = correctness.get("finite_outputs")
            if checked is False and passed is True:
                errors.append("correctness.passed is true but correctness.checked is false")
            if checked is not False and passed is not True:
                errors.append("PASS report cannot have failing or missing correctness.passed")
            if finite is False:
                errors.append("PASS report cannot have correctness.finite_outputs == false")
    else:
        if metrics is not None:
            errors.append(f"{status} report must have metrics=null")
        reason = report.get("status_reason")
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"{status} report must include a non-empty status_reason")

    for obj_key in ("environment", "provenance", "experiment"):
        val = report.get(obj_key)
        if val is not None and not isinstance(val, dict):
            errors.append(f"{obj_key} must be an object when present")

    return errors


def build_not_run_report(
    *,
    workload: dict[str, Any],
    environment: dict[str, Any],
    reason: str,
    provenance: dict[str, Any] | None = None,
    experiment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a strict v1-compatible NOT_RUN report that Go gate safely rejects."""
    return {
        "schema_version": SCHEMA_VERSION,
        "status": STATUS_NOT_RUN,
        "status_reason": reason,
        "workload": workload,
        "environment": environment,
        "provenance": provenance or build_provenance(),
        "experiment": experiment or {},
        "correctness": {
            "checked": False,
            "passed": None,
            "finite_outputs": None,
            "reason": reason,
        },
        "metrics": None,
    }
