"""Linux hardware, topology, NUMA, and AI accelerator/runtime discovery."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from benchmarks.schema import build_provenance, unsupported_telemetry


def parse_linux_id_list(spec: str | None) -> list[int]:
    """Parse a Linux kernel cpulist/nodelist string such as '0-3,6,8-9'."""
    if not spec:
        return []
    result: set[int] = set()
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                lo, hi = hi, lo
            result.update(range(lo, hi + 1))
        else:
            result.add(int(part))
    return sorted(result)


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def parse_proc_status_lists(status_text: str) -> dict[str, list[int]]:
    """Extract Cpus_allowed_list and Mems_allowed_list from /proc/<pid>/status text."""
    out: dict[str, list[int]] = {}
    for line in status_text.splitlines():
        if line.startswith("Cpus_allowed_list:"):
            out["cpus_allowed"] = parse_linux_id_list(line.split(":", 1)[1])
        elif line.startswith("Mems_allowed_list:"):
            out["mems_allowed"] = parse_linux_id_list(line.split(":", 1)[1])
    return out


def parse_meminfo(meminfo_text: str) -> dict[str, float | None]:
    """Parse /proc/meminfo into MiB values."""
    values_kb: dict[str, int] = {}
    for line in meminfo_text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        tokens = rest.strip().split()
        if tokens and tokens[0].isdigit():
            values_kb[key.strip()] = int(tokens[0])

    def to_mib(key: str) -> float | None:
        if key not in values_kb:
            return None
        return round(values_kb[key] / 1024.0, 2)

    return {
        "total_mib": to_mib("MemTotal"),
        "available_mib": to_mib("MemAvailable"),
        "free_mib": to_mib("MemFree"),
    }


def parse_node_meminfo(meminfo_text: str) -> dict[str, float | None]:
    """Parse /sys/devices/system/node/nodeX/meminfo into MiB values."""
    values_kb: dict[str, int] = {}
    for line in meminfo_text.splitlines():
        if ":" not in line:
            continue
        left, rest = line.split(":", 1)
        parts = left.strip().split()
        key = parts[-1] if parts else left.strip()
        tokens = rest.strip().split()
        if tokens and tokens[0].isdigit():
            values_kb[key] = int(tokens[0])

    def to_mib(key: str) -> float | None:
        if key not in values_kb:
            return None
        return round(values_kb[key] / 1024.0, 2)

    return {
        "total_mib": to_mib("MemTotal"),
        "free_mib": to_mib("MemFree"),
        "used_mib": to_mib("MemUsed"),
    }


def parse_node_vmstat_numa(vmstat_text: str) -> dict[str, int]:
    """Extract NUMA allocation counters from /sys/devices/system/node/nodeX/vmstat."""
    keys = {
        "numa_hit",
        "numa_miss",
        "numa_foreign",
        "numa_interleave",
        "numa_local",
        "numa_other",
    }
    counters: dict[str, int] = {}
    for line in vmstat_text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in keys:
            try:
                counters[parts[0]] = int(parts[1])
            except ValueError:
                continue
    return counters


def detect_virtualization(root: Path = Path("/")) -> dict[str, Any]:
    """Detect whether the host is physical or virtualized (e.g., QEMU/KVM)."""
    virt_tool = shutil.which("systemd-detect-virt")
    detected_virt: str | None = None
    method: str | None = None

    if virt_tool and root == Path("/"):
        try:
            proc = subprocess.run(
                [virt_tool],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            out = proc.stdout.strip()
            if out:
                detected_virt = out
                method = "systemd-detect-virt"
        except (OSError, subprocess.SubprocessError):
            pass

    dmi_vendor = _read_text(root / "sys/class/dmi/id/sys_vendor")
    dmi_product = _read_text(root / "sys/class/dmi/id/product_name")
    cpuinfo = _read_text(root / "proc/cpuinfo") or ""
    has_hypervisor_flag = any(
        line.startswith("flags") and " hypervisor" in f" {line.split(':', 1)[1]} "
        for line in cpuinfo.splitlines()
        if ":" in line
    )

    if detected_virt is None:
        combined_dmi = f"{dmi_vendor or ''} {dmi_product or ''}".lower()
        for marker, label in (
            ("qemu", "qemu"),
            ("kvm", "kvm"),
            ("vmware", "vmware"),
            ("virtualbox", "oracle"),
            ("xen", "xen"),
            ("google compute engine", "kvm"),
            ("amazon ec2", "kvm"),
            ("microsoft corporation", "microsoft"),
        ):
            if marker in combined_dmi:
                detected_virt = label
                method = "dmi"
                break
        if detected_virt is None and has_hypervisor_flag:
            detected_virt = "hypervisor"
            method = "cpuinfo_flag"
        elif detected_virt is None and (dmi_vendor or dmi_product):
            detected_virt = "none"
            method = "dmi"

    if detected_virt == "none":
        is_virtualized: bool | None = False
        host_type = "physical"
    elif detected_virt:
        is_virtualized = True
        host_type = "virtual"
    else:
        is_virtualized = None
        host_type = "unknown"

    return {
        "host_type": host_type,
        "is_virtualized": is_virtualized,
        "hypervisor": None if detected_virt in (None, "none") else detected_virt,
        "detection_method": method,
        "hypervisor_cpu_flag": has_hypervisor_flag,
    }


def discover_cpu_topology(root: Path = Path("/")) -> dict[str, Any]:
    """Discover CPU model, socket/core/thread topology, caches, and process affinity."""
    cpuinfo = _read_text(root / "proc/cpuinfo") or ""
    model_name: str | None = None
    vendor_id: str | None = None
    logical_from_cpuinfo = 0

    for line in cpuinfo.splitlines():
        if line.startswith("processor"):
            logical_from_cpuinfo += 1
        elif model_name is None and line.startswith("model name"):
            model_name = line.split(":", 1)[1].strip()
        elif vendor_id is None and line.startswith("vendor_id"):
            vendor_id = line.split(":", 1)[1].strip()

    cpu_dir = root / "sys/devices/system/cpu"
    online_cpus = parse_linux_id_list(_read_text(cpu_dir / "online"))
    sockets: set[int] = set()
    physical_cores: set[tuple[int, int]] = set()
    if cpu_dir.is_dir():
        for entry in sorted(cpu_dir.iterdir()):
            if not entry.name.startswith("cpu") or not entry.name[3:].isdigit():
                continue
            topo = entry / "topology"
            pkg = _read_text(topo / "physical_package_id")
            core = _read_text(topo / "core_id")
            if pkg is not None and pkg.lstrip("-").isdigit():
                pkg_id = int(pkg)
                sockets.add(pkg_id)
                if core is not None and core.lstrip("-").isdigit():
                    physical_cores.add((pkg_id, int(core)))

    logical_cpus = len(online_cpus) or logical_from_cpuinfo or (os.cpu_count() or 0)
    physical_core_count = len(physical_cores) if physical_cores else None
    socket_count = len(sockets) if sockets else None
    threads_per_core = (
        round(logical_cpus / physical_core_count, 2)
        if physical_core_count and logical_cpus
        else None
    )

    caches: list[dict[str, Any]] = []
    cache_dir = cpu_dir / "cpu0/cache"
    if cache_dir.is_dir():
        for idx_dir in sorted(cache_dir.glob("index*")):
            level = _read_text(idx_dir / "level")
            ctype = _read_text(idx_dir / "type")
            size = _read_text(idx_dir / "size")
            if level and ctype and size:
                caches.append({"level": int(level), "type": ctype, "size": size})

    status_text = _read_text(root / "proc/self/status") or ""
    status_lists = parse_proc_status_lists(status_text)
    allowed_cpus = status_lists.get("cpus_allowed")
    if not allowed_cpus and root == Path("/") and hasattr(os, "sched_getaffinity"):
        try:
            allowed_cpus = sorted(os.sched_getaffinity(0))
        except OSError:
            allowed_cpus = []

    return {
        "model_name": model_name or platform.processor() or platform.machine(),
        "vendor_id": vendor_id,
        "logical_cpus": logical_cpus,
        "physical_cores": physical_core_count,
        "sockets": socket_count,
        "threads_per_core": threads_per_core,
        "online_cpus": online_cpus,
        "allowed_cpus": allowed_cpus or [],
        "allowed_cpu_count": len(allowed_cpus) if allowed_cpus else None,
        "caches_cpu0": caches,
    }


def discover_numa_topology(
    root: Path = Path("/"),
    virtualization: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Discover Linux NUMA nodes, distances, memory, allowed nodes, and physical/virtual type."""
    virt = virtualization if virtualization is not None else detect_virtualization(root)
    node_root = root / "sys/devices/system/node"
    online_nodes = parse_linux_id_list(_read_text(node_root / "online"))
    has_memory_nodes = parse_linux_id_list(_read_text(node_root / "has_memory"))

    status_text = _read_text(root / "proc/self/status") or ""
    status_lists = parse_proc_status_lists(status_text)
    mems_allowed = status_lists.get("mems_allowed", [])

    nodes: list[dict[str, Any]] = []
    if node_root.is_dir():
        for nid in online_nodes:
            ndir = node_root / f"node{nid}"
            if not ndir.is_dir():
                continue
            cpulist = parse_linux_id_list(_read_text(ndir / "cpulist"))
            dist_raw = _read_text(ndir / "distance")
            distances = [int(x) for x in dist_raw.split()] if dist_raw else []
            meminfo_raw = _read_text(ndir / "meminfo") or ""
            vmstat_raw = _read_text(ndir / "vmstat") or ""
            nodes.append(
                {
                    "node_id": nid,
                    "cpus": cpulist,
                    "cpu_count": len(cpulist),
                    "memory_mib": parse_node_meminfo(meminfo_raw),
                    "distances": distances,
                    "vmstat_numa": parse_node_vmstat_numa(vmstat_raw),
                }
            )

    memory_node_set = set(has_memory_nodes) if has_memory_nodes else {n["node_id"] for n in nodes}
    if mems_allowed:
        accessible_nodes = sorted(memory_node_set.intersection(mems_allowed))
    else:
        accessible_nodes = sorted(memory_node_set)

    multi_node_accessible = len(accessible_nodes) >= 2
    if len(nodes) < 2:
        classification = "single_node"
    elif virt.get("host_type") == "physical":
        classification = "physical_numa"
    elif virt.get("host_type") == "virtual":
        classification = "virtual_numa"
    else:
        classification = "unknown_multi_node"

    return {
        "node_count": len(nodes),
        "online_nodes": online_nodes,
        "memory_nodes": sorted(memory_node_set),
        "mems_allowed": mems_allowed,
        "accessible_nodes": accessible_nodes,
        "multi_node_accessible": multi_node_accessible,
        "classification": classification,
        "host_type": virt.get("host_type"),
        "hypervisor": virt.get("hypervisor"),
        "tools": {
            "numactl": shutil.which("numactl"),
            "numastat": shutil.which("numastat"),
            "taskset": shutil.which("taskset"),
        },
        "nodes": nodes,
    }


def _query_nvidia_smi() -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {
            "available": False,
            "driver_version": None,
            "gpus": [],
            "reason": "nvidia-smi binary not found in PATH",
        }
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=index,name,driver_version,pci.bus_id,memory.total,memory.free,temperature.gpu,power.limit",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return {
                "available": False,
                "driver_version": None,
                "gpus": [],
                "reason": (proc.stderr or proc.stdout).strip() or f"nvidia-smi exited with {proc.returncode}",
            }
        gpus = []
        driver_version = None
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            driver_version = driver_version or parts[2]
            gpus.append(
                {
                    "index": int(parts[0]) if parts[0].isdigit() else parts[0],
                    "name": parts[1],
                    "driver_version": parts[2],
                    "memory_total_mib": float(parts[4]) if _is_number(parts[4]) else None,
                    "memory_free_mib": float(parts[5]) if _is_number(parts[5]) else None,
                    "temperature_c": float(parts[6]) if len(parts) > 6 and _is_number(parts[6]) else None,
                    "power_limit_w": float(parts[7]) if len(parts) > 7 and _is_number(parts[7]) else None,
                }
            )
        return {
            "available": bool(gpus),
            "driver_version": driver_version,
            "gpus": gpus,
            "reason": None if gpus else "nvidia-smi reported no GPUs",
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "available": False,
            "driver_version": None,
            "gpus": [],
            "reason": f"nvidia-smi execution failed: {exc}",
        }


def _is_number(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def discover_cuda() -> dict[str, Any]:
    """Discover CUDA GPU availability, device identity, and runtime versions."""
    smi_info = _query_nvidia_smi()
    try:
        torch = importlib.import_module("torch")
    except Exception as exc:
        return {
            "available": False,
            "device_count": 0,
            "devices": [],
            "cuda_runtime_version": None,
            "cudnn_version": None,
            "driver_version": smi_info.get("driver_version"),
            "nvidia_smi": smi_info,
            "reason": f"PyTorch import failed: {exc}",
        }

    cuda_available = bool(torch.cuda.is_available())
    cuda_version = getattr(torch.version, "cuda", None)
    cudnn_version = None
    if hasattr(torch.backends, "cudnn") and torch.backends.cudnn.is_available():
        cudnn_version = torch.backends.cudnn.version()

    if not cuda_available:
        reason = (
            "PyTorch built without CUDA support"
            if cuda_version is None
            else "torch.cuda.is_available() returned False (no accessible CUDA GPU or driver mismatch)"
        )
        return {
            "available": False,
            "device_count": 0,
            "devices": [],
            "cuda_runtime_version": cuda_version,
            "cudnn_version": cudnn_version,
            "driver_version": smi_info.get("driver_version"),
            "nvidia_smi": smi_info,
            "reason": reason,
        }

    devices: list[dict[str, Any]] = []
    smi_by_idx = {g["index"]: g for g in smi_info.get("gpus", []) if isinstance(g.get("index"), int)}
    count = int(torch.cuda.device_count())
    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        smi_dev = smi_by_idx.get(idx, {})
        devices.append(
            {
                "index": idx,
                "name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "total_memory_bytes": int(props.total_memory),
                "total_memory_mib": round(props.total_memory / (1024.0 * 1024.0), 2),
                "multi_processor_count": int(props.multi_processor_count),
                "driver_version": smi_dev.get("driver_version") or smi_info.get("driver_version"),
            }
        )

    return {
        "available": True,
        "device_count": count,
        "devices": devices,
        "cuda_runtime_version": cuda_version,
        "cudnn_version": cudnn_version,
        "driver_version": smi_info.get("driver_version"),
        "nvidia_smi": smi_info,
        "reason": None,
    }


def _probe_jax_tpu() -> dict[str, Any]:
    """Explicitly probe JAX for real TPU devices; reject CPU/GPU JAX backends."""
    try:
        jax = importlib.import_module("jax")
    except Exception as exc:
        return {
            "installed": False,
            "version": None,
            "jaxlib_version": None,
            "tpu_available": False,
            "devices": [],
            "reason": f"jax not installed: {exc}",
        }

    jax_ver = getattr(jax, "__version__", None)
    jaxlib_ver = None
    try:
        jaxlib = importlib.import_module("jaxlib")
        jaxlib_ver = getattr(jaxlib, "__version__", None)
    except Exception:
        pass

    try:
        tpu_devices = list(jax.devices("tpu"))
    except Exception as exc:
        return {
            "installed": True,
            "version": jax_ver,
            "jaxlib_version": jaxlib_ver,
            "tpu_available": False,
            "devices": [],
            "reason": f"No real JAX TPU backend detected ({exc})",
        }

    real_tpus = [d for d in tpu_devices if str(getattr(d, "platform", "")).lower() == "tpu"]
    if not real_tpus:
        return {
            "installed": True,
            "version": jax_ver,
            "jaxlib_version": jaxlib_ver,
            "tpu_available": False,
            "devices": [],
            "reason": "jax.devices('tpu') returned no devices with platform == 'tpu'",
        }

    dev_records = []
    for d in real_tpus:
        dev_records.append(
            {
                "id": getattr(d, "id", None),
                "platform": getattr(d, "platform", None),
                "device_kind": getattr(d, "device_kind", None),
                "process_index": getattr(d, "process_index", None),
                "coords": list(getattr(d, "coords", ())) if hasattr(d, "coords") else None,
                "core_on_chip": getattr(d, "core_on_chip", None),
            }
        )

    return {
        "installed": True,
        "version": jax_ver,
        "jaxlib_version": jaxlib_ver,
        "tpu_available": True,
        "device_count": len(real_tpus),
        "process_count": int(jax.process_count()) if hasattr(jax, "process_count") else 1,
        "device_kind": dev_records[0].get("device_kind"),
        "devices": dev_records,
        "reason": None,
    }


def _probe_torch_xla_tpu() -> dict[str, Any]:
    """Explicitly probe PyTorch/XLA (TorchTPU) for real TPU hardware; reject CPU/GPU XLA."""
    try:
        torch_xla = importlib.import_module("torch_xla")
    except Exception as exc:
        return {
            "installed": False,
            "version": None,
            "tpu_available": False,
            "devices": [],
            "reason": f"torch_xla not installed: {exc}",
        }

    version = getattr(torch_xla, "__version__", None)
    try:
        runtime = importlib.import_module("torch_xla.runtime")
        device_type = str(runtime.device_type()).upper() if hasattr(runtime, "device_type") else ""
    except Exception:
        device_type = ""

    if not device_type:
        try:
            xm = importlib.import_module("torch_xla.core.xla_model")
            dev = xm.xla_device()
            device_type = str(xm.xla_device_hw(dev)).upper()
        except Exception as exc:
            return {
                "installed": True,
                "version": version,
                "tpu_available": False,
                "devices": [],
                "reason": f"torch_xla failed to query XLA device hardware: {exc}",
            }

    if device_type != "TPU":
        return {
            "installed": True,
            "version": version,
            "tpu_available": False,
            "detected_xla_device_type": device_type or "UNKNOWN",
            "devices": [],
            "reason": f"torch_xla resolved device type {device_type!r}, not 'TPU' (refusing CPU/GPU XLA fallback)",
        }

    world_size = 1
    try:
        runtime = importlib.import_module("torch_xla.runtime")
        if hasattr(runtime, "world_size"):
            world_size = int(runtime.world_size())
    except Exception:
        pass

    return {
        "installed": True,
        "version": version,
        "tpu_available": True,
        "device_count": world_size,
        "device_kind": os.environ.get("TPU_ACCELERATOR_TYPE") or "Cloud TPU (torch_xla)",
        "pjrt_device": os.environ.get("PJRT_DEVICE"),
        "devices": [{"index": i, "platform": "tpu", "backend": "torch_xla"} for i in range(world_size)],
        "reason": None,
    }


def discover_tpu() -> dict[str, Any]:
    """Discover real TPU availability across JAX and PyTorch/XLA without silent fallback."""
    jax_info = _probe_jax_tpu()
    txla_info = _probe_torch_xla_tpu()

    available_backends: list[str] = []
    if jax_info.get("tpu_available"):
        available_backends.append("jax")
    if txla_info.get("tpu_available"):
        available_backends.append("torch_xla")

    preferred = available_backends[0] if available_backends else None
    reason = None
    if not available_backends:
        reason = (
            f"No real TPU hardware detected. "
            f"JAX: {jax_info.get('reason')}; "
            f"PyTorch/XLA: {txla_info.get('reason')}."
        )

    return {
        "available": bool(available_backends),
        "preferred_backend": preferred,
        "available_backends": available_backends,
        "jax": jax_info,
        "torch_xla": txla_info,
        "reason": reason,
    }


def discover_runtimes(cuda_info: dict[str, Any], tpu_info: dict[str, Any]) -> dict[str, Any]:
    """Collect installed runtime versions; unsupported/missing runtimes are null with reasons."""
    runtimes: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": None,
        "numpy": None,
        "jax": tpu_info.get("jax", {}).get("version"),
        "jaxlib": tpu_info.get("jax", {}).get("jaxlib_version"),
        "torch_xla": tpu_info.get("torch_xla", {}).get("version"),
        "cuda_runtime": cuda_info.get("cuda_runtime_version"),
        "cudnn": cuda_info.get("cudnn_version"),
        "nvidia_driver": cuda_info.get("driver_version"),
    }
    for mod_name in ("torch", "numpy"):
        try:
            mod = importlib.import_module(mod_name)
            runtimes[mod_name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            runtimes[mod_name] = None
    return runtimes


def discover_environment(root: Path = Path("/")) -> dict[str, Any]:
    """Run complete Linux hardware, topology, memory, NUMA, accelerator, and runtime discovery."""
    virt = detect_virtualization(root)
    cpu = discover_cpu_topology(root)
    meminfo_raw = _read_text(root / "proc/meminfo") or ""
    memory = parse_meminfo(meminfo_raw)
    numa = discover_numa_topology(root, virtualization=virt)
    cuda = discover_cuda()
    tpu = discover_tpu()
    runtimes = discover_runtimes(cuda, tpu)

    return {
        # v1-compatible top-level environment keys
        "os": platform.system(),
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        # Extended discovery metadata
        "virtualization": virt,
        "cpu": cpu,
        "memory": memory,
        "numa": numa,
        "accelerators": {
            "cuda": cuda,
            "tpu": tpu,
            "dcgm": unsupported_telemetry("DCGM telemetry requires NVIDIA DCGM service and is not enabled in local mode"),
        },
        "runtimes": runtimes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Discover Linux hardware, NUMA, and AI accelerator runtimes.")
    parser.add_argument("--output", type=Path, help="Optional path to write discovery JSON.")
    args = parser.parse_args(argv)

    payload = {
        "schema_version": 1,
        "kind": "hardware_discovery",
        "provenance": build_provenance(),
        "environment": discover_environment(),
    }
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
