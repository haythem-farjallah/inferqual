"""Tests for Linux hardware, CPU topology, NUMA, virtualization, and runtime discovery."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from benchmarks.discovery import (
    detect_virtualization,
    discover_cpu_topology,
    discover_environment,
    discover_numa_topology,
    parse_linux_id_list,
    parse_meminfo,
    parse_node_vmstat_numa,
    parse_proc_status_lists,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _build_fake_sysfs(
    root: Path,
    *,
    num_nodes: int,
    mems_allowed: str,
    dmi_vendor: str,
    dmi_product: str,
    hypervisor_flag: bool = False,
) -> None:
    flags = "fpu avx2 hypervisor" if hypervisor_flag else "fpu avx2"
    cpuinfo_blocks = []
    for cpu_id in range(num_nodes * 2):
        cpuinfo_blocks.append(
            f"processor\t: {cpu_id}\n"
            f"vendor_id\t: GenuineIntel\n"
            f"model name\t: Synthetic Xeon Test CPU\n"
            f"flags\t\t: {flags}\n"
        )
        _write(root / f"sys/devices/system/cpu/cpu{cpu_id}/topology/physical_package_id", str(cpu_id // 2))
        _write(root / f"sys/devices/system/cpu/cpu{cpu_id}/topology/core_id", str(cpu_id % 2))

    _write(root / "proc/cpuinfo", "\n".join(cpuinfo_blocks))
    _write(root / "sys/devices/system/cpu/online", f"0-{num_nodes * 2 - 1}")
    _write(
        root / "proc/meminfo",
        "MemTotal:       32768000 kB\nMemFree:        16384000 kB\nMemAvailable:   24576000 kB\n",
    )
    _write(
        root / "proc/self/status",
        f"Cpus_allowed_list:\t0-{num_nodes * 2 - 1}\nMems_allowed_list:\t{mems_allowed}\n",
    )
    _write(root / "sys/class/dmi/id/sys_vendor", dmi_vendor)
    _write(root / "sys/class/dmi/id/product_name", dmi_product)

    node_range = "0" if num_nodes == 1 else f"0-{num_nodes - 1}"
    _write(root / "sys/devices/system/node/online", node_range)
    _write(root / "sys/devices/system/node/has_memory", node_range)

    for nid in range(num_nodes):
        ndir = root / f"sys/devices/system/node/node{nid}"
        _write(ndir / "cpulist", f"{nid * 2}-{nid * 2 + 1}")
        distances = " ".join("10" if j == nid else "21" for j in range(num_nodes))
        _write(ndir / "distance", distances)
        _write(
            ndir / "meminfo",
            f"Node {nid} MemTotal: 16384000 kB\nNode {nid} MemFree: 8192000 kB\nNode {nid} MemUsed: 8192000 kB\n",
        )
        _write(
            ndir / "vmstat",
            "numa_hit 1000\nnuma_miss 5\nnuma_foreign 2\nnuma_interleave 1\nnuma_local 995\nnuma_other 5\n",
        )


class TestDiscoveryParsersAndTopology(unittest.TestCase):
    def test_parse_linux_id_list(self) -> None:
        self.assertEqual(parse_linux_id_list("0-3,6,8-9"), [0, 1, 2, 3, 6, 8, 9])
        self.assertEqual(parse_linux_id_list("0"), [0])
        self.assertEqual(parse_linux_id_list(""), [])

    def test_parse_meminfo_and_proc_status(self) -> None:
        mem = parse_meminfo("MemTotal: 2048 kB\nMemAvailable: 1024 kB\nMemFree: 512 kB\n")
        self.assertEqual(mem["total_mib"], 2.0)
        self.assertEqual(mem["available_mib"], 1.0)
        self.assertEqual(mem["free_mib"], 0.5)

        st = parse_proc_status_lists("Cpus_allowed_list:\t0-3\nMems_allowed_list:\t0,2\n")
        self.assertEqual(st["cpus_allowed"], [0, 1, 2, 3])
        self.assertEqual(st["mems_allowed"], [0, 2])

        vm = parse_node_vmstat_numa("numa_hit 12\nnuma_miss 3\nother_key 99\n")
        self.assertEqual(vm, {"numa_hit": 12, "numa_miss": 3})

    def test_physical_two_node_numa_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_fake_sysfs(
                root,
                num_nodes=2,
                mems_allowed="0-1",
                dmi_vendor="Dell Inc.",
                dmi_product="PowerEdge R750",
                hypervisor_flag=False,
            )
            virt = detect_virtualization(root)
            self.assertEqual(virt["host_type"], "physical")
            self.assertFalse(virt["is_virtualized"])

            cpu = discover_cpu_topology(root)
            self.assertEqual(cpu["logical_cpus"], 4)
            self.assertEqual(cpu["sockets"], 2)
            self.assertEqual(cpu["physical_cores"], 4)

            numa = discover_numa_topology(root, virtualization=virt)
            self.assertEqual(numa["node_count"], 2)
            self.assertEqual(numa["accessible_nodes"], [0, 1])
            self.assertTrue(numa["multi_node_accessible"])
            self.assertEqual(numa["classification"], "physical_numa")
            self.assertEqual(numa["nodes"][0]["distances"], [10, 21])

    def test_virtual_qemu_two_node_numa_classified_virtual(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_fake_sysfs(
                root,
                num_nodes=2,
                mems_allowed="0-1",
                dmi_vendor="QEMU",
                dmi_product="Standard PC (Q35 + ICH9, 2009)",
                hypervisor_flag=True,
            )
            virt = detect_virtualization(root)
            self.assertEqual(virt["host_type"], "virtual")
            self.assertTrue(virt["is_virtualized"])
            self.assertEqual(virt["hypervisor"], "qemu")

            numa = discover_numa_topology(root, virtualization=virt)
            self.assertEqual(numa["classification"], "virtual_numa")
            self.assertTrue(numa["multi_node_accessible"])

    def test_restricted_mems_allowed_blocks_multi_node(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_fake_sysfs(
                root,
                num_nodes=2,
                mems_allowed="0",
                dmi_vendor="Supermicro",
                dmi_product="SYS-420GP",
            )
            numa = discover_numa_topology(root)
            self.assertEqual(numa["node_count"], 2)
            self.assertEqual(numa["accessible_nodes"], [0])
            self.assertFalse(numa["multi_node_accessible"])

    def test_live_host_environment_discovery(self) -> None:
        env = discover_environment()
        self.assertEqual(env["os"], "Linux")
        self.assertGreaterEqual(env["cpu"]["logical_cpus"], 1)
        self.assertIsNotNone(env["memory"]["total_mib"])
        self.assertIn("numa", env)
        self.assertIn("cuda", env["accelerators"])
        self.assertIn("tpu", env["accelerators"])
        self.assertIn("python", env["runtimes"])


if __name__ == "__main__":
    unittest.main()
