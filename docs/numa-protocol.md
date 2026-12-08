# NUMA Locality Experimental Protocol

`benchmarks/numa/locality.py` implements InferQual's NUMA discovery and local-vs-remote memory locality validation protocol.

## Discovery & Guardrails

Before executing any memory allocation test, the runner inspects Linux sysfs and process masks:

- `/sys/devices/system/node/online` and `/sys/devices/system/node/has_memory`
- `/sys/devices/system/node/node*/cpulist`, `distance`, `meminfo`, and `vmstat`
- `/proc/self/status` (`Cpus_allowed_list` and `Mems_allowed_list`)
- Host virtualization (`systemd-detect-virt`, `/sys/class/dmi/id/*`, `/proc/cpuinfo` `hypervisor` flag)

### Mandatory `NOT_RUN` Condition

If `len(accessible_nodes) < 2` (fewer than two online memory nodes permitted by `Mems_allowed_list`), the runner immediately outputs a structured `status: "NOT_RUN"` report with `metrics: null`, full topology discovery, and a `vmstat` snapshot. It never fabricates remote latency or bandwidth numbers.

### Physical NUMA vs Virtual NUMA

The runner explicitly classifies multi-node topologies:

- `physical_numa` (`evidence_validity: "physical_locality_validation"`): Bare-metal multi-socket / multi-NUMA host. Valid for measuring real interconnect locality penalties.
- `virtual_numa` (`evidence_validity: "virtual_functionality_test_only"`): Virtualized host (e.g., QEMU/KVM vNUMA). Useful for verifying `numactl` pinning, `numa_maps` parsing, and reporting pipelines, **not** proof of physical NUMA interconnect penalties.

## Experimental Procedure (Hosts with >= 2 Accessible Nodes)

1. **Safe memory sizing**: Working-set buffers are bounded to `<= 256 MiB` per array and capped at `5%` of the smallest target node's free memory. No global `sysctl` changes are ever made.
2. **Local condition**: Spawns an isolated worker with `numactl --cpunodebind=<A> --membind=<A>` across repeated independent trials (`--trials 5`).
3. **Remote condition**: Spawns an isolated worker with `numactl --cpunodebind=<A> --membind=<B>` (`B != A`) across repeated independent trials.
4. **Measurements per condition**:
   - **Memory bandwidth**: FP32 STREAM-like Triad (`c = a + 3 * b`) in GB/s on freshly allocated, page-faulted buffers.
   - **Workload latency**: Fixed deterministic MLP/MatMul workload (`p50_ms`, `p95_ms`, `samples_per_second`, `gflops`) with CPU FP32 numerical correctness check.
   - **Placement verification**: Parses `/proc/self/numa_maps` anonymous mappings while buffers are live to report exact resident page counts and shares per NUMA node (`N0`, `N1`, ...).
   - **Allocation fallback counters**: Captures `/sys/devices/system/node/node*/vmstat` deltas (`numa_hit`, `numa_miss`, `numa_foreign`, `numa_local`, `numa_other`) before and after each condition.

> **Counter semantics warning**: `node_vmstat` `numa_hit` and `numa_miss` measure kernel memory allocation preference and fallback events. They must **not** be treated as remote memory-access counts.

## Running the Experiment

```sh
# Multi-node host (or single-node host to capture explicit NOT_RUN evidence)
python3 -m benchmarks.numa.locality \
  --workload mlp \
  --batch 32 \
  --width 512 \
  --threads 2 \
  --iterations 100 \
  --warmup 20 \
  --trials 5 \
  --buffer-mib 64 \
  --output reports/numa-locality.json
```
