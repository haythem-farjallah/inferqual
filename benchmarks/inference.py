"""Reproducible synthetic-input PyTorch MLP inference microbenchmark."""
import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path
import torch


def cpu_model():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def percentile(values, p):
    return sorted(values)[max(0, math.ceil(len(values) * p) - 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--warmup', type=int, default=30)
    parser.add_argument('--inject-delay-ms', type=float, default=0, help='Deliberate per-batch delay for testing the gate; not a real infrastructure defect')
    args = parser.parse_args()
    if min(args.batch, args.width, args.threads, args.warmup) < 1 or args.iterations < 2 or not math.isfinite(args.inject_delay_ms) or args.inject_delay_ms < 0:
        parser.error('invalid benchmark configuration')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is not available')
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model = torch.nn.Sequential(torch.nn.Linear(args.width, args.width), torch.nn.ReLU(), torch.nn.Linear(args.width, args.width)).eval().to(args.device)
    x = torch.randn(args.batch, args.width, device=args.device)
    sync = torch.cuda.synchronize if args.device == 'cuda' else lambda: None
    durations = []
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(x)
        sync()
        for _ in range(args.iterations):
            start = time.perf_counter_ns()
            y = model(x)
            sync()
            if args.inject_delay_ms:
                time.sleep(args.inject_delay_ms / 1000)
            durations.append((time.perf_counter_ns() - start) / 1e6)
        if not torch.isfinite(y).all().item():
            raise RuntimeError('non-finite model output')
    hardware = cpu_model() if args.device == 'cpu' else torch.cuda.get_device_name()
    result = {
        'schema_version': 1,
        'workload': {'model': 'mlp-2layer-fp32-seed42-v1', 'batch': args.batch, 'width': args.width, 'threads': args.threads, 'device': args.device, 'runtime': str(torch.__version__), 'hardware': hardware, 'iterations': args.iterations, 'warmup': args.warmup},
        'environment': {'os': platform.system(), 'kernel': platform.release(), 'architecture': platform.machine(), 'python': platform.python_version()},
        'experiment': {'injected_delay_ms': args.inject_delay_ms},
        'metrics': {'p50_ms': statistics.median(durations), 'p95_ms': percentile(durations, 0.95), 'samples_per_second': args.batch * len(durations) * 1000 / sum(durations)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['metrics']))


if __name__ == '__main__':
    main()
