"""Benchmark DD arithmetic against native float64.

Usage: uv run python benchmarks/bench_ops.py
"""

import time

import torch

import torch_dd as dd

N = 1_000_000
MM_SIZE = 128
WARMUP = 3
REPEAT = 10


def _time(fn, device):
    for _ in range(WARMUP):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def run(device):
    gen = torch.Generator().manual_seed(0)
    a = (torch.rand(N, generator=gen, dtype=torch.float64) + 0.5).to(device)
    b = (torch.rand(N, generator=gen, dtype=torch.float64) + 0.5).to(device)
    da, db = dd.from_tensor(a), dd.from_tensor(b)
    ta = dd.DDTensor(da.hi, da.lo)
    tb = dd.DDTensor(db.hi, db.lo)
    ma = (torch.rand(MM_SIZE, MM_SIZE, generator=gen, dtype=torch.float64) + 0.5).to(device)
    mb = (torch.rand(MM_SIZE, MM_SIZE, generator=gen, dtype=torch.float64) + 0.5).to(device)
    dma, dmb = dd.from_tensor(ma), dd.from_tensor(mb)

    cases = [
        ("add", lambda: a + b, lambda: dd.add(da, db)),
        ("mul", lambda: a * b, lambda: dd.mul(da, db)),
        ("div", lambda: a / b, lambda: dd.div(da, db)),
        ("sqrt", lambda: torch.sqrt(a), lambda: dd.sqrt(da)),
        ("sum", lambda: a.sum(), lambda: dd.sum(da)),
        (f"mm {MM_SIZE}x{MM_SIZE}", lambda: ma @ mb, lambda: dd.mm(dma, dmb)),
        ("add (DDTensor)", lambda: a + b, lambda: ta + tb),
        ("mul (DDTensor)", lambda: a * b, lambda: ta * tb),
    ]
    print(f"\n== {device} (n={N:,}) ==")
    print(f"{'op':<18} {'float64':>12} {'dd':>12} {'ratio':>8}")
    for name, f64_fn, dd_fn in cases:
        t_f64 = _time(f64_fn, device)
        t_dd = _time(dd_fn, device)
        print(f"{name:<18} {t_f64 * 1e3:>10.3f}ms {t_dd * 1e3:>10.3f}ms {t_dd / t_f64:>7.1f}x")


def main():
    print(f"torch {torch.__version__}")
    run("cpu")
    if torch.cuda.is_available():
        run("cuda")


if __name__ == "__main__":
    main()
