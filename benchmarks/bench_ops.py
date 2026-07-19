"""Benchmark DD arithmetic against native float64, across element counts.

Usage: uv run python benchmarks/bench_ops.py [--plot-only]
Writes results.csv, scaling.png, per_element.png, and results.png next to
this script. --plot-only regenerates the plots from an existing results.csv
without re-measuring.

Each measurement reports mean +- standard error (SEM). The repeat count is
adapted to a per-case time budget so large cases stay affordable.
"""

import argparse
import csv
import math
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import torch_dd as dd

ELEM_SIZES = [1_000, 10_000, 100_000, 1_000_000, 10_000_000]
# Elementwise ops only; on CPU a single 1e8 DD division already takes >15 s,
# so the largest tier is restricted to CUDA.
CUDA_EXTRA_ELEM_SIZES = [100_000_000]
# The measured paths (FP64 kernel / Ozaki) do not materialize the (n, k, m)
# product, so large sizes are fine. Do not run these sizes through the
# pure-torch fallback mm: it would need ~17 GB at 1024.
MM_SIZES = [128, 256, 512, 1024, 2048]
TIME_BUDGET_S = 1.5
MIN_REPEAT, MAX_REPEAT = 3, 10
OUT_DIR = Path(__file__).resolve().parent

ELEM_OPS = ["add", "mul", "div", "sqrt", "sum", "add (DDTensor)", "mul (DDTensor)"]


def _measure(fn, device):
    def once():
        t0 = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - t0

    fn()
    if device == "cuda":
        torch.cuda.synchronize()
    estimate = once()
    repeats = max(MIN_REPEAT, min(MAX_REPEAT, int(TIME_BUDGET_S / max(estimate, 1e-9))))
    if estimate < 0.05:
        once()  # extra warmup for short kernels
    times = [once() for _ in range(repeats)]
    mean = statistics.mean(times)
    sem = statistics.stdev(times) / math.sqrt(repeats)
    return mean, sem, repeats


def _record(name, device, n, f64_fn, dd_fn):
    f64_mean, f64_sem, reps = _measure(f64_fn, device)
    dd_mean, dd_sem, _ = _measure(dd_fn, device)
    ratio = dd_mean / f64_mean
    ratio_sem = ratio * math.sqrt((f64_sem / f64_mean) ** 2 + (dd_sem / dd_mean) ** 2)
    print(
        f"{name:<18} n={n:>10,} {f64_mean * 1e3:>10.3f}±{f64_sem * 1e3:.3f}ms"
        f" {dd_mean * 1e3:>10.3f}±{dd_sem * 1e3:.3f}ms {ratio:>7.1f}x"
    )
    return {
        "op": name,
        "device": device,
        "n": n,
        "repeats": reps,
        "float64_mean_ms": round(f64_mean * 1e3, 6),
        "float64_sem_ms": round(f64_sem * 1e3, 6),
        "dd_mean_ms": round(dd_mean * 1e3, 6),
        "dd_sem_ms": round(dd_sem * 1e3, 6),
        "ratio": round(ratio, 2),
        "ratio_sem": round(ratio_sem, 3),
    }


def run(device):
    records = []
    print(f"\n== {device} ==")
    sizes = ELEM_SIZES + (CUDA_EXTRA_ELEM_SIZES if device == "cuda" else [])
    for n in sizes:
        gen = torch.Generator().manual_seed(0)
        a = (torch.rand(n, generator=gen, dtype=torch.float64) + 0.5).to(device)
        b = (torch.rand(n, generator=gen, dtype=torch.float64) + 0.5).to(device)
        da, db = dd.from_tensor(a), dd.from_tensor(b)
        ta = dd.DDTensor(da.hi, da.lo)
        tb = dd.DDTensor(db.hi, db.lo)
        cases = [
            ("add", lambda: a + b, lambda: dd.add(da, db)),
            ("mul", lambda: a * b, lambda: dd.mul(da, db)),
            ("div", lambda: a / b, lambda: dd.div(da, db)),
            ("sqrt", lambda: torch.sqrt(a), lambda: dd.sqrt(da)),
            ("sum", lambda: a.sum(), lambda: dd.sum(da)),
            ("add (DDTensor)", lambda: a + b, lambda: ta + tb),
            ("mul (DDTensor)", lambda: a * b, lambda: ta * tb),
        ]
        for name, f64_fn, dd_fn in cases:
            records.append(_record(name, device, n, f64_fn, dd_fn))
        del a, b, da, db, ta, tb, cases
        if device == "cuda":
            torch.cuda.empty_cache()
    for s in MM_SIZES:
        gen = torch.Generator().manual_seed(1)
        ma = (torch.rand(s, s, generator=gen, dtype=torch.float64) + 0.5).to(device)
        mb = (torch.rand(s, s, generator=gen, dtype=torch.float64) + 0.5).to(device)
        dma, dmb = dd.from_tensor(ma), dd.from_tensor(mb)
        records.append(_record("mm", device, s, lambda: ma @ mb, lambda: dd.mm(dma, dmb)))
    return records


def write_csv(records, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def read_csv(path):
    records = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            records.append(
                {
                    "op": row["op"],
                    "device": row["device"],
                    "n": int(row["n"]),
                    "repeats": int(row["repeats"]),
                    "float64_mean_ms": float(row["float64_mean_ms"]),
                    "float64_sem_ms": float(row["float64_sem_ms"]),
                    "dd_mean_ms": float(row["dd_mean_ms"]),
                    "dd_sem_ms": float(row["dd_sem_ms"]),
                    "ratio": float(row["ratio"]),
                    "ratio_sem": float(row["ratio_sem"]),
                }
            )
    return records


_DEVICE_COLORS = {"cpu": "tab:blue", "cuda": "tab:orange"}


def write_scaling_plot(records, path):
    ops = ELEM_OPS + ["mm"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharey=False)
    for ax, op in zip(axes.flat, ops):
        for device in sorted({r["device"] for r in records}):
            rows = [r for r in records if r["op"] == op and r["device"] == device]
            if not rows:
                continue
            xs = [r["n"] for r in rows]
            color = _DEVICE_COLORS.get(device)
            ax.errorbar(
                xs,
                [r["float64_mean_ms"] for r in rows],
                yerr=[r["float64_sem_ms"] for r in rows],
                color=color,
                linestyle="--",
                marker="o",
                markersize=3,
                capsize=2,
                label=f"{device} float64",
            )
            ax.errorbar(
                xs,
                [r["dd_mean_ms"] for r in rows],
                yerr=[r["dd_sem_ms"] for r in rows],
                color=color,
                linestyle="-",
                marker="s",
                markersize=3,
                capsize=2,
                label=f"{device} dd",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(op)
        ax.set_xlabel("matrix side" if op == "mm" else "elements")
        ax.set_ylabel("time [ms]")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"double-double scaling, mean±SEM (torch {torch.__version__})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def write_per_element_plot(records, path):
    # Time divided by the work per call: n for elementwise ops, n**3
    # multiply-adds for mm. An O(n) region shows up as a horizontal line.
    ops = ELEM_OPS + ["mm"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharey=False)
    for ax, op in zip(axes.flat, ops):
        for device in sorted({r["device"] for r in records}):
            rows = [r for r in records if r["op"] == op and r["device"] == device]
            if not rows:
                continue
            xs = [r["n"] for r in rows]
            divs = [r["n"] ** 3 if op == "mm" else r["n"] for r in rows]
            color = _DEVICE_COLORS.get(device)
            for impl, style, marker in [("float64", "--", "o"), ("dd", "-", "s")]:
                ax.errorbar(
                    xs,
                    [r[f"{impl}_mean_ms"] * 1e6 / d for r, d in zip(rows, divs)],
                    yerr=[r[f"{impl}_sem_ms"] * 1e6 / d for r, d in zip(rows, divs)],
                    color=color,
                    linestyle=style,
                    marker=marker,
                    markersize=3,
                    capsize=2,
                    label=f"{device} {impl}",
                )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(op)
        ax.set_xlabel("matrix side" if op == "mm" else "elements")
        ax.set_ylabel("ns / product term" if op == "mm" else "ns / element")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(
        f"double-double time per element, mean±SEM (torch {torch.__version__})"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def write_ratio_plot(records, path):
    # Largest size per op, with the SEM propagated into the ratio.
    devices = sorted({r["device"] for r in records})
    ops = ELEM_OPS + ["mm"]
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / len(devices)
    for i, device in enumerate(devices):
        ys, errs, labels = [], [], []
        for op in ops:
            rows = [r for r in records if r["op"] == op and r["device"] == device]
            top = max(rows, key=lambda r: r["n"])
            ys.append(top["ratio"])
            errs.append(top["ratio_sem"])
            labels.append(op)
        xs = [j + (i - (len(devices) - 1) / 2) * width for j in range(len(ops))]
        bars = ax.bar(xs, ys, width=width, yerr=errs, capsize=3, label=device)
        ax.bar_label(bars, fmt="%.0fx", fontsize=8, padding=2)
    ax.set_xticks(range(len(ops)), ops, rotation=20, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("slowdown vs native float64 (log scale)")
    ax.set_title(
        f"double-double slowdown at the largest measured size per device "
        f"(mm {MM_SIZES[-1]}), mean±SEM, torch {torch.__version__}"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="regenerate plots from an existing results.csv without measuring",
    )
    args = parser.parse_args()
    print(f"torch {torch.__version__}")
    if args.plot_only:
        records = read_csv(OUT_DIR / "results.csv")
    else:
        records = run("cpu")
        if torch.cuda.is_available():
            records += run("cuda")
        write_csv(records, OUT_DIR / "results.csv")
    write_scaling_plot(records, OUT_DIR / "scaling.png")
    write_per_element_plot(records, OUT_DIR / "per_element.png")
    write_ratio_plot(records, OUT_DIR / "results.png")
    print(f"\nwrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
