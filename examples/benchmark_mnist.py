"""Compare MNIST training speed and accuracy across numeric precisions.

The model, initialization, minibatch order, and optimizer hyperparameters are
kept the same for double-double, float64, float32, and bfloat16. Both the public
DDTensor AdamW and the faster native DD optimizer are measured. Iteration time
covers zero_grad, forward, backward, and optimizer step; input conversion and
evaluation are excluded.

Run:  python examples/benchmark_mnist.py
      python examples/benchmark_mnist.py --device cuda --full --epochs 5
      python examples/benchmark_mnist.py --precisions fp32 bf16
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dd_adamw import DDAdamW
from dd_adamw_native import DDAdamW as DDAdamWNative
from mnist_data import load_mnist
from train_mnist import DDMLP, _to_dd, accuracy as dd_accuracy

DD_PRECISIONS = ("dd", "dd-native")
PRECISIONS = ("fp64", "fp32", "bf16", *DD_PRECISIONS)
DTYPES = {
    "fp64": torch.float64,
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
}
DEFAULT_OUTPUT = Path(__file__).with_name("mnist_benchmark_results.csv")


def _leaf(shape, scale, generator, dtype, device):
    # Generate once in fp64, then cast, so every precision starts from the same
    # values up to the rounding imposed by that precision.
    value = torch.randn(shape, generator=generator, dtype=torch.float64) * scale
    return value.to(device=device, dtype=dtype).requires_grad_()


class NativeMLP:
    """Native PyTorch counterpart of train_mnist.DDMLP."""

    def __init__(self, in_dim, hidden, out_dim, dtype, device, seed=0):
        generator = torch.Generator().manual_seed(seed)
        self.w1 = _leaf(
            (in_dim, hidden), (2.0 / in_dim) ** 0.5, generator, dtype, device
        )
        self.b1 = _leaf((hidden,), 0.0, generator, dtype, device)
        self.w2 = _leaf(
            (hidden, out_dim), (2.0 / hidden) ** 0.5, generator, dtype, device
        )
        self.b2 = _leaf((out_dim,), 0.0, generator, dtype, device)

    def parameters(self):
        return [self.w1, self.b1, self.w2, self.b2]

    def __call__(self, x):
        hidden = F.relu(x @ self.w1 + self.b1)
        return hidden @ self.w2 + self.b2


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _mean_sem(values):
    mean = statistics.mean(values)
    sem = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return mean, sem


@torch.no_grad()
def native_accuracy(model, images, labels, dtype, device, batch_size):
    correct = 0
    for start in range(0, len(labels), batch_size):
        index = slice(start, start + batch_size)
        inputs = torch.from_numpy(images[index]).to(device=device, dtype=dtype)
        predictions = model(inputs).argmax(dim=1).cpu()
        correct += (predictions == torch.from_numpy(labels[index])).sum().item()
    return correct / len(labels)


def _make_training_objects(precision, args, device):
    if precision in DD_PRECISIONS:
        model = DDMLP(784, args.hidden, 10, device, seed=args.seed)
        optimizer_class = DDAdamWNative if precision == "dd-native" else DDAdamW
        optimizer = optimizer_class(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        return model, optimizer

    dtype = DTYPES[precision]
    model = NativeMLP(784, args.hidden, 10, dtype, device, seed=args.seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    return model, optimizer


def _prepare_batch(precision, images, labels, indices, device):
    if precision in DD_PRECISIONS:
        inputs = _to_dd(images, indices, device)
    else:
        inputs = torch.from_numpy(images[indices]).to(
            device=device, dtype=DTYPES[precision]
        )
    targets = torch.from_numpy(labels[indices]).to(device)
    _synchronize(device)
    return inputs, targets


def _evaluate(precision, model, test_x, test_y, args, device):
    if precision in DD_PRECISIONS:
        return dd_accuracy(model, test_x, test_y, device, batch=args.eval_batch_size)
    return native_accuracy(
        model,
        test_x,
        test_y,
        DTYPES[precision],
        device,
        args.eval_batch_size,
    )


def train_once(precision, train_x, train_y, test_x, test_y, args, device, run):
    model, optimizer = _make_training_objects(precision, args, device)
    permutation_generator = torch.Generator().manual_seed(args.seed + run)
    iteration_times = []
    final_loss = math.nan

    for epoch in range(1, args.epochs + 1):
        permutation = torch.randperm(len(train_y), generator=permutation_generator)
        epoch_times = []
        epoch_losses = []
        for start in range(0, len(train_y), args.batch_size):
            indices = permutation[start : start + args.batch_size].numpy()
            inputs, targets = _prepare_batch(
                precision, train_x, train_y, indices, device
            )

            started = time.perf_counter()
            optimizer.zero_grad()
            loss = F.cross_entropy(model(inputs), targets)
            loss.backward()
            optimizer.step()
            _synchronize(device)
            elapsed = time.perf_counter() - started

            epoch_times.append(elapsed)
            iteration_times.append(elapsed)
            loss_value = loss.hi.item() if precision in DD_PRECISIONS else loss.item()
            epoch_losses.append(loss_value)

        final_loss = statistics.mean(epoch_losses)
        epoch_mean, _ = _mean_sem(epoch_times)
        print(
            f"  run {run + 1} epoch {epoch}: loss={final_loss:.4f}  "
            f"iteration={epoch_mean * 1e3:.3f} ms"
        )

    accuracy = _evaluate(precision, model, test_x, test_y, args, device)
    excluded = min(args.warmup_iterations, max(0, len(iteration_times) - 1))
    return {
        "times": iteration_times[excluded:],
        "accuracy": accuracy,
        "loss": final_loss,
        "warmup_excluded": excluded,
    }


def benchmark_precision(precision, data, args, device):
    print(f"\n== {precision} ==")
    all_times = []
    accuracies = []
    losses = []
    excluded = 0
    for run in range(args.runs):
        result = train_once(precision, *data, args, device, run)
        all_times.extend(result["times"])
        accuracies.append(result["accuracy"])
        losses.append(result["loss"])
        excluded += result["warmup_excluded"]
        print(f"  run {run + 1} test accuracy: {result['accuracy']:.4f}")

    iteration_mean, iteration_sem = _mean_sem(all_times)
    accuracy_mean, accuracy_sem = _mean_sem(accuracies)
    loss_mean, loss_sem = _mean_sem(losses)
    return {
        "precision": precision,
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        ),
        "torch_version": torch.__version__,
        "runs": args.runs,
        "epochs": args.epochs,
        "train_size": len(data[1]),
        "batch_size": args.batch_size,
        "hidden": args.hidden,
        "timed_iterations": len(all_times),
        "warmup_iterations_excluded": excluded,
        "iteration_mean_ms": iteration_mean * 1e3,
        "iteration_sem_ms": iteration_sem * 1e3,
        "final_loss_mean": loss_mean,
        "final_loss_sem": loss_sem,
        "test_accuracy_mean": accuracy_mean,
        "test_accuracy_sem": accuracy_sem,
    }


def write_results(results, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


def print_comparison(results):
    print("\n== comparison ==")
    print(
        f"{'precision':<10} {'iteration mean +- SEM':>26} "
        f"{'test accuracy mean +- SEM':>27}"
    )
    for result in results:
        timing = (
            f"{result['iteration_mean_ms']:.3f} +- "
            f"{result['iteration_sem_ms']:.3f} ms"
        )
        accuracy = (
            f"{result['test_accuracy_mean']:.4f} +- "
            f"{result['test_accuracy_sem']:.4f}"
        )
        print(f"{result['precision']:<10} {timing:>26} {accuracy:>27}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--precisions",
        nargs="+",
        choices=PRECISIONS,
        default=list(PRECISIONS),
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup-iterations", type=int, default=5)
    parser.add_argument(
        "--train-size",
        type=int,
        default=10000,
        help="training images to use (ignored with --full)",
    )
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if "bf16" in args.precisions and device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("the selected CUDA device does not support bfloat16")
    if args.epochs < 1 or args.runs < 1 or args.batch_size < 1:
        raise ValueError("epochs, runs, and batch-size must be positive")
    if args.warmup_iterations < 0:
        raise ValueError("warmup-iterations must be non-negative")

    train_x, train_y, test_x, test_y = load_mnist()
    train_size = len(train_y) if args.full else min(args.train_size, len(train_y))
    data = (train_x[:train_size], train_y[:train_size], test_x, test_y)
    print(
        f"torch={torch.__version__}  device={device}  train={train_size}  "
        f"test={len(test_y)}  hidden={args.hidden}"
    )

    results = [
        benchmark_precision(precision, data, args, device)
        for precision in args.precisions
    ]
    print_comparison(results)
    write_results(results, args.output)
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
