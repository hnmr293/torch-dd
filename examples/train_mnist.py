"""Train an MNIST classifier entirely in double-double precision.

Every weight, activation, gradient and optimizer state is a torch-dd value, so
the whole training loop runs at ~106-bit precision. The model is a small MLP
(784 -> hidden -> 10) optimized with the DD AdamW from ``dd_adamw.py``.

Run:  python examples/train_mnist.py            # quick subset run
      python examples/train_mnist.py --full     # all 60k training images
      python examples/train_mnist.py --device cuda --epochs 5
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from torch_dd import DDTensor

from dd_adamw import DDAdamW
from mnist_data import load_mnist


def _leaf(shape, scale, gen, device):
    w = (torch.randn(shape, generator=gen, dtype=torch.float64) * scale).to(device)
    return DDTensor(w, torch.zeros_like(w), requires_grad=True)


class DDMLP:
    """A two-layer MLP whose parameters are DDTensor leaves."""

    def __init__(self, in_dim, hidden, out_dim, device, seed=0):
        gen = torch.Generator().manual_seed(seed)
        # He initialization for the ReLU hidden layer.
        self.w1 = _leaf((in_dim, hidden), (2.0 / in_dim) ** 0.5, gen, device)
        self.b1 = _leaf((hidden,), 0.0, gen, device)
        self.w2 = _leaf((hidden, out_dim), (2.0 / hidden) ** 0.5, gen, device)
        self.b2 = _leaf((out_dim,), 0.0, gen, device)

    def parameters(self):
        return [self.w1, self.b1, self.w2, self.b2]

    def __call__(self, x: DDTensor) -> DDTensor:
        h = F.relu(x @ self.w1 + self.b1)
        return h @ self.w2 + self.b2


def _to_dd(images, idx, device):
    batch = torch.from_numpy(images[idx]).to(torch.float64).to(device)
    return DDTensor(batch, torch.zeros_like(batch))


@torch.no_grad()
def accuracy(model, images, labels, device, batch=512):
    correct = 0
    for start in range(0, len(labels), batch):
        idx = slice(start, start + batch)
        logits = model(_to_dd(images, idx, device))
        pred = logits.hi.argmax(dim=1).cpu()
        correct += (pred == torch.from_numpy(labels[idx])).sum().item()
    return correct / len(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument(
        "--train-size",
        type=int,
        default=10000,
        help="training images to use (subset for a quick demo)",
    )
    ap.add_argument("--full", action="store_true", help="use all 60k training images")
    args = ap.parse_args()
    device = args.device

    train_x, train_y, test_x, test_y = load_mnist()
    n_train = len(train_y) if args.full else min(args.train_size, len(train_y))
    train_x, train_y = train_x[:n_train], train_y[:n_train]
    print(f"device={device}  train={n_train}  test={len(test_y)}  hidden={args.hidden}")

    model = DDMLP(784, args.hidden, 10, device)
    opt = DDAdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f"initial test accuracy: {accuracy(model, test_x, test_y, device):.4f}")
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n_train)
        t0 = time.time()
        running = 0.0
        n_batches = 0
        for start in range(0, n_train, args.batch_size):
            idx = perm[start : start + args.batch_size].numpy()
            x = _to_dd(train_x, idx, device)
            y = torch.from_numpy(train_y[idx]).to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            running += loss.hi.item()
            n_batches += 1
        acc = accuracy(model, test_x, test_y, device)
        print(
            f"epoch {epoch}: loss={running / n_batches:.4f}  "
            f"test_acc={acc:.4f}  ({time.time() - t0:.1f}s)"
        )


if __name__ == "__main__":
    main()
