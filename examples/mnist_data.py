"""Minimal MNIST loader (no torchvision): download the IDX files once and
parse them with numpy. Files are cached under ``root`` (default examples/data).
"""

from __future__ import annotations

import gzip
import os
import urllib.request

import numpy as np

_MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _fetch(name: str, root: str) -> bytes:
    path = os.path.join(root, name)
    if not os.path.exists(path):
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(_MIRROR + name, path)
    with open(path, "rb") as f:
        return gzip.decompress(f.read())


def load_mnist(root: str | None = None):
    """Return (train_x, train_y, test_x, test_y) as numpy arrays. Images are
    float32 in [0, 1] with shape (N, 784); labels are int64 with shape (N,)."""
    if root is None:
        root = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(root, exist_ok=True)

    def images(key):
        raw = _fetch(_FILES[key], root)
        return (
            np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 784).astype(np.float32)
            / 255.0
        )

    def labels(key):
        raw = _fetch(_FILES[key], root)
        return np.frombuffer(raw, np.uint8, offset=8).astype(np.int64)

    return (
        images("train_images"),
        labels("train_labels"),
        images("test_images"),
        labels("test_labels"),
    )
