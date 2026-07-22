# Examples

End-to-end demonstrations that run the *entire* computation — weights,
activations, gradients and optimizer state — in torch-dd's ~106-bit
double-double precision.

## `dd_adamw.py` — AdamW in double-double

`DDAdamW` is a drop-in-style AdamW whose moment estimates (`m`, `v`) and
parameter updates are all kept in DD. Because the running averages never round
to float64 between steps, small gradient contributions are not lost to
accumulation drift. It consumes the `DDTensor` gradients produced by
`loss.backward()`.

```python
from dd_adamw import DDAdamW
opt = DDAdamW(params, lr=1e-3, weight_decay=1e-2)   # params are DDTensor leaves
opt.zero_grad(); loss.backward(); opt.step()
```

The optimizer is verified in `tests/test_dd_adamw.py`: the update matches an
mpmath reference of the exact AdamW formula to ~2**-90, it accumulates moments
exactly where a float64 update would drift, and it minimizes a convex problem.

## `train_mnist.py` — MNIST classifier trained in double-double

A small MLP (784 → hidden → 10) trained with `DDAdamW`. MNIST is downloaded
once (no torchvision needed) and cached under `examples/data/`.

```bash
python examples/train_mnist.py                 # quick 10k-image subset, 3 epochs
python examples/train_mnist.py --full          # all 60k training images
python examples/train_mnist.py --device cpu --epochs 5 --hidden 256
```

Typical quick run (CUDA, 8k images, 3 epochs): test accuracy climbs from ~10%
to ~92% in a couple of seconds.

## `benchmark_mnist.py` — precision comparison

Trains the same MLP with the same initialization and minibatch order in
float64, float32, bfloat16, and double-double. Both the public `DDTensor`
optimizer (`dd`) and the faster low-level functional optimizer (`dd-native`)
are included. Parameters, activations, gradients, and optimizer state use the
selected precision. The script reports test accuracy and the mean
training-iteration time with its standard error (SEM), and writes the results
with environment metadata to `mnist_benchmark_results.csv`. Input conversion
and evaluation are outside the timed region.

```bash
python examples/benchmark_mnist.py
python examples/benchmark_mnist.py --device cuda --full --epochs 5
python examples/benchmark_mnist.py --precisions fp32 bf16 --runs 3
python examples/benchmark_mnist.py --precisions dd dd-native
```
