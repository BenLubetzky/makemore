# Makemore

Implementations of Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) series, rebuilt in TensorFlow and NumPy instead of PyTorch. Each part is implemented from scratch — no high-level Keras layers — mirroring how Karpathy builds components (linear, batchnorm, embedding, etc.) using basic tensor operations.

## Contents

| Notebook | Description |
|---|---|
| `makemore1.ipynb` | Bigram character-level language model |
| `makemore2.ipynb` | MLP language model (Bengio et al. style) |
| `makemore3.ipynb` | MLP with BatchNorm, activation/gradient diagnostics |
| `makemore4.ipynb` | Manual backpropagation through the full network graph |
| `makemore5_part1.ipynb` | Refactor into reusable, class-based layers (`Linear`, `BatchNorm1d`, `Tanh`, etc.) |
| `makemore5_part2.ipynb` | WaveNet-style hierarchical architecture using dilated causal structure |

`dataset.txt` is the training data (list of names) used across all notebooks.

## Highlights

The WaveNet implementation (`makemore5_part2.ipynb`) reached a validation loss of **1.963**, improving on Karpathy's reported **1.993** for the same architecture.

## Stack

- TensorFlow (low-level ops, `GradientTape`, manual layer classes)
- NumPy
