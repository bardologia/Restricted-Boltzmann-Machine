"""Utility functions — data generation, noise, and metrics for Boltzmann Machines."""

from __future__ import annotations
import numpy as np
from typing import Tuple


def load_digits_binary(digits=None, threshold: float = 8.0,
                       seed: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Load the UCI handwritten digits (8×8) and binarise them.

    Parameters
    ----------
    digits : list of int, optional
        Which digit classes to include (default: all 0–9).
    threshold : float
        Pixel intensity threshold for binarisation (pixel range 0–16).
    seed : int, optional
        If given, shuffle the dataset deterministically.

    Returns
    -------
    X : (N, 64) float array   — binary digit images
    y : (N,)   int array      — class labels
    """
    from sklearn.datasets import load_digits as _load
    bunch = _load()
    X, y = bunch.data, bunch.target

    if digits is not None:
        mask = np.isin(y, digits)
        X, y = X[mask], y[mask]

    X_bin = (X >= threshold).astype(float)

    if seed is not None:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(X_bin))
        X_bin, y = X_bin[perm], y[perm]

    return X_bin, y


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid function."""
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-x)),
        np.exp(x) / (1.0 + np.exp(x)),
    )


def generate_binary_data(n_samples: int, n_features: int,
                         seed: int | None = None) -> np.ndarray:
    """Generate random binary data in {0, 1}^n_features."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=(n_samples, n_features)).astype(float)


def make_bars_and_stripes(size: int = 4, seed: int | None = None) -> np.ndarray:
    """Generate the full Bars-and-Stripes (BAS) dataset for a size×size grid.

    Each pattern is either a set of complete horizontal bars or complete
    vertical stripes. There are 2^size horizontal + 2^size vertical patterns
    (minus 2 duplicates: all-0 and all-1), giving 2^{size+1} - 2 unique patterns.
    """
    rng = np.random.default_rng(seed)
    patterns = set()

    # Horizontal bars: each row is all-0 or all-1
    for bits in range(2 ** size):
        grid = np.zeros((size, size))
        for row in range(size):
            if (bits >> row) & 1:
                grid[row, :] = 1.0
        patterns.add(tuple(grid.flatten()))

    # Vertical stripes: each column is all-0 or all-1
    for bits in range(2 ** size):
        grid = np.zeros((size, size))
        for col in range(size):
            if (bits >> col) & 1:
                grid[:, col] = 1.0
        patterns.add(tuple(grid.flatten()))

    return np.array(sorted(patterns))


def make_letter_patterns(binary: bool = True) -> dict[str, np.ndarray]:
    """Hand-crafted 5×5 letter bitmaps.

    If binary=True, values are {0, 1}; if False, bipolar {-1, +1}.
    """
    letters = {
        "A": [0,1,1,1,0, 1,0,0,0,1, 1,1,1,1,1, 1,0,0,0,1, 1,0,0,0,1],
        "B": [1,1,1,1,0, 1,0,0,0,1, 1,1,1,1,0, 1,0,0,0,1, 1,1,1,1,0],
        "C": [1,1,1,1,1, 1,0,0,0,0, 1,0,0,0,0, 1,0,0,0,0, 1,1,1,1,1],
        "H": [1,0,0,0,1, 1,0,0,0,1, 1,1,1,1,1, 1,0,0,0,1, 1,0,0,0,1],
        "L": [1,0,0,0,0, 1,0,0,0,0, 1,0,0,0,0, 1,0,0,0,0, 1,1,1,1,1],
        "T": [1,1,1,1,1, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0],
        "X": [1,0,0,0,1, 0,1,0,1,0, 0,0,1,0,0, 0,1,0,1,0, 1,0,0,0,1],
        "O": [0,1,1,1,0, 1,0,0,0,1, 1,0,0,0,1, 1,0,0,0,1, 0,1,1,1,0],
    }
    result = {}
    for k, v in letters.items():
        arr = np.array(v, dtype=float)
        if not binary:
            arr = 2.0 * arr - 1.0  # map {0,1} -> {-1,+1}
        result[k] = arr
    return result


def make_mnist_subset(n_samples: int = 500, digits: list | None = None,
                      size: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Load a downsampled MNIST-like digit dataset.

    Since we may not have sklearn, generate simple digit-like patterns
    using procedural templates.
    """
    if digits is None:
        digits = [0, 1, 2, 3, 4]

    rng = np.random.default_rng(42)
    templates = _make_digit_templates(size)

    data = []
    labels = []
    per_digit = n_samples // len(digits)

    for d in digits:
        if d not in templates:
            continue
        template = templates[d]
        for _ in range(per_digit):
            noisy = add_noise(template, noise_level=0.15, rng=rng)
            data.append(noisy)
            labels.append(d)

    return np.array(data), np.array(labels)


def _make_digit_templates(size: int = 8) -> dict[int, np.ndarray]:
    """Create simple digit templates on a size×size grid."""
    templates = {}
    g = np.zeros((size, size))

    # Digit 0: border rectangle
    g0 = np.zeros((size, size))
    g0[0, :] = 1; g0[-1, :] = 1; g0[:, 0] = 1; g0[:, -1] = 1
    templates[0] = g0.flatten()

    # Digit 1: vertical bar in center
    g1 = np.zeros((size, size))
    g1[:, size // 2] = 1
    templates[1] = g1.flatten()

    # Digit 2: top bar, right bar, middle bar, left bar, bottom bar
    g2 = np.zeros((size, size))
    g2[0, :] = 1; g2[:size // 2, -1] = 1; g2[size // 2, :] = 1
    g2[size // 2:, 0] = 1; g2[-1, :] = 1
    templates[2] = g2.flatten()

    # Digit 3: three horizontal bars + right side
    g3 = np.zeros((size, size))
    g3[0, :] = 1; g3[size // 2, :] = 1; g3[-1, :] = 1; g3[:, -1] = 1
    templates[3] = g3.flatten()

    # Digit 4: left top + middle bar + right full
    g4 = np.zeros((size, size))
    g4[:size // 2 + 1, 0] = 1; g4[size // 2, :] = 1; g4[:, -1] = 1
    templates[4] = g4.flatten()

    return templates


def add_noise(pattern: np.ndarray, noise_level: float = 0.1,
              rng: np.random.Generator | None = None) -> np.ndarray:
    """Flip a fraction of bits in a binary {0,1} pattern."""
    if rng is None:
        rng = np.random.default_rng()
    noisy = pattern.copy()
    n_flip = int(round(noise_level * len(pattern)))
    idx = rng.choice(len(pattern), size=n_flip, replace=False)
    noisy[idx] = 1.0 - noisy[idx]
    return noisy


def hamming_distance(a: np.ndarray, b: np.ndarray) -> int:
    """Number of differing positions between two binary vectors."""
    return int(np.sum(a != b))


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised overlap in [0, 1] for binary vectors."""
    return float(1.0 - np.mean(np.abs(a - b)))


def binary_to_bipolar(x: np.ndarray) -> np.ndarray:
    """Convert {0, 1} → {-1, +1}."""
    return 2.0 * x - 1.0


def bipolar_to_binary(x: np.ndarray) -> np.ndarray:
    """Convert {-1, +1} → {0, 1}."""
    return (x + 1.0) / 2.0


def pattern_to_grid(pattern: np.ndarray,
                    shape: Tuple[int, int] | None = None) -> np.ndarray:
    """Reshape flat pattern to 2-D grid for display."""
    if shape is None:
        side = int(np.sqrt(len(pattern)))
        if side * side != len(pattern):
            raise ValueError("Pattern length is not a perfect square; provide shape.")
        shape = (side, side)
    return pattern.reshape(shape)
