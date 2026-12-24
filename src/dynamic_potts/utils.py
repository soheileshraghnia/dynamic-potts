"""Shared utilities: RNG handling, numerically stable softmax, small helpers."""
from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np

from .exceptions import SeedError

RngLike = Union[int, np.random.Generator, Sequence[int], None]


def make_rng(seed: RngLike = None) -> np.random.Generator:
    """Return a ``numpy.random.Generator`` from a seed or existing generator.

    Parameters
    ----------
    seed : int, numpy.random.Generator, sequence of ints, or None
        Integer seed, an existing generator (returned unchanged), a seed
        sequence, or ``None`` for OS entropy.
    """
    if isinstance(seed, np.random.Generator):
        return seed
    try:
        return np.random.default_rng(seed)
    except Exception as exc:  # pragma: no cover - defensive
        raise SeedError(f"Could not construct a random generator from seed {seed!r}.") from exc


def logsumexp(logits: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """Numerically stable log-sum-exp along ``axis``."""
    arr = np.asarray(logits, dtype=float)
    amax = np.max(arr, axis=axis, keepdims=True)
    amax = np.where(np.isfinite(amax), amax, 0.0)
    out = np.log(np.sum(np.exp(arr - amax), axis=axis, keepdims=True)) + amax
    return out if keepdims else np.squeeze(out, axis=axis)


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along ``axis``."""
    arr = np.asarray(logits, dtype=float)
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def sample_categorical(rng: np.random.Generator, probabilities: np.ndarray) -> int:
    """Draw one index from a 1-D probability vector."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("sample_categorical expects a 1-D probability vector.")
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("Probabilities must be finite and nonnegative.")
    total = p.sum()
    if total <= 0:
        raise ValueError("Probabilities must sum to a positive value.")
    p = p / total
    # One uniform draw plus a cumulative search is substantially faster than
    # Generator.choice(..., p=...) inside long single-site simulations.
    u = float(rng.random())
    idx = int(np.searchsorted(np.cumsum(p), u, side="right"))
    return min(idx, p.size - 1)  # guard against round-off at the upper endpoint


def as_square_matrix(matrix, n: int, name: str, symmetric: bool = True) -> np.ndarray:
    """Validate and coerce an interaction matrix to a dense (n, n) float array."""
    arr = np.asarray(matrix, dtype=float)
    if arr.shape != (n, n):
        raise ValueError(f"{name} must have shape ({n}, {n}); got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    if symmetric and not np.allclose(arr, arr.T, atol=1e-12):
        raise ValueError(f"{name} must be symmetric; pass symmetric=False for directed models.")
    return arr.copy()


def validate_positive_int(value: int, name: str) -> int:
    """Validate a true positive integer without silently truncating floats."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer; got {value!r}.") from exc
    if not np.isfinite(numeric) or numeric != np.floor(numeric) or numeric < 1:
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")
    # Avoid accepting array-like values whose float conversion happened to work.
    if np.ndim(value) != 0:
        raise ValueError(f"{name} must be a scalar positive integer; got {value!r}.")
    return int(numeric)


def validate_nonnegative_int(value: int, name: str) -> int:
    """Validate a scalar nonnegative integer without silently truncating floats."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a nonnegative integer; got {value!r}.")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a nonnegative integer; got {value!r}.") from exc
    if not np.isfinite(numeric) or numeric != np.floor(numeric) or numeric < 0 or np.ndim(value) != 0:
        raise ValueError(f"{name} must be a nonnegative integer; got {value!r}.")
    return int(numeric)


def environment_report() -> dict:
    """Versions of the libraries dynamic_potts relies on (for reproducibility)."""
    import sys

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "matplotlib": __import__("matplotlib").__version__,
        "dynamic_potts": __import__("dynamic_potts").__version__,
    }
