"""NumPy reference for the Pangu-Weather spatial LoRA residual."""

import numpy as np


def cosine_taper(axis, bounds, width):
    """Return zero outside the bounds with a half-cosine transition inside."""
    lower, upper = bounds
    if width <= 0 or upper <= lower:
        raise ValueError("taper width and bound span must be positive")
    coordinates = np.asarray(axis, dtype=np.float64)
    distance = np.minimum(coordinates - lower, upper - coordinates)
    fraction = np.clip(distance / width, 0, 1)
    return (0.5 * (1 - np.cos(np.pi * fraction))).astype(np.float32)


def pangu_masks(lon_bounds, lat_bounds, width=5):
    """Return the fine and coarse gates for standard north-to-south Pangu grids."""
    latitude = np.linspace(90, -90, 721)
    longitude = np.arange(1440) / 4
    gate = cosine_taper(latitude, lat_bounds, width)[:, None] * cosine_taper(
        longitude, lon_bounds, width
    )[None, :]
    fine = np.pad(gate, ((0, 3), (0, 0))).reshape(181, 4, 360, 4).mean(axis=(1, 3))
    coarse = np.pad(fine, ((0, 1), (0, 0))).reshape(91, 2, 180, 2).mean(axis=(1, 3))
    return fine, coarse


def token_gate(horizontal_mask, levels=8):
    """Tile the horizontal gate in vertical-level, latitude, longitude order."""
    mask = np.asarray(horizontal_mask)
    if mask.ndim != 2 or levels < 1:
        raise ValueError("expected a two-dimensional mask and a positive level count")
    return np.tile(mask.ravel(), levels)


def gated_linear(x, weight, a, b, gate, alpha, bias=None):
    """Evaluate the frozen linear layer and its gated residual on global tokens.

    The arrays x, weight, a and b have shapes [..., tokens, in], [out, in],
    [rank, in] and [out, rank]. The gate has one value per token.
    """
    gate = np.asarray(gate)
    if gate.shape != (x.shape[-2],) or not np.all((gate >= 0) & (gate <= 1)):
        raise ValueError("expected a gate in [0, 1] with one value per token")
    base = x @ weight.T
    if bias is not None:
        base += bias
    return base + (gate[:, None] * (alpha / a.shape[0])) * ((x @ a.T) @ b.T)
