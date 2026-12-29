"""Stack center bursts from a long interferogram record.

A bulk record is one continuous trace. Each interferogram is a short center
burst followed by a long tail. This module finds those bursts, keeps a window
of a chosen width around each one, and folds that window into colored blocks.

The same grid is a 2D image (one burst per row) and a 3D waterfall. In the
model, X is the burst index, Y is the block average in volts, and Z runs
along the window from the first sample to the last.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

from src.ldfilter import FLOAT, to_float64

# A colored block count past this, times the burst count, is too large to keep.
MAX_CELLS = 32_000_000
MAX_WIDTH = 4_000_000
MAX_BLOCKS = 4096
# Live view and glTF stay responsive past this many vertices (baseline + crest).
MAX_VIEW_CELLS = 50_000
MAX_EXPORT_VERTICES = 1_200_000

# Coarse envelope bin. Narrow enough that a center burst occupies one bin.
_BIN = 64
_CHUNK = 1_048_576


class BurstError(ValueError):
    """The record cannot be stacked with these settings."""


@dataclass
class BurstStack:
    """Bucketed center bursts. ``image[row, col]`` is one colored block, in volts."""

    centers: np.ndarray
    image: np.ndarray
    width: int
    bucket: int
    blocks: int
    period_samples: int | None
    color_limit: float


def snap_stack_shape(
    width: int,
    bucket: int,
    blocks: int,
    edited: str,
) -> tuple[int, int, int]:
    """Keep ``width == blocks * bucket`` after one of the three fields changes.

    Editing the width keeps the bucket and changes the block count. Editing
    the bucket or the block count keeps the other one and changes the width.
    """
    bucket = max(1, int(bucket))
    blocks = max(1, int(blocks))
    width = max(1, int(width))
    if edited == "width":
        blocks = max(1, min(MAX_BLOCKS, width // bucket))
    else:
        blocks = min(MAX_BLOCKS, blocks)
    width = blocks * bucket
    if width > MAX_WIDTH:
        blocks = max(1, min(blocks, MAX_WIDTH // bucket))
        width = blocks * bucket
    return int(width), int(bucket), int(blocks)


def stack_center_bursts(
    samples: np.ndarray,
    *,
    width: int,
    bucket: int,
    blocks: int,
    state=None,
    stage=None,
) -> BurstStack:
    """Find center bursts and average each window into ``blocks`` buckets.

    ``samples`` is one trace, float or binary128. ``width`` must equal
    ``bucket * blocks``. Windows that would run off either end are dropped.
    """
    width = int(width)
    bucket = int(bucket)
    blocks = int(blocks)
    if width < 1 or bucket < 1 or blocks < 1:
        raise BurstError("Width, bucket, and colored blocks must be positive.")
    if width != bucket * blocks:
        raise BurstError(
            "The center-burst width has to equal the bucket size times "
            "the number of colored blocks."
        )
    if width > MAX_WIDTH or blocks > MAX_BLOCKS:
        raise BurstError(
            f"Use at most {MAX_BLOCKS:,} colored blocks and a window of "
            f"{MAX_WIDTH:,} samples."
        )
    samples = np.asarray(samples)
    if samples.ndim != 1:
        samples = np.reshape(samples, -1)
    n = int(samples.shape[0])
    if n < 1:
        raise BurstError("The record is empty.")
    if width > n:
        raise BurstError("The center-burst window is longer than the record.")

    if stage is not None:
        stage("Finding center bursts")
    centers, period = find_center_bursts(samples, width=width, state=state)
    _check_cancelled(state)
    if int(centers.size) * blocks > MAX_CELLS:
        raise BurstError(
            f"Found {int(centers.size):,} center bursts. At {blocks:,} colored "
            "blocks the image is too large. Use fewer colored blocks."
        )
    if stage is not None:
        stage("Stacking center bursts")
    rows = np.empty((int(centers.size), blocks), dtype=np.float64)
    half = width // 2
    total = n + int(centers.size)
    if state is not None:
        state.total = total
        state.done.value = n
    for i, center in enumerate(centers.tolist()):
        _check_cancelled(state)
        start = int(center) - half
        chunk = samples[start:start + width]
        if chunk.dtype == FLOAT:
            values = to_float64(chunk)
        else:
            values = np.asarray(chunk, dtype=np.float64)
        rows[i] = values.reshape(blocks, bucket).mean(axis=1)
        if state is not None:
            state.done.value = n + i + 1
    limit = _color_limit(rows)
    return BurstStack(
        centers=np.ascontiguousarray(centers, dtype=np.int64),
        image=rows,
        width=width,
        bucket=bucket,
        blocks=blocks,
        period_samples=period,
        color_limit=limit,
    )


def find_center_bursts(
    samples: np.ndarray,
    *,
    width: int,
    state=None,
) -> tuple[np.ndarray, int | None]:
    """Return center-burst sample indices and the spacing, in samples.

    The search uses a coarse max-abs envelope so a narrow burst is not lost
    in the tail, then recenters each hit on a short Hilbert envelope.
    """
    samples = np.asarray(samples)
    n = int(samples.shape[0])
    width = int(width)
    env, bin_size = _envelope_bins(samples, state)
    if env.size < 8:
        raise BurstError("The record is too short to find a center burst.")
    med = float(np.median(env))
    peak = float(np.max(env))
    if not np.isfinite(peak) or peak <= med * 1.02 + 1e-15:
        raise BurstError("No center burst stood out of this record.")
    # A fraction of the global peak would drop quieter bursts in the same
    # record. Keep a hit when it stands above the tail between bursts.
    period_bins = _fundamental_period_bins(env)
    if period_bins is not None and period_bins >= 4:
        peaks = _walk_period(env, period_bins, med)
    else:
        min_dist = max(1, int(np.ceil(width / float(bin_size))))
        threshold = med + 0.35 * (peak - med)
        peaks = _suppress_peaks(env, min_dist, threshold)
    if not peaks:
        raise BurstError("No center burst stood out of this record.")
    period_samples = None if period_bins is None else int(period_bins) * int(bin_size)
    half = 4096
    if period_samples:
        half = int(np.clip(period_samples // 20, 1024, 8192))
    refined = []
    for peak in peaks:
        _check_cancelled(state)
        approx = int(peak) * int(bin_size) + int(bin_size) // 2
        approx = min(max(0, approx), n - 1)
        refined.append(_refine_center(samples, approx, half, state))
    centers = _separate_centers(samples, refined, period_samples)
    half_w = width // 2
    kept = [
        int(c)
        for c in centers
        if half_w <= int(c) and int(c) - half_w + width <= n
    ]
    if not kept:
        raise BurstError(
            "The center-burst window does not fit around the peaks in this "
            "record. Use a shorter width."
        )
    out = np.asarray(kept, dtype=np.int64)
    if out.size >= 3:
        period_samples = int(np.median(np.diff(out)))
    return out, period_samples


def scene_axes(
    image: np.ndarray,
    color_limit: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Model coordinates for one row per center burst.

    X stacks the bursts across ``[-1.1, 1.1]``. Z runs along the window from
    ``-1`` to ``+1``. Y is the block average divided by ``color_limit``,
    scaled so a full-scale block is 0.55 units tall.
    """
    grid = np.asarray(image, dtype=np.float64)
    if grid.ndim != 2 or grid.shape[0] < 1 or grid.shape[1] < 1:
        raise BurstError("The center-burst image is empty.")
    n, m = grid.shape
    if n == 1:
        x = np.zeros(1, dtype=np.float64)
    else:
        x = np.linspace(-1.1, 1.1, n)
    z = np.linspace(-1.0, 1.0, m)
    limit = float(color_limit) if float(color_limit) > 0 else 1.0
    y = grid / limit * 0.55
    return x, z, y


def sample_colors(values: np.ndarray, color_limit: float) -> np.ndarray:
    """RGB bytes. Negative volts are blue, zero is dark, positive is amber."""
    limit = float(color_limit) if float(color_limit) > 0 else 1.0
    tone = np.clip(np.asarray(values, dtype=np.float64) / limit, -1.0, 1.0)
    amount = np.abs(tone)[..., None]
    dark = np.array([28.0, 30.0, 36.0])
    blue = np.array([70.0, 150.0, 255.0])
    amber = np.array([255.0, 176.0, 46.0])
    neg = tone < 0.0
    rgb = np.where(
        neg[..., None],
        dark + (blue - dark) * amount,
        dark + (amber - dark) * amount,
    )
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def colormap_rgba(steps: int = 256) -> list[list[int]]:
    """Continuous colormap matching :func:`sample_colors`, blue through amber."""
    tone = np.linspace(-1.0, 1.0, int(steps))
    rgb = sample_colors(tone, 1.0)
    return [[int(r), int(g), int(b), 255] for r, g, b in rgb]


def pool_image(image: np.ndarray, max_cells: int) -> tuple[np.ndarray, bool]:
    """Average neighboring cells until the grid has at most ``max_cells``.

    Columns shrink first, so each burst stays its own row for as long as
    possible. Returns the grid and whether any averaging happened.
    """
    grid = np.asarray(image, dtype=np.float64)
    n, m = int(grid.shape[0]), int(grid.shape[1])
    rows, cols = _budget_shape(n, m, int(max_cells))
    if rows == n and cols == m:
        return grid, False
    return _pool_mean(grid, rows, cols), True


def write_glb(
    path: str | Path,
    stack: BurstStack,
    sample_rate_hz: float,
) -> tuple[Path, int, bool]:
    """Write the waterfall as a binary glTF file.

    Returns ``(path, vertex_count, reduced)``. A very large stack is averaged
    down so the file stays a mesh a viewer can open. Vertex colors use the
    same blue–amber scale as the image. The material is unlit, so a viewer
    does not shade those colors.
    """
    grid, reduced = pool_image(stack.image, MAX_EXPORT_VERTICES // 2)
    positions, colors, indices = _mesh(grid, stack.color_limit)
    extras = {
        "phazer": {
            "width_samples": int(stack.width),
            "bucket_samples": int(stack.bucket),
            "colored_blocks": int(stack.blocks),
            "bursts": int(stack.image.shape[0]),
            "drawn_bursts": int(grid.shape[0]),
            "drawn_blocks": int(grid.shape[1]),
            "period_samples": stack.period_samples,
            "sample_rate_hz": float(sample_rate_hz),
            "color_limit_volts": float(stack.color_limit),
            "reduced": bool(reduced),
            "axes": {
                "X": "center-burst index, first to last, from -1.1 to 1.1",
                "Y": "block average in volts, divided by color_limit_volts, times 0.55",
                "Z": "position in the window, -1 at the first sample and +1 at the last",
            },
        }
    }
    if int(stack.centers.size) <= 20_000:
        extras["phazer"]["centers"] = [int(c) for c in stack.centers.tolist()]
    blob = positions.tobytes() + colors.tobytes() + indices.tobytes()
    n_pos = int(positions.shape[0])
    n_idx = int(indices.size)
    pos_bytes = int(positions.nbytes)
    col_bytes = int(colors.nbytes)
    gltf = {
        "asset": {"version": "2.0", "generator": "Phazer"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "center bursts", "mesh": 0, "extras": extras}],
        "materials": [
            {
                "name": "center burst",
                "doubleSided": True,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
                "extensions": {"KHR_materials_unlit": {}},
            }
        ],
        "meshes": [
            {
                "name": "center bursts",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "COLOR_0": 1},
                        "indices": 2,
                        "mode": 4,
                        "material": 0,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": pos_bytes, "target": 34962},
            {
                "buffer": 0,
                "byteOffset": pos_bytes,
                "byteLength": col_bytes,
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": pos_bytes + col_bytes,
                "byteLength": int(indices.nbytes),
                "target": 34963,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": n_pos,
                "type": "VEC3",
                "min": [float(v) for v in positions.min(axis=0)],
                "max": [float(v) for v in positions.max(axis=0)],
            },
            {
                "bufferView": 1,
                "componentType": 5121,
                "count": n_pos,
                "type": "VEC4",
                "normalized": True,
            },
            {
                "bufferView": 2,
                "componentType": 5125,
                "count": n_idx,
                "type": "SCALAR",
            },
        ],
    }
    dest = Path(path)
    dest.write_bytes(_pack_glb(gltf, blob))
    return dest, n_pos, reduced


def _mesh(
    image: np.ndarray,
    color_limit: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangle strip of each burst: baseline at Y = 0 up to the block value."""
    grid = np.asarray(image, dtype=np.float64)
    # One colored block is still a slice: give it a little depth.
    thin = grid.shape[1] == 1
    if thin:
        grid = np.repeat(grid, 2, axis=1)
    x, z, y = scene_axes(grid, color_limit)
    if thin:
        z = np.array([-0.05, 0.05])
    n, m = y.shape
    crest_colors = sample_colors(grid, color_limit)
    positions = np.empty((n * 2 * m, 3), dtype=np.float32)
    colors = np.empty((n * 2 * m, 4), dtype=np.uint8)
    indices = np.empty(((m - 1) * 2 * n, 3), dtype=np.uint32)
    z32 = z.astype(np.float32)
    for i in range(n):
        base = i * 2 * m
        crest = base + m
        positions[base:crest, 0] = x[i]
        positions[base:crest, 1] = 0.0
        positions[base:crest, 2] = z32
        positions[crest:crest + m, 0] = x[i]
        positions[crest:crest + m, 1] = y[i]
        positions[crest:crest + m, 2] = z32
        colors[base:crest, :3] = (crest_colors[i].astype(np.uint16) * 35 // 100).astype(
            np.uint8
        )
        colors[base:crest, 3] = 255
        colors[crest:crest + m, :3] = crest_colors[i]
        colors[crest:crest + m, 3] = 255
        t0 = i * (m - 1) * 2
        j = np.arange(m - 1, dtype=np.uint32)
        indices[t0:t0 + (m - 1), 0] = base + j
        indices[t0:t0 + (m - 1), 1] = crest + j
        indices[t0:t0 + (m - 1), 2] = crest + j + 1
        indices[t0 + (m - 1):t0 + 2 * (m - 1), 0] = base + j
        indices[t0 + (m - 1):t0 + 2 * (m - 1), 1] = crest + j + 1
        indices[t0 + (m - 1):t0 + 2 * (m - 1), 2] = base + j + 1
    return positions, colors, indices


def _color_limit(image: np.ndarray) -> float:
    peak = float(np.percentile(np.abs(image), 99.5))
    if not np.isfinite(peak) or peak <= 0.0:
        peak = float(np.max(np.abs(image)))
    if not np.isfinite(peak) or peak <= 0.0:
        return 1.0
    return peak


def _budget_shape(rows: int, cols: int, max_cells: int) -> tuple[int, int]:
    if rows * cols <= max_cells or max_cells < 1:
        return max(1, rows), max(1, cols)
    # Shrink columns first so each burst stays its own row.
    out_rows = rows
    out_cols = max(1, min(cols, max_cells // max(out_rows, 1)))
    if out_rows * out_cols > max_cells:
        out_rows = max(1, min(rows, max_cells // max(out_cols, 1)))
    while out_rows * out_cols > max_cells and out_cols > 1:
        out_cols -= 1
    while out_rows * out_cols > max_cells and out_rows > 1:
        out_rows -= 1
    return out_rows, out_cols


def _pool_mean(image: np.ndarray, rows: int, cols: int) -> np.ndarray:
    n, m = image.shape
    r_edges = _edges(n, rows)
    c_edges = _edges(m, cols)
    out = np.empty((r_edges.size - 1, c_edges.size - 1), dtype=np.float64)
    for i in range(out.shape[0]):
        block_rows = image[r_edges[i]:r_edges[i + 1]]
        for j in range(out.shape[1]):
            block = block_rows[:, c_edges[j]:c_edges[j + 1]]
            out[i, j] = float(block.mean()) if block.size else 0.0
    return out


def _edges(n: int, parts: int) -> np.ndarray:
    parts = max(1, min(int(parts), int(n)))
    edges = np.rint(np.linspace(0, n, parts + 1)).astype(int)
    edges[0] = 0
    edges[-1] = n
    for i in range(1, edges.size):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1
    if edges[-1] > n:
        edges[-1] = n
        for i in range(edges.size - 2, 0, -1):
            if edges[i] >= edges[i + 1]:
                edges[i] = edges[i + 1] - 1
    return edges


def _check_cancelled(state) -> None:
    if state is not None:
        state.throw_if_cancelled()


def _envelope_bins(samples: np.ndarray, state) -> tuple[np.ndarray, int]:
    """Max of ``abs`` in bins. A short burst survives; the tail does not fill the bin."""
    n = int(samples.shape[0])
    bin_size = _BIN if n >= _BIN * 128 else max(1, n // 256)
    usable = n - (n % bin_size)
    if usable <= 0:
        return np.zeros(0, dtype=np.float64), bin_size
    out = np.empty(usable // bin_size, dtype=np.float64)
    chunk = _CHUNK
    if chunk % bin_size:
        chunk += bin_size - (chunk % bin_size)
    if state is not None:
        state.total = max(1, usable)
        state.done.value = 0
    quad = samples.dtype == FLOAT
    for start in range(0, usable, chunk):
        _check_cancelled(state)
        stop = min(usable, start + chunk)
        piece = samples[start:stop]
        if quad:
            values = np.abs(to_float64(piece))
        else:
            values = np.abs(np.asarray(piece, dtype=np.float64))
        out[start // bin_size:stop // bin_size] = values.reshape(-1, bin_size).max(axis=1)
        if state is not None:
            state.done.value = stop
    return out, bin_size


def _fundamental_period_bins(env: np.ndarray) -> int | None:
    """Bin lag of the burst spacing.

    The strongest autocorrelation lag is often a multiple of the spacing, so
    the smaller divisors are checked and the shortest strong one is kept.
    """
    if env.size < 32:
        return None
    factor = max(1, int(np.ceil(env.size / 32768)))
    n = (env.size // factor) * factor
    if n < factor * 16:
        return None
    pooled = env[:n].reshape(-1, factor).max(axis=1).astype(np.float64)
    pooled -= float(np.median(pooled))
    spectrum = np.fft.rfft(pooled)
    corr = np.fft.irfft(spectrum * np.conj(spectrum), n=pooled.size).real
    energy = float(corr[0])
    if energy <= 0.0:
        return None
    lo = 4
    hi = max(lo + 2, pooled.size // 3)
    if hi <= lo:
        return None
    best = lo + int(np.argmax(corr[lo:hi]))
    best_value = float(corr[best])
    if best_value < 0.08 * energy:
        return None
    chosen = best
    for divisor in range(2, 16):
        lag = int(round(best / divisor))
        if lag < lo:
            break
        half = max(1, lag // 25)
        a = max(lo, lag - half)
        b = min(hi, lag + half + 1)
        if b <= a:
            continue
        local = a + int(np.argmax(corr[a:b]))
        if float(corr[local]) < 0.28 * best_value:
            continue
        left = float(corr[local - 1]) if local > 0 else -np.inf
        right = float(corr[local + 1]) if local + 1 < corr.size else -np.inf
        if float(corr[local]) + 1e-9 < left or float(corr[local]) + 1e-9 < right:
            continue
        chosen = local
    return int(chosen * factor)


def _walk_period(env: np.ndarray, period_bins: int, median: float) -> list[int]:
    """One peak per period, walking both ways from the strongest bin."""
    period_bins = max(2, int(period_bins))
    origin = _climb(env, int(np.argmax(env)))
    found = [origin]
    slack = max(1, period_bins // 6)
    for direction in (1, -1):
        cursor = origin
        misses = 0
        while True:
            nxt = cursor + direction * period_bins
            lo = max(1, int(nxt - slack))
            hi = min(env.size - 1, int(nxt + slack + 1))
            if hi <= lo:
                break
            hit = _climb(env, lo + int(np.argmax(env[lo:hi])))
            if not _prominent(env, hit, period_bins, median):
                misses += 1
                if misses > 1:
                    break
                cursor = cursor + direction * period_bins
                continue
            misses = 0
            found.append(int(hit))
            cursor = int(hit)
    return sorted(set(found))


def _climb(env: np.ndarray, index: int) -> int:
    """Walk uphill so a window edge does not stop short of the burst."""
    index = int(index)
    while index + 1 < env.size and env[index + 1] > env[index]:
        index += 1
    while index - 1 >= 0 and env[index - 1] > env[index]:
        index -= 1
    return index


def _prominent(env: np.ndarray, index: int, period_bins: int, median: float) -> bool:
    """True when this bin stands above the tail halfway to the next burst."""
    value = float(env[index])
    if value <= float(median) * 1.5 + 1e-15:
        return False
    half = max(1, int(period_bins) // 2)
    left = float(env[max(0, index - half)])
    right = float(env[min(env.size - 1, index + half)])
    shoulder = max(float(median), left, right)
    return value >= shoulder * 1.7


def _suppress_peaks(env: np.ndarray, min_dist: int, threshold: float) -> list[int]:
    middle = env[1:-1]
    hits = np.flatnonzero(
        (middle >= env[:-2]) & (middle >= env[2:]) & (middle >= threshold)
    ) + 1
    if hits.size == 0:
        return [int(np.argmax(env))] if float(env.max()) >= threshold else []
    order = hits[np.argsort(env[hits])[::-1]]
    taken = np.zeros(env.size, dtype=np.uint8)
    keep = []
    span = max(1, int(min_dist))
    for hit in order.tolist():
        lo = max(0, hit - span)
        hi = min(env.size, hit + span + 1)
        if taken[lo:hi].any():
            continue
        taken[lo:hi] = 1
        keep.append(int(hit))
    keep.sort()
    return keep


def _refine_center(samples: np.ndarray, approx: int, half: int, state) -> int:
    """Sample index of the smoothed Hilbert envelope near ``approx``."""
    _check_cancelled(state)
    n = int(samples.shape[0])
    half = max(8, int(half))
    a = max(0, int(approx) - half)
    b = min(n, int(approx) + half)
    piece = samples[a:b]
    if piece.dtype == FLOAT:
        segment = to_float64(piece)
    else:
        segment = np.asarray(piece, dtype=np.float64)
    if segment.size < 8:
        return a + int(np.argmax(np.abs(segment))) if segment.size else int(approx)
    envelope = np.abs(hilbert(segment))
    kernel = 15 if segment.size > 40 else 0
    if kernel:
        envelope = np.convolve(envelope, np.ones(kernel) / kernel, mode="same")
    return a + int(np.argmax(envelope))


def _separate_centers(
    samples: np.ndarray,
    centers: list[int],
    period_samples: int | None,
) -> list[int]:
    if not centers:
        return []
    ordered = sorted(int(c) for c in centers)
    if not period_samples or period_samples < 4:
        return ordered
    gap = int(0.45 * int(period_samples))
    kept = [ordered[0]]
    for center in ordered[1:]:
        if center - kept[-1] >= gap:
            kept.append(center)
            continue
        if _abs_at(samples, center) > _abs_at(samples, kept[-1]):
            kept[-1] = center
    return kept


def _abs_at(samples: np.ndarray, index: int) -> float:
    piece = samples[int(index):int(index) + 1]
    if piece.dtype == FLOAT:
        return abs(float(to_float64(piece)[0]))
    return abs(float(piece[0]))


def _pack_glb(gltf: dict, blob: bytes) -> bytes:
    text = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    text += b" " * ((4 - len(text) % 4) % 4)
    payload = blob + b"\x00" * ((4 - len(blob) % 4) % 4)
    total = 12 + 8 + len(text) + 8 + len(payload)
    header = struct.pack("<III", 0x46546C67, 2, total)
    json_chunk = struct.pack("<I", len(text)) + b"JSON" + text
    bin_chunk = struct.pack("<I", len(payload)) + b"BIN\x00" + payload
    return header + json_chunk + bin_chunk
