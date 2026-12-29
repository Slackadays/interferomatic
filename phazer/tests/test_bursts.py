"""Center-burst stacking: detection, buckets, and the glTF mesh."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from src.bursts import (
    BurstError,
    pool_image,
    sample_colors,
    scene_axes,
    snap_stack_shape,
    stack_center_bursts,
    write_glb,
)
from src.ldfilter import Cancelled, RunState


def _interferograms(period: int, count: int, sigma: float, scale: float = 1.0):
    """A trace of ``count`` center bursts, spaced by ``period`` samples."""
    n = period * count
    sample = np.arange(n, dtype=np.float64)
    # A quiet tail, so the record is not only the bursts.
    trace = 0.02 * np.sin(sample / 11.0)
    centers = []
    for i in range(count):
        center = period // 2 + i * period
        centers.append(center)
        offset = (sample - center) / sigma
        carrier = np.cos(0.85 * (sample - center))
        height = scale * (3.0 if i % 4 == 0 else 1.0)
        trace += height * np.exp(-0.5 * offset * offset) * carrier
    return trace, np.asarray(centers, dtype=np.int64)


def test_snap_keeps_width_equal_to_bucket_times_blocks():
    width, bucket, blocks = snap_stack_shape(1000, 8, 10, "width")
    assert width == bucket * blocks
    assert bucket == 8
    assert blocks == 125
    width, bucket, blocks = snap_stack_shape(80, 8, 10, "blocks")
    assert (width, bucket, blocks) == (80, 8, 10)
    width, bucket, blocks = snap_stack_shape(80, 5, 10, "bucket")
    assert (width, bucket, blocks) == (50, 5, 10)


def test_snap_caps_the_window():
    width, bucket, blocks = snap_stack_shape(10_000_000, 1000, 10, "blocks")
    assert width == bucket * blocks
    assert width <= 4_000_000
    assert blocks <= 4096


def test_stack_finds_each_center_burst_and_buckets_the_middle():
    period = 5000
    trace, truth = _interferograms(period, 8, sigma=18.0)
    stack = stack_center_bursts(trace, width=320, bucket=8, blocks=40)
    assert stack.image.shape == (8, 40)
    assert stack.width == 320
    assert stack.period_samples == pytest.approx(period, abs=30)
    assert stack.centers.shape == truth.shape
    assert np.max(np.abs(stack.centers - truth)) < 20
    # The burst sits in the middle of the window, so the middle blocks are louder.
    middle = np.mean(np.abs(stack.image[:, 18:22]))
    edge = np.mean(np.abs(stack.image[:, :2]))
    assert middle > edge * 5
    assert stack.color_limit > 0


def test_period_stays_on_the_spacing_when_every_fourth_burst_is_taller():
    # The autocorrelation peak can land on four spacings. The stack should
    # still keep one row per burst.
    trace, truth = _interferograms(4000, 16, sigma=16.0)
    stack = stack_center_bursts(trace, width=256, bucket=8, blocks=32)
    assert stack.centers.size == truth.size
    assert np.max(np.abs(stack.centers - truth)) < 25
    assert stack.period_samples == pytest.approx(4000, abs=40)


def test_windows_that_hang_off_the_record_are_dropped():
    trace = np.zeros(800, dtype=np.float64)
    pulse = np.exp(-0.5 * ((np.arange(80) - 40) / 6.0) ** 2)
    trace[10:90] += pulse
    trace[700:780] += pulse
    with pytest.raises(BurstError, match="does not fit"):
        stack_center_bursts(trace, width=400, bucket=8, blocks=50)


def test_a_flat_record_has_no_center_burst():
    with pytest.raises(BurstError, match="stood out"):
        stack_center_bursts(np.zeros(4000), width=64, bucket=8, blocks=8)


def test_width_must_match_the_colored_blocks():
    with pytest.raises(BurstError, match="colored blocks"):
        stack_center_bursts(np.zeros(1000), width=30, bucket=8, blocks=8)


def test_cancel_stops_the_scan():
    state = RunState()
    state.cancel.value = 1
    with pytest.raises(Cancelled):
        stack_center_bursts(
            np.zeros(20_000),
            width=32,
            bucket=4,
            blocks=8,
            state=state,
        )


def test_pool_averages_blocks_without_dropping_a_burst():
    image = np.arange(16, dtype=np.float64).reshape(4, 4)
    pooled, reduced = pool_image(image, max_cells=4)
    assert reduced
    assert pooled.shape[0] == 4
    assert pooled.shape[1] < 4
    full, reduced = pool_image(image, max_cells=100)
    assert reduced is False
    np.testing.assert_array_equal(full, image)


def test_colors_diverge_around_zero():
    rgb = sample_colors(np.array([-1.0, 0.0, 1.0]), 1.0)
    assert rgb[0, 2] > rgb[0, 0]
    assert rgb[2, 0] > rgb[2, 2]
    assert int(rgb[1].max()) < 80


def test_scene_stacks_bursts_on_x_and_the_window_on_z():
    image = np.array([[0.0, 1.0], [0.0, -1.0], [0.2, 0.2]])
    x, z, y = scene_axes(image, color_limit=1.0)
    assert x.tolist() == pytest.approx([-1.1, 0.0, 1.1])
    assert z[0] == pytest.approx(-1.0)
    assert z[-1] == pytest.approx(1.0)
    assert y[0, 1] == pytest.approx(0.55)
    assert y[1, 1] == pytest.approx(-0.55)
    # One slice is a single X.
    assert np.allclose(np.diff(x), np.diff(x)[0])


def test_glb_is_a_colored_mesh_of_slices(tmp_path):
    trace, _truth = _interferograms(3000, 5, sigma=14.0)
    stack = stack_center_bursts(trace, width=160, bucket=4, blocks=40)
    path, vertices, reduced = write_glb(tmp_path / "center_bursts.glb", stack, 1000.0)
    assert reduced is False
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67
    assert version == 2
    assert length == len(data)
    json_len = struct.unpack_from("<I", data, 12)[0]
    assert data[16:20] == b"JSON"
    gltf = json.loads(data[20:20 + json_len])
    assert gltf["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] == 1
    assert "KHR_materials_unlit" in gltf["extensionsUsed"]
    extras = gltf["nodes"][0]["extras"]["phazer"]
    assert extras["width_samples"] == 160
    assert extras["bucket_samples"] == 4
    assert extras["colored_blocks"] == 40
    assert extras["bursts"] == 5
    assert extras["sample_rate_hz"] == 1000.0
    assert len(extras["centers"]) == 5
    pos = gltf["accessors"][0]
    assert pos["count"] == vertices
    # Two vertices per block per burst: the baseline and the crest.
    assert vertices == 5 * 40 * 2
    assert pos["min"][0] < pos["max"][0]
    # X is the stack axis, so the slices do not all share one X.
    assert pos["max"][0] - pos["min"][0] == pytest.approx(2.2)
