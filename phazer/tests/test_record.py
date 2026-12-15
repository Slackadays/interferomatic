"""Bulk-record loading: sidecar, scale, and in-memory binary128 volts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.ldfilter import FLOAT, RunState, decimate, store_q, to_float64
from src.record import (
    RecordError,
    inspect_bulk,
    load_bulk,
    resolve_channel_path,
    retarget,
    slice_overview,
    window_indices,
)


def test_round_trip_matches_the_digitizer_formula(tmp_path: Path):
    codes = np.array([0, 1, -1, 32767, -32768], dtype="<i2")
    path = tmp_path / "tiny.bin"
    codes.tofile(path)
    meta = {
        "format": "interferomatic-bulk-int16",
        "dtype": "int16",
        "byte_order": "little",
        "sample_rate_hz": 1000,
        "samples_per_channel": int(codes.size),
        "input_range_mv": 2000,
        "sample_offset": -1,
        "sample_resolution": -32768,
        "dc_offset_mv": {"1": 0},
        "channels": [1],
        "files": {"1": str(path)},
    }
    Path(str(path) + ".bulk.json").write_text(json.dumps(meta), encoding="utf-8")

    info = inspect_bulk(path)
    assert info.n_samples == 5
    assert info.sample_rate_hz == 1000
    assert info.assumed_scale is False
    record = load_bulk(info)
    assert record.volts.dtype == FLOAT
    expected = ((-1 - codes.astype(np.float64)) / -32768.0) * (2000 / 2000.0)
    np.testing.assert_allclose(to_float64(record.volts), expected, rtol=0, atol=0)


def test_missing_sidecar_assumes_the_razor_scale(tmp_path: Path):
    path = tmp_path / "raw.bin"
    np.zeros(32, dtype="<i2").tofile(path)
    info = inspect_bulk(path)
    assert info.assumed_scale is True
    assert info.n_samples == 32
    assert info.sample_rate_hz == 100_000_000
    assert info.sample_offset == -1
    assert info.sample_resolution == -32768
    assert info.input_range_mv == 2000
    assert info.full_scale_volts == 1


def test_sidecar_sample_count_must_match_the_file(tmp_path: Path):
    path = tmp_path / "short.bin"
    np.zeros(8, dtype="<i2").tofile(path)
    Path(str(path) + ".bulk.json").write_text(
        json.dumps(
            {
                "format": "interferomatic-bulk-int16",
                "dtype": "int16",
                "samples_per_channel": 99,
                "sample_rate_hz": 10,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RecordError, match="99"):
        inspect_bulk(path)


def test_csv_sidecar_is_refused(tmp_path: Path):
    path = tmp_path / "data.bin"
    np.zeros(4, dtype="<i2").tofile(path)
    Path(str(path) + ".bulk.json").write_text(
        json.dumps({"format": "interferomatic-bulk-csv", "dtype": "csv"}),
        encoding="utf-8",
    )
    with pytest.raises(RecordError, match="CSV"):
        inspect_bulk(path)


def test_window_indices_clip_and_cover_the_edges():
    assert window_indices(-1.0, 0.5, 100, 10) == (0, 6)
    assert window_indices(0.0, 100.0, 10, 1) == (0, 10)
    assert window_indices(2.0, 2.0, 100, 10) == (20, 21)


def test_overview_slice_keeps_the_minmax_order():
    index = np.array([0, 5, 10, 15, 20], dtype=np.float64)
    volts = np.array([1, -1, 2, -2, 3], dtype=np.float64)
    xs, ys = slice_overview(index, volts, 10, 16)
    np.testing.assert_array_equal(xs, [10, 15])
    np.testing.assert_array_equal(ys, [2, -2])


def test_decimate_keeps_an_injected_peak():
    samples = np.zeros(5000, dtype=FLOAT)
    store_q(samples, 123, 4)
    store_q(samples, 4000, -3)
    index, volts = decimate(samples, 64)
    assert volts.max() == pytest.approx(4.0)
    assert volts.min() == pytest.approx(-3.0)
    assert index.size <= 64
    assert index.size >= 2


def test_convert_can_be_cancelled_before_it_starts():
    codes = np.zeros(1000, dtype="<i2")
    volts = np.empty(codes.size, dtype=FLOAT)
    state = RunState()
    state.cancel.value = 1
    from src.ldfilter import Cancelled, codes_to_volts

    with pytest.raises(Cancelled):
        codes_to_volts(codes, volts, -1, -32768, 2000, 0, state)


def test_stale_sidecar_path_falls_back_to_the_channel_sibling(tmp_path: Path):
    ch1 = tmp_path / "cap_CH1.bin"
    ch2 = tmp_path / "cap_CH2.bin"
    ch1.write_bytes(b"\x00\x00" * 4)
    ch2.write_bytes(b"\x01\x00" * 8)
    meta = {
        "format": "interferomatic-bulk-int16",
        "dtype": "int16",
        "byte_order": "little",
        "sample_rate_hz": 1000,
        "samples_per_channel": 4,
        "input_range_mv": 2000,
        "sample_offset": -1,
        "sample_resolution": -32768,
        "channels": [1, 2],
        "files": {
            "1": str(tmp_path / "gone_CH1.bin"),
            "2": str(tmp_path / "gone_CH2.bin"),
        },
    }
    Path(str(ch1) + ".bulk.json").write_text(json.dumps(meta), encoding="utf-8")
    info = inspect_bulk(ch1)
    assert resolve_channel_path(info, 2) == ch2
    other = retarget(info, 2)
    assert other.path == ch2
    assert other.n_samples == 8
    assert other.channel == 2
    assert other.sample_rate_hz == 1000
    assert other.input_range_mv == 2000
    assert retarget(info, 1) is info

    listed = tmp_path / "listed_CH2.bin"
    listed.write_bytes(b"\x02\x00" * 4)
    info.files[2] = listed
    assert resolve_channel_path(info, 2) == listed


def test_desktop_sample_matches_its_sidecar():
    path = Path.home() / "Desktop" / "uv_4s_9th_2.bin"
    if not path.is_file():
        pytest.skip("sample bulk file is not on the desktop")
    info = inspect_bulk(path)
    assert info.n_samples == 400_000_000
    assert info.sample_rate_hz == 100_000_000
    assert info.channel == 1
    assert info.sample_offset == -1
    assert info.sample_resolution == -32768
    assert info.input_range_mv == 2000
    assert info.duration_s == pytest.approx(4.0)
    assert info.assumed_scale is False
