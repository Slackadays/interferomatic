"""Bulk collection: onboard-memory plan and direct-to-disk write."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from src.bulk import (
    ONBOARD_MEMORY_SAMPLES,
    BulkLimitError,
    BulkStopped,
    acquisition_channel_count,
    ensure_free_space,
    plan_bulk_capture,
    simulated_sample_chunk,
    write_bulk_files,
)


def test_onboard_memory_is_100_megasamples_for_80_seconds():
    assert ONBOARD_MEMORY_SAMPLES == 8_000_000_000


def test_single_channel_80_seconds_at_100_megasamples_fills_the_card():
    plan = plan_bulk_capture(
        channels=[1],
        sample_rate=100_000_000,
        limit=80,
        unit="seconds",
        save_path="/tmp/run.bin",
    )
    assert plan.samples_per_channel == 8_000_000_000
    assert plan.total_bytes == 16_000_000_000
    assert plan.duration_s == 80.0
    assert plan.mode_channels == 1
    assert plan.paths[1] == "/tmp/run.bin"


def test_two_channels_at_80_seconds_do_not_fit():
    with pytest.raises(BulkLimitError, match="4.00 GS"):
        plan_bulk_capture(
            channels=[1, 2],
            sample_rate=100_000_000,
            limit=80,
            unit="seconds",
            save_path="/tmp/run.bin",
        )


def test_two_channels_fit_in_half_the_memory():
    plan = plan_bulk_capture(
        channels=[1, 2],
        sample_rate=100_000_000,
        limit=40,
        unit="seconds",
        save_path="/tmp/run.bin",
    )
    assert plan.mode_channels == 2
    assert plan.samples_per_channel == 4_000_000_000
    assert plan.paths[1] == "/tmp/run_CH1.bin"
    assert plan.paths[2] == "/tmp/run_CH2.bin"


def test_one_gigabyte_is_five_seconds_at_100_megasamples():
    plan = plan_bulk_capture(
        channels=[1],
        sample_rate=100_000_000,
        limit=1,
        unit="GB",
        save_path="/tmp/run.bin",
    )
    assert plan.samples_per_channel == 500_000_000
    assert plan.total_bytes == 1_000_000_000
    assert plan.duration_s == 5.0


def test_size_limit_is_split_across_saved_channels():
    plan = plan_bulk_capture(
        channels=[1, 2],
        sample_rate=100_000_000,
        limit=1,
        unit="GB",
        save_path="/tmp/run.bin",
    )
    assert plan.samples_per_channel == 250_000_000
    assert plan.total_bytes == 1_000_000_000
    assert plan.duration_s == 2.5


def test_depth_alignment_rounds_the_record_down():
    plan = plan_bulk_capture(
        channels=[1],
        sample_rate=1000,
        limit=1,
        unit="seconds",
        save_path="/tmp/run.bin",
    )
    assert plan.samples_per_channel == 992


def test_limit_shorter_than_one_depth_step_is_rejected():
    with pytest.raises(BulkLimitError, match="acquisition step"):
        plan_bulk_capture(
            channels=[1],
            sample_rate=1,
            limit=1,
            unit="seconds",
            save_path="/tmp/run.bin",
        )


def test_driver_memory_report_replaces_the_default_cap():
    with pytest.raises(BulkLimitError, match="2.00 GS"):
        plan_bulk_capture(
            channels=[1],
            sample_rate=100_000_000,
            limit=80,
            unit="seconds",
            save_path="/tmp/run.bin",
            memory_samples=2_000_000_000,
        )


def test_metadata_stores_numpy_scalars(tmp_path):
    dest = tmp_path / "cap.bin"
    plan = plan_bulk_capture(
        channels=[1],
        sample_rate=1000,
        limit=1,
        unit="seconds",
        save_path=str(dest),
    )
    write_bulk_files(
        plan,
        lambda ch, offset, length: simulated_sample_chunk(offset, length, ch),
        extra_meta={
            "sample_offset": np.int32(12),
            "sample_resolution": np.int64(32768),
        },
        chunk_samples=128,
    )
    meta = json.loads(Path(str(dest) + ".bulk.json").read_text(encoding="utf-8"))
    assert meta["sample_offset"] == 12
    assert meta["sample_resolution"] == 32768


def test_metadata_records_the_memory_cap(tmp_path):
    dest = tmp_path / "cap.bin"
    plan = plan_bulk_capture(
        channels=[1],
        sample_rate=1000,
        limit=1,
        unit="seconds",
        save_path=str(dest),
        memory_samples=2_000_000_000,
    )
    assert plan.memory_samples == 2_000_000_000
    write_bulk_files(
        plan,
        lambda ch, offset, length: simulated_sample_chunk(offset, length, ch),
        chunk_samples=128,
    )
    meta = json.loads(Path(plan.meta_path).read_text(encoding="utf-8"))
    assert meta["onboard_memory_samples"] == 2_000_000_000


def test_full_disk_is_rejected_before_any_file_is_written(tmp_path, monkeypatch):
    dest = tmp_path / "cap.bin"
    plan = plan_bulk_capture(
        channels=[1],
        sample_rate=1000,
        limit=1,
        unit="seconds",
        save_path=str(dest),
    )
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda path: type("Usage", (), {"total": 0, "used": 0, "free": 10})(),
    )
    with pytest.raises(BulkLimitError, match="free disk"):
        ensure_free_space(plan)
    with pytest.raises(BulkLimitError, match="free disk"):
        write_bulk_files(
            plan,
            lambda ch, offset, length: simulated_sample_chunk(offset, length, ch),
            chunk_samples=64,
        )
    assert not dest.exists()
    assert not Path(plan.meta_path).exists()


def test_cancelled_rewrite_keeps_the_previous_files(tmp_path):
    dest = tmp_path / "cap.bin"
    plan = plan_bulk_capture(
        channels=[1],
        sample_rate=1000,
        limit=1,
        unit="seconds",
        save_path=str(dest),
    )
    write_bulk_files(
        plan,
        lambda ch, offset, length: simulated_sample_chunk(offset, length, ch),
        chunk_samples=64,
    )
    previous = dest.read_bytes()
    sidecar = Path(plan.meta_path).read_text(encoding="utf-8")

    with pytest.raises(BulkStopped):
        write_bulk_files(
            plan,
            lambda ch, offset, length: simulated_sample_chunk(offset, length, ch),
            stop_check=lambda: True,
            chunk_samples=64,
        )
    assert dest.read_bytes() == previous
    assert Path(plan.meta_path).read_text(encoding="utf-8") == sidecar
    assert not Path(str(dest) + ".partial").exists()
    assert not Path(plan.meta_path + ".partial").exists()


def test_missing_save_path_is_rejected():
    with pytest.raises(BulkLimitError, match="save file"):
        plan_bulk_capture(
            channels=[1],
            sample_rate=1000,
            limit=1,
            unit="seconds",
            save_path="  ",
        )


def test_channel_3_uses_quad_memory():
    assert acquisition_channel_count([1]) == 1
    assert acquisition_channel_count([2]) == 2
    assert acquisition_channel_count([1, 2]) == 2
    assert acquisition_channel_count([3]) == 4
    assert acquisition_channel_count([1, 4]) == 4


def test_memory_split_follows_gage_mode():
    from src.live_view import _mode_for_channels
    import GageConstants as gc

    expected = {
        gc.CS_MODE_SINGLE: 1,
        gc.CS_MODE_DUAL: 2,
        gc.CS_MODE_QUAD: 4,
    }
    for channels in ([1], [2], [1, 2], [3], [1, 2, 3, 4]):
        mode = _mode_for_channels(channels)
        assert acquisition_channel_count(channels) == expected[mode]


def test_write_raw_int16_and_sidecar(tmp_path):
    dest = tmp_path / "cap.bin"
    plan = plan_bulk_capture(
        channels=[1],
        sample_rate=1000,
        limit=1,
        unit="seconds",
        save_path=str(dest),
        input_range_mv=2000,
    )
    write_bulk_files(
        plan,
        lambda ch, offset, length: simulated_sample_chunk(offset, length, ch),
        simulated=True,
        extra_meta={"sample_offset": 0, "sample_resolution": 32768},
        chunk_samples=100,
    )
    data = np.fromfile(dest, dtype="<i2")
    assert data.size == plan.samples_per_channel
    assert np.array_equal(data, simulated_sample_chunk(0, data.size, 1))
    meta = json.loads(Path(str(dest) + ".bulk.json").read_text(encoding="utf-8"))
    assert meta["simulated"] is True
    assert meta["sample_rate_hz"] == 1000
    assert meta["samples_per_channel"] == plan.samples_per_channel
    assert meta["sample_offset"] == 0
    assert meta["files"]["1"] == str(dest)


def test_write_creates_parent_directory(tmp_path):
    dest = tmp_path / "nested" / "dir" / "cap.bin"
    plan = plan_bulk_capture(
        channels=[1],
        sample_rate=1000,
        limit=1,
        unit="seconds",
        save_path=str(dest),
    )
    write_bulk_files(
        plan,
        lambda ch, offset, length: simulated_sample_chunk(offset, length, ch),
        chunk_samples=64,
    )
    assert dest.is_file()
    assert dest.stat().st_size == plan.total_bytes


def test_stop_discards_partial_files(tmp_path):
    dest = tmp_path / "cap.bin"
    plan = plan_bulk_capture(
        channels=[1, 2],
        sample_rate=1000,
        limit=1,
        unit="seconds",
        save_path=str(dest),
    )
    calls = {"n": 0}

    def stop_check():
        calls["n"] += 1
        return calls["n"] > 1

    with pytest.raises(BulkStopped):
        write_bulk_files(
            plan,
            lambda ch, offset, length: simulated_sample_chunk(offset, length, ch),
            stop_check=stop_check,
            chunk_samples=64,
        )
    assert not Path(plan.paths[1]).exists()
    assert not Path(plan.paths[2]).exists()
    assert not Path(plan.meta_path).exists()
    assert not Path(plan.paths[1] + ".partial").exists()


def test_simulated_engine_writes_the_pattern(tmp_path):
    from src.live_view import SimulatedLiveViewEngine

    dest = tmp_path / "cap.bin"
    engine = SimulatedLiveViewEngine()
    engine.start_bulk(
        {
            "channels": [1],
            "sample_rate": 1000,
            "limit": 1,
            "unit": "seconds",
            "save_path": str(dest),
            "input_range_mv": 2000,
            "pace_s": 0,
        }
    )
    status = {}
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        status = engine.poll_bulk()
        if status["state"] in ("done", "error", "cancelled"):
            break
        time.sleep(0.01)
    engine.close()
    assert status["state"] == "done", status
    data = np.fromfile(dest, dtype="<i2")
    assert np.array_equal(data, simulated_sample_chunk(0, data.size, 1))
    assert "synthetic" in status["message"]


def test_simulated_engine_stop_cancels_before_the_file_exists(tmp_path):
    from src.live_view import SimulatedLiveViewEngine

    dest = tmp_path / "cap.bin"
    engine = SimulatedLiveViewEngine()
    engine.start_bulk(
        {
            "channels": [1],
            "sample_rate": 1000,
            "limit": 1,
            "unit": "seconds",
            "save_path": str(dest),
            "pace_s": 2,
        }
    )
    time.sleep(0.05)
    engine.stop()
    status = {}
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        status = engine.poll_bulk()
        if status["state"] in ("done", "error", "cancelled"):
            break
        time.sleep(0.01)
    engine.close()
    assert status["state"] == "cancelled", status
    assert not dest.exists()
