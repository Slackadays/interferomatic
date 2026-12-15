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
    _CSV_WRITE_ROWS,
    acquisition_channel_count,
    codes_to_volts,
    ensure_free_space,
    gage_channel_indexes,
    plan_bulk_capture,
    simulated_sample_chunk,
    write_bulk_files,
    write_csv_file,
)
from src.bulk_csv import available as csv_helper_available
from src.config import BULK_SAVE_FORMAT_CSV, BULK_SAVE_FORMAT_RAW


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


def test_channels_1_and_3_at_80_seconds_do_not_fit():
    """Dual mode on a 4-input Razor is channels 1 and 3, half the memory."""
    with pytest.raises(BulkLimitError, match="4.00 GS"):
        plan_bulk_capture(
            channels=[1, 3],
            sample_rate=100_000_000,
            limit=80,
            unit="seconds",
            save_path="/tmp/run.bin",
        )


def test_channels_1_and_2_at_80_seconds_do_not_fit():
    """Channel 2 is not a dual-mode input, so the card runs in quad mode."""
    with pytest.raises(BulkLimitError, match="2.00 GS"):
        plan_bulk_capture(
            channels=[1, 2],
            sample_rate=100_000_000,
            limit=80,
            unit="seconds",
            save_path="/tmp/run.bin",
        )


def test_channels_1_and_3_fit_in_half_the_memory():
    plan = plan_bulk_capture(
        channels=[1, 3],
        sample_rate=100_000_000,
        limit=40,
        unit="seconds",
        save_path="/tmp/run.bin",
    )
    assert plan.mode_channels == 2
    assert plan.samples_per_channel == 4_000_000_000
    assert plan.paths[1] == "/tmp/run_CH1.bin"
    assert plan.paths[3] == "/tmp/run_CH3.bin"


def test_channels_1_and_2_fit_in_a_quarter_of_the_memory():
    plan = plan_bulk_capture(
        channels=[1, 2],
        sample_rate=100_000_000,
        limit=20,
        unit="seconds",
        save_path="/tmp/run.bin",
    )
    assert plan.mode_channels == 4
    assert plan.samples_per_channel == 2_000_000_000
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


def test_razor_channel_map():
    """CSE1642: single=1, dual=1 and 3, quad=1..4. Channel 2 is not dual."""
    assert gage_channel_indexes(1) == (1,)
    assert gage_channel_indexes(2) == (1, 3)
    assert gage_channel_indexes(4) == (1, 2, 3, 4)
    assert acquisition_channel_count([1]) == 1
    assert acquisition_channel_count([3]) == 2
    assert acquisition_channel_count([1, 3]) == 2
    assert acquisition_channel_count([2]) == 4
    assert acquisition_channel_count([1, 2]) == 4
    assert acquisition_channel_count([4]) == 4
    assert acquisition_channel_count([1, 4]) == 4
    assert acquisition_channel_count([1, 2, 3, 4]) == 4


def test_two_input_board_keeps_dense_dual_indexes():
    assert gage_channel_indexes(1, channel_count=2, board_count=1) == (1,)
    assert gage_channel_indexes(2, channel_count=2, board_count=1) == (1, 2)
    assert acquisition_channel_count([1, 2], channel_count=2, board_count=1) == 2
    plan = plan_bulk_capture(
        channels=[1, 2],
        sample_rate=100_000_000,
        limit=40,
        unit="seconds",
        save_path="/tmp/run.bin",
        channel_count=2,
        board_count=1,
    )
    assert plan.mode_channels == 2
    assert plan.samples_per_channel == 4_000_000_000


def test_memory_split_follows_gage_mode():
    from src.live_view import _mode_for_channels
    import GageConstants as gc

    expected = {
        gc.CS_MODE_SINGLE: 1,
        gc.CS_MODE_DUAL: 2,
        gc.CS_MODE_QUAD: 4,
    }
    for channels in ([1], [2], [1, 2], [3], [1, 3], [1, 2, 3, 4]):
        mode = _mode_for_channels(channels)
        assert acquisition_channel_count(channels) == expected[mode]


def test_csv_storage_is_larger_than_the_raw_capture():
    raw = plan_bulk_capture(
        channels=[1],
        sample_rate=1000,
        limit=1,
        unit="seconds",
        save_path="/tmp/run.bin",
    )
    csv_plan = plan_bulk_capture(
        channels=[1],
        sample_rate=1000,
        limit=1,
        unit="seconds",
        save_path="/tmp/run.csv",
        save_format=BULK_SAVE_FORMAT_CSV,
    )
    assert raw.save_format == BULK_SAVE_FORMAT_RAW
    assert raw.output_bytes == raw.total_bytes
    assert csv_plan.output_bytes > csv_plan.total_bytes
    assert csv_plan.samples_per_channel == raw.samples_per_channel


def test_unknown_bulk_save_format_is_rejected():
    with pytest.raises(BulkLimitError, match="Bulk save format"):
        plan_bulk_capture(
            channels=[1],
            sample_rate=1000,
            limit=1,
            unit="seconds",
            save_path="/tmp/run.csv",
            save_format="CSV (nm, amplitude)",
        )


def test_csv_free_space_uses_the_text_size(tmp_path):
    from dataclasses import replace

    plan = plan_bulk_capture(
        channels=[1],
        sample_rate=1000,
        limit=1,
        unit="seconds",
        save_path=str(tmp_path / "cap.csv"),
        save_format=BULK_SAVE_FORMAT_CSV,
    )
    huge = replace(plan, output_bytes=10**18)
    with pytest.raises(BulkLimitError, match="CSV"):
        ensure_free_space(huge)


def test_csv_volts_match_the_live_plot_scale():
    from src.live_view import raw_to_volts

    codes = np.array([0, 1000, -1000, 32767, -32768], dtype=np.int16)
    live = raw_to_volts(
        codes,
        {"SampleOffset": -1, "SampleResolution": -32768},
        {"InputRange": 400, "DcOffset": 12},
    )
    volts = codes_to_volts(codes, -1, -32768, 400, 12)
    assert np.allclose(volts, live, rtol=0, atol=1e-4)


def test_write_csv_sample_amplitude_starts_at_zero(tmp_path):
    dest = tmp_path / "cap.csv"
    plan = plan_bulk_capture(
        channels=[1],
        sample_rate=1000,
        limit=1,
        unit="seconds",
        save_path=str(dest),
        input_range_mv=400,
        save_format=BULK_SAVE_FORMAT_CSV,
    )
    extra = {
        "sample_offset": -1,
        "sample_resolution": -32768,
        "dc_offset_mv": {"1": 0},
        "channel_input_range_mv": {"1": 400},
    }
    write_bulk_files(
        plan,
        lambda ch, offset, length: simulated_sample_chunk(offset, length, ch),
        extra_meta=extra,
        chunk_samples=64,
    )
    lines = dest.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "sample,amplitude"
    assert len(lines) == plan.samples_per_channel + 1
    codes = simulated_sample_chunk(0, plan.samples_per_channel, 1)
    volts = codes_to_volts(codes, -1, -32768, 400, 0)
    for i, line in enumerate(lines[1:]):
        index_text, amp = line.split(",")
        assert index_text == str(i)
        assert "," not in amp
        assert amp == format(float(volts[i]), ".10g")
    meta = json.loads(Path(str(dest) + ".bulk.json").read_text(encoding="utf-8"))
    assert meta["format"] == "interferomatic-bulk-csv"
    assert meta["columns"] == ["sample", "amplitude"]
    assert meta["amplitude"] == "volts"
    assert meta["save_format"] == BULK_SAVE_FORMAT_CSV


def test_csv_channels_each_start_at_sample_zero(tmp_path):
    dest = tmp_path / "cap.csv"
    plan = plan_bulk_capture(
        channels=[1, 3],
        sample_rate=1000,
        limit=1,
        unit="seconds",
        save_path=str(dest),
        input_range_mv=400,
        save_format=BULK_SAVE_FORMAT_CSV,
    )
    write_bulk_files(
        plan,
        lambda ch, offset, length: simulated_sample_chunk(offset, length, ch),
        extra_meta={
            "sample_offset": -1,
            "sample_resolution": -32768,
            "dc_offset_mv": {"1": 0, "3": 25},
            "channel_input_range_mv": {"1": 400, "3": 400},
        },
        chunk_samples=64,
    )
    texts = []
    for ch in (1, 3):
        lines = Path(plan.paths[ch]).read_text(encoding="utf-8").splitlines()
        assert lines[0] == "sample,amplitude"
        assert lines[1].startswith("0,")
        assert lines[-1].startswith(f"{plan.samples_per_channel - 1},")
        texts.append("\n".join(lines))
    assert texts[0] != texts[1]
    assert Path(plan.paths[1]).name.endswith("_CH1.csv")
    assert Path(plan.paths[3]).name.endswith("_CH3.csv")


def test_csv_helper_is_built():
    assert csv_helper_available()
    assert _CSV_WRITE_ROWS == 1_048_576


@pytest.mark.parametrize(
    "scale",
    [
        (-1, -32768, 400, 12),
        (0, 32768, 2000, 0),
    ],
)
def test_csv_helper_matches_every_code(tmp_path, scale):
    """Every int16 code matches Python's %.10g volts at this scale."""
    dest = tmp_path / "codes.csv"
    codes = np.arange(-32768, 32768, dtype="<i2")
    write_csv_file(str(dest), codes, scale)
    volts = codes_to_volts(codes, *scale)
    lines = dest.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "sample,amplitude"
    assert len(lines) == codes.size + 1
    for i, line in enumerate(lines[1:]):
        index_text, amp = line.split(",")
        assert index_text == str(i)
        assert amp == format(float(volts[i]), ".10g")


def test_csv_index_continues_across_helper_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr("src.bulk._CSV_WRITE_ROWS", 4)
    dest = tmp_path / "cap.csv"
    codes = np.arange(10, dtype="<i2")
    seen = []
    write_csv_file(
        str(dest),
        codes,
        (-1, -32768, 400, 0),
        on_samples=seen.append,
    )
    lines = dest.read_text(encoding="utf-8").splitlines()
    assert [line.split(",")[0] for line in lines[1:]] == [str(i) for i in range(10)]
    assert seen == [4, 8, 10]


def test_stop_during_csv_write_discards_the_partial(tmp_path, monkeypatch):
    monkeypatch.setattr("src.bulk._CSV_WRITE_ROWS", 8)
    calls = {"n": 0}

    def stop_check():
        calls["n"] += 1
        return calls["n"] > 1

    dest = tmp_path / "cap.csv"
    with pytest.raises(BulkStopped):
        write_csv_file(
            str(dest),
            np.zeros(20, dtype="<i2"),
            (-1, -32768, 400, 0),
            stop_check=stop_check,
        )
    assert calls["n"] >= 2
    assert not dest.exists()
    assert not Path(str(dest) + ".partial").exists()


def test_stop_discards_csv_partial(tmp_path):
    dest = tmp_path / "cap.csv"
    plan = plan_bulk_capture(
        channels=[1],
        sample_rate=1000,
        limit=1,
        unit="seconds",
        save_path=str(dest),
        save_format=BULK_SAVE_FORMAT_CSV,
    )
    with pytest.raises(BulkStopped):
        write_bulk_files(
            plan,
            lambda ch, offset, length: simulated_sample_chunk(offset, length, ch),
            stop_check=lambda: True,
            chunk_samples=64,
        )
    assert not dest.exists()
    assert not Path(str(dest) + ".partial").exists()
    assert not Path(plan.meta_path).exists()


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


def test_simulated_engine_writes_csv(tmp_path):
    from src.live_view import SimulatedLiveViewEngine

    dest = tmp_path / "cap.csv"
    engine = SimulatedLiveViewEngine()
    engine.start_bulk(
        {
            "channels": [1],
            "sample_rate": 1000,
            "limit": 1,
            "unit": "seconds",
            "save_path": str(dest),
            "input_range_mv": 2000,
            "save_format": BULK_SAVE_FORMAT_CSV,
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
    lines = dest.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "sample,amplitude"
    assert lines[1].startswith("0,")
    assert lines[-1].startswith(f"{len(lines) - 2},")
    meta = json.loads(Path(str(dest) + ".bulk.json").read_text(encoding="utf-8"))
    assert meta["amplitude"] == "volts"
    assert meta["samples_per_channel"] == len(lines) - 1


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
