"""Plan and write a single deep-memory bulk record.

The Razor keeps one continuous acquisition in onboard memory, then the
host DMAs it to disk. Memory is 8 gigasamples, shared across the channels
the acquisition mode turns on (1, 2, or 4). At 100 MS/s that is 80 seconds
on one channel, which is 16 GB of 16-bit samples.

MB and GB limits are decimal (1 GB = 1e9 bytes) and count the raw file
bytes of every saved channel together. Seconds and minutes are the length
of the record on each channel.

Raw files are little-endian int16 with no header. CSV files are
``sample,amplitude`` rows: the sample index starts at 0 and amplitude is
volts, formatted by ``libbulk_csv.so``. A sibling ``.bulk.json`` records
the rate and the scale.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from src.config import (
    BULK_SAVE_FORMAT_CSV,
    BULK_SAVE_FORMAT_ITEMS,
    BULK_SAVE_FORMAT_RAW,
    BULK_UNITS,
)

# 100 MS/s * 80 s. Full memory in single-channel mode.
ONBOARD_MEMORY_SAMPLES = 100_000_000 * 80
SAMPLE_BYTES = 2  # 16-bit Razor codes
DEPTH_INCREMENT = 32  # CSE1642 CAPS_DEPTH_INCREMENT
# 4,194,304 samples = 8 MiB. A multiple of the depth increment.
TRANSFER_CHUNK_SAMPLES = 4 * 1024 * 1024

_MB = 1_000_000
_GB = 1_000_000_000


class BulkLimitError(ValueError):
    """The requested record does not fit the card or the depth step."""


class BulkStopped(Exception):
    """The user stopped the record before it was written."""


@dataclass(frozen=True)
class BulkPlan:
    """One onboard record and the files it will become."""

    channels: tuple
    mode_channels: int
    sample_rate: int
    samples_per_channel: int
    sample_bytes: int
    duration_s: float
    total_bytes: int
    paths: Dict[int, str]
    meta_path: str
    input_range_mv: int
    limit: int
    unit: str
    depth_increment: int
    memory_samples: int = ONBOARD_MEMORY_SAMPLES
    save_format: str = BULK_SAVE_FORMAT_RAW
    # Bytes the files will occupy. Raw matches ``total_bytes``. CSV text is
    # larger; this is an upper bound used for the free-space check.
    output_bytes: int = 0

    @property
    def bytes_per_channel(self) -> int:
        return self.samples_per_channel * self.sample_bytes


def empty_bulk_status() -> dict:
    return {
        "state": "idle",
        "message": "",
        "bytes_written": 0,
        "bytes_total": 0,
        "elapsed_s": 0.0,
        "duration_s": 0.0,
        "paths": [],
        "meta_path": "",
        "simulated": False,
    }


def copy_bulk_status(status: dict) -> dict:
    copied = dict(status)
    copied["paths"] = list(copied.get("paths") or [])
    return copied


def bulk_status(state: str, message: str, plan: Optional[BulkPlan] = None, **extra) -> dict:
    status = empty_bulk_status()
    status["state"] = state
    status["message"] = message
    if plan is not None:
        status["bytes_total"] = int(plan.output_bytes or plan.total_bytes)
        status["duration_s"] = float(plan.duration_s)
        status["paths"] = [plan.paths[ch] for ch in plan.channels]
        status["meta_path"] = plan.meta_path
    status.update(extra)
    return status


def gage_channel_indexes(
    mode_channels: int,
    channel_count: int = 4,
    board_count: int = 1,
) -> tuple:
    """Gage channel indexes a mode actually acquires.

    On a 4-input Razor the driver steps through indexes by
    ``channels_per_board / mode``. Single mode is channel 1, dual mode is
    1 and 3, and quad mode is 1, 2, 3, and 4. Channel 2 is not a dual-mode
    input; asking the driver to transfer it returns "Invalid channel index".
    """
    count = max(1, int(channel_count))
    boards = max(1, int(board_count))
    per_board = max(1, count // boards)
    mode = max(1, int(mode_channels))
    skip = max(1, per_board // mode)
    return tuple(range(1, count + 1, skip))


def acquisition_channel_count(
    channels: Sequence[int],
    channel_count: int = 4,
    board_count: int = 1,
) -> int:
    """How many channels the Gage mode enables.

    Memory is split equally across every channel that mode turns on, not
    only the ones being saved. The narrowest mode whose indexes include
    every requested channel is used: channel 1 alone is single, channels
    1 and 3 are dual, and any set that includes channel 2 or 4 is quad.
    """
    enabled = [int(c) for c in channels]
    if not enabled:
        raise BulkLimitError("Enable at least one channel before starting.")
    requested = set(enabled)
    count = max(1, int(channel_count))
    for mode in (1, 2, 4):
        if mode > count:
            break
        if requested <= set(gage_channel_indexes(mode, count, board_count)):
            return mode
    raise BulkLimitError(
        "Those channels cannot be acquired together on this digitizer."
    )


def align_down(n: int, multiple: int) -> int:
    n = int(n)
    multiple = max(1, int(multiple))
    if n <= 0:
        return 0
    return (n // multiple) * multiple


def format_sample_rate(rate: int) -> str:
    rate = int(rate)
    if rate > 0 and rate % 1_000_000 == 0:
        return f"{rate // 1_000_000} MS/s"
    if rate > 0 and rate % 1_000 == 0:
        return f"{rate // 1_000} kS/s"
    return f"{rate} S/s"


def format_samples(n: int) -> str:
    n = int(n)
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f} GS"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f} MS"
    return f"{n} samples"


def format_bytes(n: int) -> str:
    n = int(n)
    if n >= _GB:
        return f"{n / _GB:.2f} GB"
    if n >= _MB:
        return f"{n / _MB:.2f} MB"
    return f"{n} bytes"


def format_duration(seconds: float) -> str:
    seconds = float(seconds)
    if seconds >= 60.0:
        return f"{seconds / 60.0:.2f} min ({seconds:.1f} s)"
    if seconds >= 10.0:
        return f"{seconds:.1f} s"
    return f"{seconds:.3f} s"


def output_paths(save_path: str, channels: Sequence[int]) -> Dict[int, str]:
    """One raw file per channel. A single channel uses *save_path* itself."""
    from pathlib import Path

    path = Path(save_path)
    chans = tuple(channels)
    if len(chans) == 1:
        return {int(chans[0]): str(path)}
    return {
        int(ch): str(path.with_name(f"{path.stem}_CH{int(ch)}{path.suffix}"))
        for ch in chans
    }


def metadata_path(save_path: str) -> str:
    from pathlib import Path

    path = Path(save_path)
    return str(path.with_name(path.name + ".bulk.json"))


def describe_plan(plan: BulkPlan) -> str:
    names = ", ".join(plan.paths[ch] for ch in plan.channels)
    channels = ", ".join(str(ch) for ch in plan.channels)
    if plan.save_format == BULK_SAVE_FORMAT_CSV:
        kind = f"{format_bytes(plan.total_bytes)} captured, written as CSV"
    else:
        kind = f"{format_bytes(plan.total_bytes)} raw int16"
    return (
        f"{format_duration(plan.duration_s)} at {format_sample_rate(plan.sample_rate)}, "
        f"{plan.samples_per_channel} samples/channel, "
        f"{kind}, "
        f"channel {channels} → {names}"
    )


def completion_message(plan: BulkPlan, *, simulated: bool) -> str:
    names = ", ".join(plan.paths[ch] for ch in plan.channels)
    if plan.save_format == BULK_SAVE_FORMAT_CSV:
        message = (
            f"Saved CSV ({format_samples(plan.samples_per_channel)}, "
            f"{format_duration(plan.duration_s)} at {format_sample_rate(plan.sample_rate)}) "
            f"to {names}. Details in {plan.meta_path}."
        )
    else:
        message = (
            f"Saved {format_bytes(plan.total_bytes)} "
            f"({format_duration(plan.duration_s)} at {format_sample_rate(plan.sample_rate)}) "
            f"to {names}. Details in {plan.meta_path}."
        )
    if simulated:
        message += " These are synthetic samples (no digitizer connected)."
    return message


def _positive_int(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BulkLimitError(f"{label} must be a positive number.")
    if isinstance(value, float) and value != int(value):
        raise BulkLimitError(f"{label} must be a whole number.")
    parsed = int(value)
    if parsed < 1:
        raise BulkLimitError(f"{label} must be at least 1.")
    return parsed


def _requested_samples(
    limit: int,
    unit: str,
    sample_rate: int,
    n_saved: int,
    sample_bytes: int,
) -> int:
    if unit == "seconds":
        return limit * sample_rate
    if unit == "minutes":
        return limit * 60 * sample_rate
    if unit == "MB":
        total = limit * _MB
    elif unit == "GB":
        total = limit * _GB
    else:
        raise BulkLimitError(
            f"Collection unit must be one of: {', '.join(BULK_UNITS)}."
        )
    return total // (n_saved * sample_bytes)


def _overflow_message(
    requested: int,
    sample_rate: int,
    mode_channels: int,
    cap: int,
    memory_samples: int,
    sample_bytes: int,
) -> str:
    mode = {1: "single", 2: "dual", 4: "quad"}.get(mode_channels, str(mode_channels))
    per_channel_bytes = cap * sample_bytes
    return (
        f"This request is {format_samples(requested)} per channel "
        f"({format_duration(requested / float(sample_rate))} at "
        f"{format_sample_rate(sample_rate)}). "
        f"Onboard memory is {format_samples(memory_samples)}, shared across "
        f"{mode_channels} channels in {mode} mode "
        f"({format_samples(cap)} each, "
        f"{format_duration(cap / float(sample_rate))} at this rate, "
        f"{format_bytes(per_channel_bytes)} per channel). "
        f"Lower the limit or use fewer channels."
    )


def plan_bulk_capture(
    channels: Sequence[int],
    sample_rate: int,
    limit: int,
    unit: str,
    save_path: str,
    input_range_mv: int = 2000,
    save_format: str = BULK_SAVE_FORMAT_RAW,
    *,
    memory_samples: int = ONBOARD_MEMORY_SAMPLES,
    sample_bytes: int = SAMPLE_BYTES,
    depth_increment: int = DEPTH_INCREMENT,
    channel_count: int = 4,
    board_count: int = 1,
) -> BulkPlan:
    """Turn a UI limit into a record that fits onboard memory.

    Raises ``BulkLimitError`` when the request is empty, shorter than one
    depth step, or larger than the card.
    """
    from pathlib import Path

    if not isinstance(save_path, str) or not save_path.strip():
        raise BulkLimitError(
            "Choose a save file before collecting bulk data. "
            "The record is written there after the digitizer finishes."
        )
    save_path = save_path.strip()
    dest = Path(save_path)
    if dest.exists() and dest.is_dir():
        raise BulkLimitError(f"Save path is a directory: {save_path}")

    enabled = []
    for ch in channels:
        if isinstance(ch, bool) or not isinstance(ch, (int, float)):
            raise BulkLimitError("Channels must be 1, 2, 3, or 4.")
        enabled.append(int(ch))
    if any(ch < 1 or ch > 4 for ch in enabled):
        raise BulkLimitError("Channels must be 1, 2, 3, or 4.")
    if not enabled:
        raise BulkLimitError("Enable at least one channel before starting.")
    saved = tuple(sorted(set(enabled)))

    rate = _positive_int(sample_rate, "Sample rate")
    amount = _positive_int(limit, "Collection limit")
    if unit not in BULK_UNITS:
        raise BulkLimitError(
            f"Collection unit must be one of: {', '.join(BULK_UNITS)}."
        )
    if isinstance(sample_bytes, bool) or not isinstance(sample_bytes, int) or sample_bytes < 1:
        raise BulkLimitError("Sample size must be a positive number of bytes.")
    if (
        isinstance(depth_increment, bool)
        or not isinstance(depth_increment, int)
        or depth_increment < 1
    ):
        raise BulkLimitError("Depth increment must be a positive number of samples.")
    if isinstance(memory_samples, bool) or not isinstance(memory_samples, int) or memory_samples < 1:
        raise BulkLimitError("Onboard memory size is not valid.")

    mode_channels = acquisition_channel_count(
        saved, channel_count=channel_count, board_count=board_count
    )
    requested = _requested_samples(amount, unit, rate, len(saved), sample_bytes)
    cap = align_down(memory_samples // mode_channels, depth_increment)
    if requested > memory_samples // mode_channels:
        raise BulkLimitError(
            _overflow_message(
                requested, rate, mode_channels, cap, memory_samples, sample_bytes
            )
        )
    samples = align_down(requested, depth_increment)
    if samples < depth_increment:
        raise BulkLimitError(
            f"That limit is shorter than one acquisition step "
            f"({depth_increment} samples). Increase it."
        )

    try:
        range_mv = int(input_range_mv)
    except (TypeError, ValueError):
        range_mv = 2000
    if range_mv < 1:
        range_mv = 2000

    if save_format not in BULK_SAVE_FORMAT_ITEMS:
        raise BulkLimitError(
            "Bulk save format must be "
            + " or ".join(BULK_SAVE_FORMAT_ITEMS)
            + "."
        )
    raw_bytes = samples * int(sample_bytes) * len(saved)
    if save_format == BULK_SAVE_FORMAT_CSV:
        stored_bytes = csv_storage_bytes(samples, len(saved))
    else:
        stored_bytes = raw_bytes

    return BulkPlan(
        channels=saved,
        mode_channels=mode_channels,
        sample_rate=rate,
        samples_per_channel=samples,
        sample_bytes=int(sample_bytes),
        duration_s=samples / float(rate),
        total_bytes=raw_bytes,
        paths=output_paths(save_path, saved),
        meta_path=metadata_path(save_path),
        input_range_mv=range_mv,
        limit=amount,
        unit=unit,
        depth_increment=int(depth_increment),
        memory_samples=int(memory_samples),
        save_format=save_format,
        output_bytes=stored_bytes,
    )


def simulated_sample_chunk(offset: int, length: int, channel: int) -> np.ndarray:
    """Deterministic int16 pattern used when no digitizer is attached.

    Sample ``i`` on channel ``c`` is ``((i + 17*c) % 251) - 125``.
    """
    i0 = int(offset)
    n = int(length)
    if n < 0:
        n = 0
    idx = np.arange(i0, i0 + n, dtype=np.int64)
    codes = ((idx + 17 * int(channel)) % 251) - 125
    return codes.astype("<i2", copy=False)


def iter_sample_chunks(n_samples: int, chunk_samples: int, alignment: int):
    alignment = max(1, int(alignment))
    chunk = align_down(int(chunk_samples), alignment)
    if chunk < alignment:
        chunk = alignment
    offset = 0
    n = int(n_samples)
    while offset < n:
        length = min(chunk, n - offset)
        yield offset, length
        offset += length


def _unlink_quiet(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


# ``%.10g`` amplitude plus a comma, newline, and a few spare characters.
# The index width is added on top. This bounds the CSV for the disk check.
_CSV_AMPLITUDE_BUDGET = 24
_CSV_HEADER = "sample,amplitude\n"
# Samples per call into libbulk_csv.so. Stop is checked between calls.
_CSV_WRITE_ROWS = 1_048_576


def csv_storage_bytes(n_samples: int, n_channels: int) -> int:
    """Upper bound on the CSV bytes for this many samples and channels."""
    n = max(0, int(n_samples))
    channels = max(0, int(n_channels))
    digits = len(str(max(0, n - 1)))
    row = digits + 1 + _CSV_AMPLITUDE_BUDGET + 1
    return channels * (len(_CSV_HEADER.encode("ascii")) + n * row)


def codes_to_volts(
    codes,
    sample_offset,
    sample_resolution,
    input_range_mv,
    dc_offset_mv,
) -> np.ndarray:
    """Digitizer codes to volts. Same scale as the live-view plot.

    ``((sample_offset - code) / sample_resolution) * (input_range_mv / 2000)
    + dc_offset_mv / 1000``.
    """
    samples = np.asarray(codes, dtype=np.float64).reshape(-1)
    try:
        resolution = float(sample_resolution)
    except (TypeError, ValueError):
        resolution = 1.0
    if resolution == 0.0:
        resolution = 1.0
    try:
        offset = float(sample_offset)
    except (TypeError, ValueError):
        offset = 0.0
    try:
        scale = float(input_range_mv) / 2000.0
    except (TypeError, ValueError):
        scale = 1.0
    try:
        dc = float(dc_offset_mv) / 1000.0
    except (TypeError, ValueError):
        dc = 0.0
    return ((offset - samples) / resolution) * scale + dc


def _scale_for_channel(plan: BulkPlan, extra: Optional[dict], channel: int):
    """(sample_offset, sample_resolution, input_range_mv, dc_offset_mv)."""
    info = extra or {}
    sample_offset = info.get("sample_offset", 0)
    sample_resolution = info.get("sample_resolution", -32768)
    dc_map = info.get("dc_offset_mv") or {}
    dc = 0
    if isinstance(dc_map, dict):
        if str(channel) in dc_map:
            dc = dc_map[str(channel)]
        elif channel in dc_map:
            dc = dc_map[channel]
    range_mv = plan.input_range_mv
    ranges = info.get("channel_input_range_mv")
    if isinstance(ranges, dict):
        if str(channel) in ranges:
            range_mv = ranges[str(channel)]
        elif channel in ranges:
            range_mv = ranges[channel]
    return sample_offset, sample_resolution, range_mv, dc


def read_int16_record(
    n_samples: int,
    read_chunk: Callable[[int, int], np.ndarray],
    *,
    chunk_samples: int = TRANSFER_CHUNK_SAMPLES,
    alignment: int = DEPTH_INCREMENT,
    stop_check: Optional[Callable[[], bool]] = None,
    on_samples: Optional[Callable[[int], None]] = None,
) -> np.ndarray:
    """DMA one channel into a single int16 array."""
    n = int(n_samples)
    out = np.empty(n, dtype="<i2")
    written = 0
    for offset, length in iter_sample_chunks(n, chunk_samples, alignment):
        if stop_check is not None and stop_check():
            raise BulkStopped()
        raw = np.asarray(read_chunk(offset, length)).reshape(-1)
        samples = np.ascontiguousarray(raw, dtype="<i2")
        if samples.size != length:
            raise RuntimeError(
                f"Expected {length} samples at offset {offset}, "
                f"got {samples.size}."
            )
        out[offset:offset + length] = samples
        written += length
        if on_samples is not None:
            on_samples(written)
    return out


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while len(view) > 0:
        wrote = os.write(fd, view)
        if wrote <= 0:
            raise OSError("Failed to write bulk CSV data")
        view = view[wrote:]


def write_csv_file(
    path: str,
    codes: np.ndarray,
    scale,
    *,
    stop_check: Optional[Callable[[], bool]] = None,
    on_samples: Optional[Callable[[int], None]] = None,
    commit: bool = True,
) -> str:
    """Write ``sample,amplitude`` CSV. Amplitude is volts. Sample starts at 0.

    ``codes`` is the whole channel. ``libbulk_csv.so`` formats each chunk.
    Stop is checked between chunks, and a stop deletes the partial file.
    """
    from pathlib import Path

    from src.bulk_csv import write_rows

    final = Path(path)
    if final.parent and not final.parent.exists():
        final.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(final) + ".partial"
    samples = np.ascontiguousarray(np.asarray(codes, dtype="<i2").reshape(-1))
    sample_offset, sample_resolution, input_range_mv, dc_offset_mv = scale
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    fd = os.open(tmp, flags, 0o644)
    try:
        try:
            _write_all(fd, _CSV_HEADER.encode("ascii"))
            n = int(samples.size)
            step = _CSV_WRITE_ROWS
            for start in range(0, n, step):
                if stop_check is not None and stop_check():
                    raise BulkStopped()
                end = min(start + step, n)
                write_rows(
                    fd,
                    samples[start:end],
                    start,
                    sample_offset,
                    sample_resolution,
                    input_range_mv,
                    dc_offset_mv,
                )
                if on_samples is not None:
                    on_samples(end)
            os.fsync(fd)
        finally:
            os.close(fd)
        if commit:
            os.replace(tmp, path)
            return path
        return tmp
    except BaseException:
        _unlink_quiet(tmp)
        raise


def write_int16_file(
    path: str,
    n_samples: int,
    read_chunk: Callable[[int, int], np.ndarray],
    *,
    chunk_samples: int = TRANSFER_CHUNK_SAMPLES,
    alignment: int = DEPTH_INCREMENT,
    stop_check: Optional[Callable[[], bool]] = None,
    on_samples: Optional[Callable[[int], None]] = None,
    commit: bool = True,
) -> str:
    """Write raw little-endian int16. Returns the path that holds the bytes.

    With ``commit`` false, the bytes stay in ``path + '.partial'`` so a
    multi-channel capture can publish every file together.
    """
    from pathlib import Path

    final = Path(path)
    if final.parent and not final.parent.exists():
        final.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(final) + ".partial"
    written = 0
    try:
        with open(tmp, "wb", buffering=1024 * 1024) as handle:
            for offset, length in iter_sample_chunks(n_samples, chunk_samples, alignment):
                if stop_check is not None and stop_check():
                    raise BulkStopped()
                raw = np.asarray(read_chunk(offset, length)).reshape(-1)
                samples = np.ascontiguousarray(raw, dtype="<i2")
                if samples.size != length:
                    raise RuntimeError(
                        f"Expected {length} samples at offset {offset}, "
                        f"got {samples.size}."
                    )
                handle.write(samples.tobytes())
                written += length
                if on_samples is not None:
                    on_samples(written)
            handle.flush()
            os.fsync(handle.fileno())
        if commit:
            os.replace(tmp, path)
            return path
        return tmp
    except BaseException:
        _unlink_quiet(tmp)
        raise


def build_metadata(plan: BulkPlan, *, simulated: bool, extra: Optional[dict] = None) -> dict:
    csv = plan.save_format == BULK_SAVE_FORMAT_CSV
    meta = {
        "format": "interferomatic-bulk-csv" if csv else "interferomatic-bulk-int16",
        "save_format": plan.save_format,
        "dtype": "csv" if csv else "int16",
        "sample_bytes": plan.sample_bytes,
        "sample_rate_hz": plan.sample_rate,
        "samples_per_channel": plan.samples_per_channel,
        "duration_s": plan.duration_s,
        "channels": list(plan.channels),
        "files": {str(ch): plan.paths[ch] for ch in plan.channels},
        "input_range_mv": plan.input_range_mv,
        "total_bytes": plan.total_bytes,
        "output_bytes": plan.output_bytes,
        "limit": plan.limit,
        "unit": plan.unit,
        "mode_channels": plan.mode_channels,
        "onboard_memory_samples": plan.memory_samples,
        "simulated": bool(simulated),
        "volts": (
            "((sample_offset - code) / sample_resolution) * "
            "(input_range_mv / 2000) + dc_offset_mv / 1000"
        ),
    }
    if csv:
        meta["columns"] = ["sample", "amplitude"]
        meta["amplitude"] = "volts"
    else:
        meta["byte_order"] = "little"
    if extra:
        for key, value in extra.items():
            if key not in meta:
                meta[key] = _json_safe(value)
    return meta


def _json_safe(value):
    """Turn driver scalars (including numpy) into JSON values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return float(value)
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _json_safe(item())
        except Exception:
            pass
    return str(value)


def _write_json(path: str, payload: dict) -> None:
    from pathlib import Path

    dest = Path(path)
    if dest.parent and not dest.parent.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def ensure_free_space(plan: BulkPlan) -> None:
    """Raise when the destination disk cannot hold this record.

    New bytes are written beside any file already at the destination, so
    free space has to cover the whole record before that file is replaced.
    """
    from pathlib import Path

    first = Path(plan.paths[plan.channels[0]])
    probe = first.parent
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    try:
        free = int(shutil.disk_usage(probe).free)
    except OSError as exc:
        raise BulkLimitError(f"Could not check free space for {first}: {exc}") from exc
    # A megabyte of headroom covers the sidecar and the last filesystem blocks.
    # CSV text is larger than the raw capture, so use the format's own size.
    payload = int(plan.output_bytes or plan.total_bytes)
    needed = payload + _MB
    if free < needed:
        kind = "CSV" if plan.save_format == BULK_SAVE_FORMAT_CSV else "record"
        raise BulkLimitError(
            f"Not enough free disk space for this {kind}. "
            f"Need {format_bytes(needed)} and {format_bytes(free)} is free on {probe}."
        )


def write_bulk_files(
    plan: BulkPlan,
    read_chunk: Callable[[int, int, int], np.ndarray],
    *,
    stop_check: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[..., None]] = None,
    simulated: bool = False,
    extra_meta: Optional[dict] = None,
    chunk_samples: int = TRANSFER_CHUNK_SAMPLES,
) -> BulkPlan:
    """Write every channel, then the sidecar. A stop deletes the new files.

    ``read_chunk(channel, offset, length)`` returns that many int16 codes.
    ``on_progress(samples_done, samples_total, channel, stage)`` fires as
    samples move. ``stage`` is ``"writing"`` for a raw file. CSV first
    reads the whole channel (``"reading"``), then writes the text.

    CSV loads one channel into memory. ``libbulk_csv.so`` then writes
    ``sample,amplitude`` with the sample index starting at 0.
    """
    ensure_free_space(plan)
    partials = []
    replaced = []
    meta_tmp = plan.meta_path + ".partial"
    csv = plan.save_format == BULK_SAVE_FORMAT_CSV
    try:
        base_samples = 0
        n = plan.samples_per_channel
        total_samples = n * len(plan.channels)
        for ch in plan.channels:
            final = plan.paths[ch]

            def report(done, stage, _base=base_samples, _ch=ch):
                if on_progress is not None:
                    on_progress(_base + done, total_samples, _ch, stage)

            if csv:
                codes = read_int16_record(
                    n,
                    lambda offset, length, _ch=ch: read_chunk(_ch, offset, length),
                    chunk_samples=chunk_samples,
                    alignment=plan.depth_increment,
                    stop_check=stop_check,
                    on_samples=lambda done, _ch=ch: report(done, "reading"),
                )
                tmp = write_csv_file(
                    final,
                    codes,
                    _scale_for_channel(plan, extra_meta, ch),
                    stop_check=stop_check,
                    on_samples=lambda done, _ch=ch: report(done, "writing"),
                    commit=False,
                )
                del codes
            else:
                tmp = write_int16_file(
                    final,
                    n,
                    lambda offset, length, _ch=ch: read_chunk(_ch, offset, length),
                    chunk_samples=chunk_samples,
                    alignment=plan.depth_increment,
                    stop_check=stop_check,
                    on_samples=lambda done, _ch=ch: report(done, "writing"),
                    commit=False,
                )
            partials.append((tmp, final))
            base_samples += n
        _write_json(
            meta_tmp,
            build_metadata(plan, simulated=simulated, extra=extra_meta),
        )
        for tmp, final in partials:
            os.replace(tmp, final)
            replaced.append(final)
        os.replace(meta_tmp, plan.meta_path)
    except BaseException:
        for tmp, _final in partials:
            _unlink_quiet(tmp)
        for final in replaced:
            _unlink_quiet(final)
        _unlink_quiet(meta_tmp)
        raise
    return plan
