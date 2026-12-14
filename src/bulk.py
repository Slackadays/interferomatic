"""Plan and write a single deep-memory bulk record.

The Razor keeps one continuous acquisition in onboard memory, then the
host DMAs it to disk. Memory is 8 gigasamples, shared across the channels
the acquisition mode turns on (1, 2, or 4). At 100 MS/s that is 80 seconds
on one channel, which is 16 GB of 16-bit samples.

MB and GB limits are decimal (1 GB = 1e9 bytes) and count the raw file
bytes of every saved channel together. Seconds and minutes are the length
of the record on each channel.

The sample file is little-endian int16 with no header. A sibling
``.bulk.json`` records the rate and the scale that turns codes into volts.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from src.config import BULK_UNITS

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
        status["bytes_total"] = int(plan.total_bytes)
        status["duration_s"] = float(plan.duration_s)
        status["paths"] = [plan.paths[ch] for ch in plan.channels]
        status["meta_path"] = plan.meta_path
    status.update(extra)
    return status


def acquisition_channel_count(channels: Sequence[int]) -> int:
    """How many channels the Gage mode enables.

    Memory is split equally across those channels. This follows the same
    highest-channel rule as ``live_view._mode_for_channels``: channel 1 is
    single, channel 2 is dual, channel 3 or 4 is quad.
    """
    enabled = [int(c) for c in channels]
    if not enabled:
        raise BulkLimitError("Enable at least one channel before starting.")
    highest = max(enabled)
    if highest <= 1:
        return 1
    if highest <= 2:
        return 2
    return 4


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
    return (
        f"{format_duration(plan.duration_s)} at {format_sample_rate(plan.sample_rate)}, "
        f"{plan.samples_per_channel} samples/channel, "
        f"{format_bytes(plan.total_bytes)} raw int16, "
        f"channel {channels} → {names}"
    )


def completion_message(plan: BulkPlan, *, simulated: bool) -> str:
    names = ", ".join(plan.paths[ch] for ch in plan.channels)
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
    *,
    memory_samples: int = ONBOARD_MEMORY_SAMPLES,
    sample_bytes: int = SAMPLE_BYTES,
    depth_increment: int = DEPTH_INCREMENT,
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

    mode_channels = acquisition_channel_count(saved)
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

    return BulkPlan(
        channels=saved,
        mode_channels=mode_channels,
        sample_rate=rate,
        samples_per_channel=samples,
        sample_bytes=int(sample_bytes),
        duration_s=samples / float(rate),
        total_bytes=samples * int(sample_bytes) * len(saved),
        paths=output_paths(save_path, saved),
        meta_path=metadata_path(save_path),
        input_range_mv=range_mv,
        limit=amount,
        unit=unit,
        depth_increment=int(depth_increment),
        memory_samples=int(memory_samples),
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
    meta = {
        "format": "interferomatic-bulk-int16",
        "dtype": "int16",
        "byte_order": "little",
        "sample_bytes": plan.sample_bytes,
        "sample_rate_hz": plan.sample_rate,
        "samples_per_channel": plan.samples_per_channel,
        "duration_s": plan.duration_s,
        "channels": list(plan.channels),
        "files": {str(ch): plan.paths[ch] for ch in plan.channels},
        "input_range_mv": plan.input_range_mv,
        "total_bytes": plan.total_bytes,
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
    needed = int(plan.total_bytes) + _MB
    if free < needed:
        raise BulkLimitError(
            f"Not enough free disk space for this record. "
            f"Need {format_bytes(needed)} and {format_bytes(free)} is free on {probe}."
        )


def write_bulk_files(
    plan: BulkPlan,
    read_chunk: Callable[[int, int, int], np.ndarray],
    *,
    stop_check: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[[int, int, int], None]] = None,
    simulated: bool = False,
    extra_meta: Optional[dict] = None,
    chunk_samples: int = TRANSFER_CHUNK_SAMPLES,
) -> BulkPlan:
    """Write every channel, then the sidecar. A stop deletes the new files.

    ``read_chunk(channel, offset, length)`` returns that many int16 codes.
    ``on_progress(bytes_written, bytes_total, channel)`` fires after each chunk.
    """
    ensure_free_space(plan)
    partials = []
    replaced = []
    meta_tmp = plan.meta_path + ".partial"
    try:
        base_bytes = 0
        for ch in plan.channels:
            final = plan.paths[ch]

            def on_samples(n_written, _base=base_bytes, _ch=ch):
                if on_progress is not None:
                    on_progress(
                        _base + n_written * plan.sample_bytes,
                        plan.total_bytes,
                        _ch,
                    )

            tmp = write_int16_file(
                final,
                plan.samples_per_channel,
                lambda offset, length, _ch=ch: read_chunk(_ch, offset, length),
                chunk_samples=chunk_samples,
                alignment=plan.depth_increment,
                stop_check=stop_check,
                on_samples=on_samples,
                commit=False,
            )
            partials.append((tmp, final))
            base_bytes += plan.bytes_per_channel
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
