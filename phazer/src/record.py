"""Load an Interferomatic bulk record into IEEE binary128 volts.

Raw files are little-endian int16 with no header. A sibling
``<name>.bulk.json`` carries the sample rate and the digitizer scale.
The whole file is read into memory, then every code is converted to
IEEE binary128 volts with the same formula Interferomatic uses:

    ((sample_offset - code) / sample_resolution) * (input_range_mv / 2000)
    + dc_offset_mv / 1000
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from src.ldfilter import FLOAT, RunState, codes_to_volts

# Gage InputRange is millivolts peak-to-peak. 2000 means ±1 V.
_DEFAULT_RANGE_MV = 2000.0
_DEFAULT_OFFSET = -1.0
_DEFAULT_RESOLUTION = -32768.0
_DEFAULT_RATE_HZ = 100_000_000.0


class RecordError(ValueError):
    """The bulk file or its sidecar cannot be opened as a record."""


@dataclass(frozen=True)
class BulkInfo:
    """What a file is, before the samples are converted."""

    path: Path
    n_samples: int
    sample_rate_hz: float
    sample_offset: float
    sample_resolution: float
    input_range_mv: float
    dc_offset_mv: float
    channel: int
    channels: tuple[int, ...]
    files: dict[int, Path]
    simulated: bool
    assumed_scale: bool

    @property
    def duration_s(self) -> float:
        rate = float(self.sample_rate_hz)
        if rate <= 0.0:
            return 0.0
        return self.n_samples / rate

    @property
    def full_scale_volts(self) -> float:
        """Peak voltage the codes can reach. 2000 mV pk-pk is 1 V."""
        return abs(float(self.input_range_mv)) / 2000.0


@dataclass
class BulkRecord:
    """One channel, resident as IEEE binary128 volts."""

    info: BulkInfo
    volts: np.ndarray
    sample_rate_hz: float

    @property
    def n_samples(self) -> int:
        return int(self.volts.size)

    @property
    def duration_s(self) -> float:
        rate = float(self.sample_rate_hz)
        if rate <= 0.0:
            return 0.0
        return self.n_samples / rate


def sidecar_path(path: Path) -> Path:
    """``name.bin`` → ``name.bin.bulk.json``, matching Interferomatic."""
    return Path(str(path) + ".bulk.json")


def _as_float(value, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not np.isfinite(number):
        return float(default)
    return number


def _as_int(value, default: int) -> int:
    try:
        if isinstance(value, bool):
            return int(default)
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _lookup(mapping, channel: int, default: float) -> float:
    if not isinstance(mapping, dict):
        return float(default)
    if str(channel) in mapping:
        return _as_float(mapping[str(channel)], default)
    if channel in mapping:
        return _as_float(mapping[channel], default)
    return float(default)


def _read_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RecordError(f"Could not read {path.name}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RecordError(f"{path.name} is not a bulk sidecar.")
    return payload


def inspect_bulk(path: str | Path) -> BulkInfo:
    """Read the sidecar and check the file size. Does not load samples."""
    data_path = Path(path).expanduser()
    if not data_path.is_file():
        raise RecordError(f"File not found: {data_path}")
    try:
        nbytes = data_path.stat().st_size
    except OSError as exc:
        raise RecordError(f"Could not stat {data_path}: {exc}") from exc
    if nbytes % 2 != 0:
        raise RecordError(
            f"{data_path.name} is {nbytes} bytes. A raw bulk file is "
            "little-endian int16, so the length has to be even."
        )

    meta_path = sidecar_path(data_path)
    assumed = not meta_path.is_file()
    meta: dict = {} if assumed else _read_json(meta_path)
    if meta:
        kind = str(meta.get("format") or "")
        if "csv" in kind or str(meta.get("dtype") or "").lower() == "csv":
            raise RecordError(
                "This sidecar describes a CSV bulk file. "
                "Phazer reads the raw int16 file from Collect Bulk Data."
            )
        order = str(meta.get("byte_order") or "little").lower()
        if order not in ("little", "le"):
            raise RecordError(f"Unsupported byte order: {order}")

    file_samples = nbytes // 2
    declared = _as_int(meta.get("samples_per_channel"), file_samples) if meta else file_samples
    if meta and declared != file_samples:
        raise RecordError(
            f"{data_path.name} holds {file_samples} int16 samples, "
            f"but the sidecar says {declared}."
        )

    files: dict[int, Path] = {}
    raw_files = meta.get("files") if isinstance(meta.get("files"), dict) else {}
    for key, value in raw_files.items():
        channel = _as_int(key, 0)
        if channel < 1 or not isinstance(value, str) or not value.strip():
            continue
        files[channel] = Path(value)

    channels_raw = meta.get("channels")
    if isinstance(channels_raw, list) and channels_raw:
        channels = tuple(sorted({_as_int(ch, 0) for ch in channels_raw if _as_int(ch, 0) >= 1}))
    elif files:
        channels = tuple(sorted(files))
    else:
        channels = (1,)
    if not channels:
        channels = (1,)

    opened = data_path.resolve()
    channel = channels[0]
    for candidate, file_path in files.items():
        try:
            if file_path.expanduser().resolve() == opened:
                channel = candidate
                break
        except OSError:
            continue
    if channel not in channels:
        channel = channels[0]

    rate = _as_float(meta.get("sample_rate_hz"), _DEFAULT_RATE_HZ) if meta else _DEFAULT_RATE_HZ
    if rate <= 0.0:
        rate = _DEFAULT_RATE_HZ
    offset = _as_float(meta.get("sample_offset"), _DEFAULT_OFFSET) if meta else _DEFAULT_OFFSET
    resolution = (
        _as_float(meta.get("sample_resolution"), _DEFAULT_RESOLUTION)
        if meta
        else _DEFAULT_RESOLUTION
    )
    if resolution == 0.0:
        resolution = _DEFAULT_RESOLUTION
    range_mv = _as_float(meta.get("input_range_mv"), _DEFAULT_RANGE_MV) if meta else _DEFAULT_RANGE_MV
    range_mv = _lookup(meta.get("channel_input_range_mv"), channel, range_mv)
    if range_mv == 0.0:
        range_mv = _DEFAULT_RANGE_MV
    dc = _lookup(meta.get("dc_offset_mv"), channel, 0.0)

    return BulkInfo(
        path=data_path,
        n_samples=file_samples,
        sample_rate_hz=rate,
        sample_offset=offset,
        sample_resolution=resolution,
        input_range_mv=range_mv,
        dc_offset_mv=dc,
        channel=channel,
        channels=channels,
        files=files,
        simulated=bool(meta.get("simulated")) if meta else False,
        assumed_scale=assumed,
    )


def load_bulk(info: BulkInfo, state: RunState | None = None, stage=None) -> BulkRecord:
    """Read every sample and convert it to binary128 volts."""
    if stage is not None:
        stage("Reading")
    codes = np.fromfile(info.path, dtype="<i2")
    if codes.size != info.n_samples:
        raise RecordError(
            f"Read {codes.size} samples from {info.path.name}, "
            f"expected {info.n_samples}."
        )
    if state is not None:
        state.throw_if_cancelled()
    if stage is not None:
        stage("Converting to binary128")
    volts = np.empty(codes.size, dtype=FLOAT)
    codes_to_volts(
        codes,
        volts,
        info.sample_offset,
        info.sample_resolution,
        info.input_range_mv,
        info.dc_offset_mv,
        state,
    )
    del codes
    return BulkRecord(info=info, volts=volts, sample_rate_hz=float(info.sample_rate_hz))


def window_indices(t0: float, t1: float, n: int, sample_rate_hz: float) -> tuple[int, int]:
    """Sample range covering ``[t0, t1]`` seconds, clipped to the record."""
    if n <= 0:
        return 0, 0
    rate = float(sample_rate_hz)
    if not np.isfinite(rate) or rate <= 0.0:
        rate = 1.0
    lo = min(float(t0), float(t1))
    hi = max(float(t0), float(t1))
    if not np.isfinite(lo) or not np.isfinite(hi):
        return 0, n
    i0 = int(np.floor(lo * rate))
    i1 = int(np.ceil(hi * rate)) + 1
    if i0 < 0:
        i0 = 0
    if i1 > n:
        i1 = n
    if i1 < i0:
        i1 = i0
    return i0, i1


def slice_overview(
    index: np.ndarray,
    volts: np.ndarray,
    i0: int,
    i1: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip a monotonic min/max overview to sample indices ``[i0, i1)``."""
    if index.size == 0 or volts.size == 0:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )
    left = int(np.searchsorted(index, i0, side="left"))
    right = int(np.searchsorted(index, max(i0, i1 - 1), side="right"))
    if right <= left:
        mid = min(left, index.size - 1)
        return index[mid:mid + 1].copy(), volts[mid:mid + 1].copy()
    return index[left:right].copy(), volts[left:right].copy()


_CHANNEL_SUFFIX = re.compile(r"^(?P<base>.*)_CH(?P<ch>\d+)$")


def resolve_channel_path(info: BulkInfo, channel: int) -> Path | None:
    """Find the raw file for ``channel``.

    The sidecar's stored path wins when that file is still there. Collect
    Bulk Data also names siblings ``<stem>_CH<n>``. A capture that was moved
    keeps those names next to the file that was opened, even when the path
    written into the sidecar is stale. Opening ``stem_CH1.bin`` still finds
    ``stem_CH2.bin``.
    """
    channel = int(channel)
    listed = info.files.get(channel)
    if listed is not None:
        candidate = Path(listed).expanduser()
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            pass
    path = info.path
    names = [f"{path.stem}_CH{channel}{path.suffix}"]
    match = _CHANNEL_SUFFIX.fullmatch(path.stem)
    if match:
        names.append(f"{match.group('base')}_CH{channel}{path.suffix}")
    seen = set()
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        sibling = path.with_name(name)
        try:
            if sibling.is_file():
                return sibling
        except OSError:
            continue
    try:
        if channel == int(info.channel) and path.is_file():
            return path
    except OSError:
        return None
    return None


def retarget(info: BulkInfo, channel: int) -> BulkInfo:
    """Same scale and rate, aimed at another channel's file."""
    path = resolve_channel_path(info, channel)
    if path is None:
        raise RecordError(f"No file found for channel {int(channel)}.")
    try:
        if path.resolve() == info.path.resolve():
            return info
    except OSError:
        pass
    if sidecar_path(path).is_file():
        return inspect_bulk(path)
    try:
        nbytes = path.stat().st_size
    except OSError as exc:
        raise RecordError(f"Could not stat {path}: {exc}") from exc
    if nbytes % 2 != 0:
        raise RecordError(
            f"{path.name} is {nbytes} bytes. A raw bulk file is "
            "little-endian int16, so the length has to be even."
        )
    return replace(info, path=path, n_samples=nbytes // 2, channel=int(channel))
