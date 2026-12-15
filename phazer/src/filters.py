"""Bell, high/low-pass, and Hilbert transforms in IEEE binary128.

Filters run forward and back (zero phase) so a later peak pick lines
up with the raw trace. Forward-and-back doubles the one-way slope and
doubles a bell's decibel gain, so the bell is designed at half the
requested gain and the slope note says what the trace actually gets.

Order of operations: high/low pass, then bell, then the Hilbert envelope.

Coefficient arithmetic stays in binary128. Bessel prototype poles come
from SciPy as ordinary floats, then the bilinear map is binary128.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from src.ldfilter import (
    FLOAT,
    CQ,
    Q,
    RunState,
    crossfade,
    hilbert_magnitude,
    load_q,
    odd_left,
    odd_right,
    pi_q,
    reverse,
    scale_array,
    sosfilt,
    store_q,
)

FAMILIES = ("Butterworth", "Bessel", "Linkwitz-Riley")
MODES = ("Low pass", "High pass")
_MAX_ORDER = 16


class FilterError(ValueError):
    """The requested filter cannot be designed or applied."""


@dataclass(frozen=True)
class TransformSettings:
    """What Apply should do. Frequencies are hertz."""

    bell: bool
    bell_hz: float
    bell_q: float
    bell_gain_db: float
    iir: bool
    iir_mode: str
    iir_family: str
    iir_slope: int
    iir_hz: float
    hilbert: bool
    sample_rate_hz: float

    @property
    def any_enabled(self) -> bool:
        return bool(self.bell or self.iir or self.hilbert)


def snap_slope(family: str, slope_db: int) -> tuple[int, int]:
    """Return ``(one_way_order, snapped_slope_db_per_octave)``.

    Butterworth and Bessel step by 6 dB/octave. Linkwitz-Riley steps by
    12 because it is two equal Butterworth stages. Order is capped at 16.
    """
    try:
        slope = int(slope_db)
    except (TypeError, ValueError) as exc:
        raise FilterError("Slope must be a whole number of dB/octave.") from exc
    if family == "Linkwitz-Riley":
        snapped = int(round(slope / 12.0) * 12)
        snapped = min(12 * (_MAX_ORDER // 2), max(12, snapped))
        return snapped // 6, snapped
    snapped = int(round(slope / 6.0) * 6)
    snapped = min(6 * _MAX_ORDER, max(6, snapped))
    return snapped // 6, snapped


def _hz(freq: float, fs: float, label: str) -> float:
    nyquist = float(fs) / 2.0
    try:
        value = float(freq)
    except (TypeError, ValueError) as exc:
        raise FilterError(f"{label} must be a frequency in hertz.") from exc
    if not np.isfinite(value) or value <= 0.0 or value >= nyquist:
        raise FilterError(
            f"{label} must be between 0 and {nyquist:g} Hz (the Nyquist frequency)."
        )
    return value


def _real(value) -> Q:
    if isinstance(value, CQ):
        return value.re
    if isinstance(value, Q):
        return value
    return Q(value)


def _as_poles(roots) -> list[CQ]:
    if isinstance(roots, list) and roots and isinstance(roots[0], CQ):
        return list(roots)
    values = np.asarray(roots).ravel()
    return [CQ(float(np.real(z)), float(np.imag(z))) for z in values]


def _split_analog(roots) -> tuple[list[CQ], list[CQ]]:
    """Conjugate pairs and real roots. Safe while roots are still O(1)."""
    pending = _as_poles(roots)
    used = [False] * len(pending)
    pairs = []
    reals = []
    for i, root in enumerate(pending):
        if used[i]:
            continue
        re = float(root.re)
        im = float(root.im)
        scale = max(1.0, abs(complex(re, im)))
        if abs(im) <= 1e-8 * scale:
            reals.append(root)
            used[i] = True
            continue
        match = None
        for j in range(i + 1, len(pending)):
            if used[j]:
                continue
            other = pending[j]
            if (
                abs(float(other.re) - re) <= 1e-6 * scale
                and abs(float(other.im) + im) <= 1e-6 * scale
            ):
                match = j
                break
        if match is None:
            raise FilterError("Could not pair a complex filter pole with its conjugate.")
        used[match] = True
        used[i] = True
        pairs.append(root)
    return pairs, reals


def _section_row(numerator, a1, a2) -> list[Q]:
    b0, b1, b2 = numerator
    return [_real(b0), _real(b1), _real(b2), Q(1), _real(a1), _real(a2)]


def _pack_sos(rows: list[list[Q]]) -> np.ndarray:
    sos = np.empty((len(rows), 6), dtype=FLOAT)
    flat = sos.reshape(-1)
    index = 0
    for row in rows:
        for value in row:
            store_q(flat, index, value)
            index += 1
    return sos


def _scale_leading(sos: np.ndarray, extra: Q) -> None:
    flat = sos.reshape(-1)
    for col in range(3):
        store_q(flat, col, load_q(flat, col) * extra)


def _sos_from_prototype(poles, prototype_gain, fc: float, btype: str, fs: float) -> np.ndarray:
    """Bilinear lowpass/highpass sections from analog prototype poles.

    Pairs are formed before the bilinear map. After that map, a low cutoff
    at 100 MS/s packs every pole next to z = 1 and a search would mix them.
    """
    pairs, reals = _split_analog(poles)
    wo = Q(2) * Q(fs) * (pi_q() * Q(fc) / Q(fs)).tan()
    fs2 = Q(2) * Q(fs)
    rows: list[list[Q]] = []

    def add_real(pole: CQ) -> None:
        if btype == "low":
            moved = pole * wo
            gain = wo / (fs2 - moved)
            digital = (fs2 + moved) / (fs2 - moved)
            # One zero at z = -1.
            rows.append(_section_row((gain, gain, Q(0)), -digital.re, Q(0)))
        elif btype == "high":
            gain = (Q(1) / (-pole)) * fs2 / (fs2 - (wo / pole))
            digital = (fs2 + (wo / pole)) / (fs2 - (wo / pole))
            # One zero at z = +1.
            rows.append(_section_row((gain, -gain, Q(0)), -digital.re, Q(0)))
        else:
            raise FilterError(f"Unknown filter mode: {btype}")

    def add_pair(pole: CQ) -> None:
        conj = pole.conj()
        if btype == "low":
            p1 = pole * wo
            p2 = conj * wo
            gain = (wo * wo) / ((fs2 - p1) * (fs2 - p2))
            d1 = (fs2 + p1) / (fs2 - p1)
            d2 = (fs2 + p2) / (fs2 - p2)
            # Two zeros at z = -1 → 1 + 2 z^-1 + z^-2.
            rows.append(
                _section_row((gain, gain * Q(2), gain), -(d1 + d2).re, (d1 * d2).re)
            )
        elif btype == "high":
            gain = (fs2 * fs2) / ((-pole) * (-conj) * (fs2 - (wo / pole)) * (fs2 - (wo / conj)))
            d1 = (fs2 + (wo / pole)) / (fs2 - (wo / pole))
            d2 = (fs2 + (wo / conj)) / (fs2 - (wo / conj))
            # Two zeros at z = +1 → 1 - 2 z^-1 + z^-2.
            rows.append(
                _section_row((gain, -(gain * Q(2)), gain), -(d1 + d2).re, (d1 * d2).re)
            )
        else:
            raise FilterError(f"Unknown filter mode: {btype}")

    for pole in pairs:
        add_pair(pole)
    for pole in reals:
        add_real(pole)
    if not rows:
        raise FilterError("Filter order is zero.")
    sos = _pack_sos(rows)
    extra = Q(float(np.real(np.asarray(prototype_gain))))
    _scale_leading(sos, extra)
    return sos


def _butter_poles(order: int) -> list[CQ]:
    poles = []
    denom = Q(2 * int(order))
    m = -int(order) + 1
    while m < int(order):
        theta = pi_q() * Q(m) / denom
        poles.append(-CQ(theta.cos(), theta.sin()))
        m += 2
    return poles


def design_butterworth(order: int, fc: float, btype: str, fs: float) -> np.ndarray:
    _hz(fc, fs, "Cutoff")
    return _sos_from_prototype(_butter_poles(int(order)), 1, fc, btype, fs)


def design_bessel(order: int, fc: float, btype: str, fs: float) -> np.ndarray:
    """Bessel with constant group delay. Prototype poles come from SciPy."""
    _hz(fc, fs, "Cutoff")
    zeros, poles, gain = signal.besselap(int(order), norm="phase")
    if np.asarray(zeros).size:
        raise FilterError("Expected a Bessel prototype with no finite zeros.")
    return _sos_from_prototype(poles, gain, fc, btype, fs)


def _flat_sos(sos: np.ndarray) -> np.ndarray:
    if (
        not isinstance(sos, np.ndarray)
        or sos.dtype != FLOAT
        or sos.ndim != 2
        or sos.shape[1] != 6
    ):
        raise FilterError("Internal filter coefficients have the wrong shape.")
    return np.ascontiguousarray(sos).reshape(-1)


def design_iir(family: str, mode: str, slope_db: int, fc: float, fs: float) -> np.ndarray:
    """One-way SOS for a high-pass or low-pass. The caller runs it twice."""
    if family not in FAMILIES:
        raise FilterError(f"Unknown filter family: {family}")
    if mode not in MODES:
        raise FilterError(f"Unknown filter mode: {mode}")
    fc = _hz(fc, fs, "Cutoff")
    order, _snapped = snap_slope(family, slope_db)
    btype = "high" if mode == "High pass" else "low"
    if family == "Linkwitz-Riley":
        half = order // 2
        if half < 1:
            raise FilterError("Linkwitz-Riley slope is too shallow.")
        once = design_butterworth(half, fc, btype, fs)
        sos = np.concatenate((once, once), axis=0)
    elif family == "Bessel":
        sos = design_bessel(order, fc, btype, fs)
    else:
        sos = design_butterworth(order, fc, btype, fs)
    _require_stable(sos)
    return np.ascontiguousarray(sos)


def design_bell(center_hz: float, q: float, gain_db: float, fs: float) -> np.ndarray | None:
    """Peaking EQ as one biquad.

    ``gain_db`` is the boost the user asked to see. The section is built
    at half of that, because forward-and-back doubles decibels.
    A gain of 0 returns None (the section would be a wire).
    """
    center_hz = _hz(center_hz, fs, "Bell center")
    try:
        q_value = float(q)
        gain = float(gain_db)
    except (TypeError, ValueError) as exc:
        raise FilterError("Bell Q and gain must be numbers.") from exc
    if not np.isfinite(q_value) or q_value <= 0.0:
        raise FilterError("Bell Q must be greater than 0.")
    if not np.isfinite(gain):
        raise FilterError("Bell gain must be a finite number of dB.")
    if abs(gain) < 1e-6:
        return None
    # One-way gain. filtfilt applies it twice.
    amplitude = Q(10) ** (Q(gain) / Q(80))
    if amplitude == 0:
        raise FilterError("Bell gain is too negative to design.")
    w0 = Q(2) * pi_q() * Q(center_hz) / Q(fs)
    alpha = w0.sin() / (Q(2) * Q(q_value))
    b0 = Q(1) + alpha * amplitude
    b1 = Q(-2) * w0.cos()
    b2 = Q(1) - alpha * amplitude
    a0 = Q(1) + alpha / amplitude
    a2 = Q(1) - alpha / amplitude
    sos = _pack_sos([[b0 / a0, b1 / a0, b2 / a0, Q(1), b1 / a0, a2 / a0]])
    _require_stable(sos)
    return sos


def _require_stable(sos: np.ndarray) -> None:
    """Jury test on each section, in binary128."""
    flat = _flat_sos(sos)
    for index in range(int(sos.shape[0])):
        a0 = load_q(flat, index * 6 + 3)
        a1 = load_q(flat, index * 6 + 4)
        a2 = load_q(flat, index * 6 + 5)
        if a0 == 0:
            raise FilterError("A filter section has a zero leading denominator.")
        first = a1 / a0
        second = a2 / a0
        if abs(second) >= 1 or abs(first) >= 1 + second:
            raise FilterError(
                "That cutoff is too extreme for this sample rate. "
                "The filter would be unstable. Move it away from 0 Hz "
                "and away from the Nyquist frequency, or use a shallower slope."
            )


def response(sos: np.ndarray, freq_hz: float, fs: float) -> complex:
    """Complex gain of a one-way SOS at ``freq_hz``, evaluated in binary128."""
    theta = Q(2) * pi_q() * Q(freq_hz) / Q(fs)
    z = CQ(theta.cos(), theta.sin())
    gain = CQ(1, 0)
    flat = _flat_sos(sos)
    for index in range(int(np.asarray(sos).shape[0])):
        b0 = load_q(flat, index * 6 + 0)
        b1 = load_q(flat, index * 6 + 1)
        b2 = load_q(flat, index * 6 + 2)
        a0 = load_q(flat, index * 6 + 3)
        a1 = load_q(flat, index * 6 + 4)
        a2 = load_q(flat, index * 6 + 5)
        zz = z * z
        num = zz * b0 + z * b1 + b2
        den = zz * a0 + z * a1 + a2
        gain = gain * (num / den)
    return complex(float(gain.re), float(gain.im))


def iir_note(family: str, mode: str, slope_db: int, fc_hz: float) -> str:
    order, slope = snap_slope(family, slope_db)
    if family == "Linkwitz-Riley":
        kind = f"Linkwitz-Riley {slope} dB/oct (two Butterworth stages)"
    elif family == "Bessel":
        kind = f"Bessel {slope} dB/oct, constant group delay"
    else:
        kind = f"Butterworth {slope} dB/oct (order {order})"
    if family == "Bessel":
        corner = (
            "The cutoff is the Bessel design frequency for constant group delay, "
            "not a −6 dB point."
        )
    else:
        corner = "A Butterworth or Linkwitz-Riley cutoff is about −6 dB on the trace."
    return (
        f"{mode}, {kind}, cutoff {fc_hz:g} Hz. "
        f"Forward and back keeps peaks lined up with the raw trace "
        f"and doubles the slope to {slope * 2} dB/oct. "
        f"{corner}"
    )


def bell_note(center_hz: float, q: float, gain_db: float) -> str:
    return (
        f"Bell at {center_hz:g} Hz, Q {q:g}, {gain_db:+g} dB at the center. "
        f"Forward and back, so the boost is what you set and the bell "
        f"is a little narrower than Q."
    )


def sosfilt_zi(sos: np.ndarray) -> np.ndarray:
    """Steady-state DF2T state for a unit step, per section. Shape (n, 2)."""
    flat = _flat_sos(sos)
    nsec = int(sos.shape[0])
    zi = np.zeros((nsec, 2), dtype=FLOAT)
    flat_zi = zi.reshape(-1)
    scale = Q(1)
    for index in range(nsec):
        b0 = load_q(flat, index * 6 + 0)
        b1 = load_q(flat, index * 6 + 1)
        b2 = load_q(flat, index * 6 + 2)
        a0 = load_q(flat, index * 6 + 3)
        a1 = load_q(flat, index * 6 + 4)
        a2 = load_q(flat, index * 6 + 5)
        if a0 == 0:
            raise FilterError("A filter section has a zero leading denominator.")
        b0, b1, b2 = b0 / a0, b1 / a0, b2 / a0
        a1, a2 = a1 / a0, a2 / a0
        denom = Q(1) + a1 + a2
        if denom == 0:
            raise FilterError("A filter section has no DC gain to initialize.")
        section_gain = (b0 + b1 + b2) / denom
        z1 = (b2 - a2 * section_gain) * scale
        z0 = (b1 - a1 * section_gain) * scale + z1
        store_q(flat_zi, index * 2, z0)
        store_q(flat_zi, index * 2 + 1, z1)
        scale = scale * section_gain
    return zi


def _count_zeros(flat: np.ndarray, nsec: int, column: int) -> int:
    count = 0
    for index in range(nsec):
        if load_q(flat, index * 6 + column) == 0:
            count += 1
    return count


def _pad_length(sos: np.ndarray, n: int) -> int:
    flat = _flat_sos(sos)
    nsec = int(sos.shape[0])
    ntaps = 2 * nsec + 1
    ntaps -= min(_count_zeros(flat, nsec, 2), _count_zeros(flat, nsec, 5))
    edge = ntaps * 3
    if n <= edge:
        edge = max(0, n - 1)
    return edge


def filtfilt_into(
    sos: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    state: RunState | None = None,
    label: str = "Filter",
    stage=None,
) -> None:
    """Zero-phase SOS filter. ``src`` and ``dst`` may be the same array."""
    if getattr(sos, "dtype", None) != FLOAT:
        raise ValueError("sos must be binary128.")
    sos = np.ascontiguousarray(sos)
    if getattr(src, "dtype", None) != FLOAT:
        raise ValueError("src must be binary128.")
    src = np.ascontiguousarray(src)
    n = int(src.size)
    if dst.dtype != FLOAT or not dst.flags["C_CONTIGUOUS"] or int(dst.size) != n:
        raise ValueError("dst must be a contiguous binary128 array of the same length.")
    if n == 0:
        return
    edge = _pad_length(sos, n)
    zi_unit = sosfilt_zi(sos)
    if edge == 0:
        if stage:
            stage(f"{label} (forward)")
        sosfilt(sos, src, dst, np.zeros((sos.shape[0], 2), dtype=FLOAT), state)
        reverse(dst)
        if stage:
            stage(f"{label} (back)")
        sosfilt(sos, dst, dst, np.zeros((sos.shape[0], 2), dtype=FLOAT), state)
        reverse(dst)
        return

    left = odd_left(src, edge)
    right = odd_right(src, edge)
    # Initial state matches SciPy: steady state of a step at the first
    # extended sample, then one continuous forward pass.
    zi = scale_array(zi_unit, load_q(left, 0))
    if stage:
        stage(f"{label} (forward)")
    hold = np.empty_like(left)
    sosfilt(sos, left, hold, zi, None)
    sosfilt(sos, src, dst, zi, state)
    hold_r = np.empty_like(right)
    sosfilt(sos, right, hold_r, zi, None)

    reverse(hold_r)
    reverse(dst)
    zi = scale_array(zi_unit, load_q(hold_r, 0))
    if stage:
        stage(f"{label} (back)")
    junk = np.empty_like(hold_r)
    sosfilt(sos, hold_r, junk, zi, None)
    sosfilt(sos, dst, dst, zi, state)
    reverse(dst)


def hilbert_envelope(
    src: np.ndarray,
    dst: np.ndarray,
    state: RunState | None = None,
    block: int = 1 << 22,
    stage=None,
) -> None:
    """Magnitude of the analytic signal, stored as binary128.

    A single binary128 FFT of a multi-hundred-megapoint record does not
    fit in memory. Blocks of ``block`` samples are transformed with a
    binary128 FFT and crossfaded. Records that fit in one block are one
    transform, with no crossfade.
    """
    n = int(src.size)
    if dst.dtype != FLOAT or not dst.flags["C_CONTIGUOUS"] or int(dst.size) != n:
        raise ValueError("dst must be a contiguous binary128 array of the same length.")
    if n == 0:
        return
    if stage:
        stage("Hilbert envelope")
    if state is not None:
        state.total = n
        state.done.value = 0
    if n <= block:
        view = src if src.flags["C_CONTIGUOUS"] else np.ascontiguousarray(src)
        hilbert_magnitude(view, dst, state)
        if state is not None:
            state.done.value = n
        return

    fade = max(1, int(block) // 8)
    hop = int(block) - fade
    pos = 0
    prev_tail = None
    while pos < n:
        if state is not None:
            state.throw_if_cancelled()
        end = min(n, pos + int(block))
        # Copy first. Later stages filter in place, and the next block
        # starts inside this window.
        seg = np.ascontiguousarray(src[pos:end]).copy()
        env = np.empty(int(seg.size), dtype=FLOAT)
        hilbert_magnitude(seg, env, state)
        last = end >= n
        seg_n = int(env.size)
        if prev_tail is None:
            write_to = seg_n if last else seg_n - fade
            dst[pos : pos + write_to] = env[:write_to]
            prev_tail = None if last else env[-fade:].copy()
        else:
            m = min(fade, seg_n, int(prev_tail.size))
            blended = np.empty(m, dtype=FLOAT)
            crossfade(blended, prev_tail[:m], env[:m])
            dst[pos : pos + m] = blended
            if last:
                if seg_n > m:
                    dst[pos + m : pos + seg_n] = env[m:]
            else:
                write_to = seg_n - fade
                if write_to > m:
                    dst[pos + m : pos + write_to] = env[m:write_to]
                prev_tail = env[-fade:].copy()
        if state is not None:
            state.done.value = end
        if last:
            break
        pos += hop


def plan_transforms(settings: TransformSettings) -> list[tuple]:
    """Decide the stages Apply will run.

    Designs every coefficient here, before a full-record array is allocated.
    Each entry is ``("filter", sos, label)`` or ``("hilbert",)``.
    """
    if not settings.any_enabled:
        raise FilterError("Enable a filter or the Hilbert transform, then apply.")
    fs = float(settings.sample_rate_hz)
    if not np.isfinite(fs) or fs <= 0.0:
        raise FilterError("Sample rate must be a positive number of hertz.")
    stages: list[tuple] = []
    if settings.iir:
        stages.append((
            "filter",
            design_iir(
                settings.iir_family,
                settings.iir_mode,
                settings.iir_slope,
                settings.iir_hz,
                fs,
            ),
            settings.iir_mode,
        ))
    if settings.bell:
        sos = design_bell(settings.bell_hz, settings.bell_q, settings.bell_gain_db, fs)
        if sos is not None:
            stages.append(("filter", sos, "Bell"))
    if settings.hilbert:
        stages.append(("hilbert",))
    if not stages:
        raise FilterError("Those settings leave the signal unchanged.")
    return stages


def apply_transforms(
    volts: np.ndarray,
    settings: TransformSettings,
    state: RunState | None = None,
    stage=None,
) -> tuple[np.ndarray, bool]:
    """Filter the whole record.

    Returns ``(processed binary128, envelope)``. ``envelope`` is true when
    the Hilbert magnitude replaced the waveform. The output array is
    allocated only after the coefficients are known to be usable.
    """
    stages = plan_transforms(settings)
    if state is not None:
        state.throw_if_cancelled()

    out = np.empty(volts.size, dtype=FLOAT)
    written = False
    for spec in stages:
        if spec[0] == "hilbert":
            source = out if written else volts
            hilbert_envelope(source, out, state, stage=stage)
            written = True
            continue
        _kind, sos, label = spec
        source = out if written else volts
        filtfilt_into(sos, source, out, state, label=label, stage=stage)
        written = True
    return out, bool(settings.hilbert)
