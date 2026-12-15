"""Filter design and zero-phase application in 128-bit floats."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from src.filters import (
    FilterError,
    TransformSettings,
    apply_transforms,
    bell_note,
    design_bell,
    design_butterworth,
    design_iir,
    filtfilt_into,
    hilbert_envelope,
    iir_note,
    plan_transforms,
    response,
    snap_slope,
)
from src.ldfilter import (
    FLOAT,
    dft,
    from_float64,
    holds_113,
    mant_dig,
    one_bytes,
    pi_q,
    store_q,
    to_float64,
)


def _db(value) -> float:
    return float(20 * np.log10(abs(value)))


def test_slope_snaps_to_the_family_step():
    assert snap_slope("Butterworth", 20) == (3, 18)
    assert snap_slope("Bessel", 24) == (4, 24)
    assert snap_slope("Linkwitz-Riley", 20) == (4, 24)
    assert snap_slope("Linkwitz-Riley", 6) == (2, 12)
    assert snap_slope("Butterworth", 1000)[0] == 16


def test_butterworth_is_minus_3_db_at_the_cutoff():
    sos = design_butterworth(4, 1000, "low", 8000)
    assert _db(response(sos, 0, 8000)) == pytest.approx(0.0, abs=1e-4)
    assert _db(response(sos, 1000, 8000)) == pytest.approx(-3.0103, abs=0.05)
    assert _db(response(sos, 3000, 8000)) < -20

    high = design_butterworth(4, 1000, "high", 8000)
    assert abs(response(high, 0, 8000)) < 1e-6
    assert _db(response(high, 1000, 8000)) == pytest.approx(-3.0103, abs=0.05)


def test_butterworth_matches_scipy_where_float64_is_comfortable():
    ours = design_butterworth(4, 1000, "low", 8000)
    ref = signal.butter(4, 1000, btype="low", fs=8000, output="sos")
    for freq in (100, 500, 1000, 2000, 3000):
        got = abs(response(ours, freq, 8000))
        _w, expected = signal.sosfreqz(ref, worN=[freq], fs=8000)
        assert got == pytest.approx(abs(expected[0]), rel=1e-4, abs=1e-6)


def test_low_cutoff_at_100_megasamples_stays_on_the_3_db_point():
    """A 10 Hz corner at 100 MS/s is where float64 coefficients go soft."""
    sos = design_butterworth(2, 10, "low", 100_000_000)
    assert _db(response(sos, 0, 100_000_000)) == pytest.approx(0.0, abs=1e-3)
    assert _db(response(sos, 10, 100_000_000)) == pytest.approx(-3.0103, abs=0.05)
    high = design_butterworth(2, 10, "high", 100_000_000)
    assert _db(response(high, 10, 100_000_000)) == pytest.approx(-3.0103, abs=0.05)
    assert abs(response(high, 0, 100_000_000)) < 1e-4


def test_linkwitz_riley_is_minus_6_db_at_the_cutoff():
    sos = design_iir("Linkwitz-Riley", "Low pass", 24, 1000, 8000)
    assert _db(response(sos, 0, 8000)) == pytest.approx(0.0, abs=1e-3)
    assert _db(response(sos, 1000, 8000)) == pytest.approx(-6.0206, abs=0.1)
    high = design_iir("Linkwitz-Riley", "High pass", 24, 1000, 8000)
    assert _db(response(high, 1000, 8000)) == pytest.approx(-6.0206, abs=0.1)


def test_bessel_lowpass_passes_low_and_cuts_high():
    sos = design_iir("Bessel", "Low pass", 24, 1000, 8000)
    low = abs(response(sos, 100, 8000))
    high = abs(response(sos, 3000, 8000))
    assert low > 0.9
    assert high < low * 0.1


def test_bell_center_gain_survives_the_zero_phase_pass():
    fs = 10_000
    n = 20_000
    t = np.arange(n) / fs
    center = 1000.0
    tone = from_float64(np.sin(2 * np.pi * center * t))
    far = from_float64(np.sin(2 * np.pi * 100 * t))
    sos = design_bell(center, 2.0, 12.0, fs)
    assert sos is not None and sos.dtype == FLOAT

    def rms_ratio(source):
        out = np.empty_like(source)
        filtfilt_into(sos, source, out)
        sl = slice(n // 4, 3 * n // 4)
        got = np.sqrt(np.mean(to_float64(out[sl]) ** 2))
        ref = np.sqrt(np.mean(to_float64(source[sl]) ** 2))
        return got / ref

    assert 20 * np.log10(rms_ratio(tone)) == pytest.approx(12.0, abs=0.4)
    assert 20 * np.log10(rms_ratio(far)) == pytest.approx(0.0, abs=0.4)


def test_zero_bell_gain_is_skipped():
    assert design_bell(1000, 1, 0, 8000) is None


def test_filtfilt_matches_scipy_in_the_middle():
    fs = 8000
    sos64 = signal.butter(4, 500, btype="low", fs=fs, output="sos")
    sos = from_float64(sos64)
    rng = np.random.default_rng(0)
    source = from_float64(rng.standard_normal(4096))
    got = np.empty_like(source)
    filtfilt_into(sos, source, got)
    ref = signal.sosfiltfilt(sos64, to_float64(source))
    sl = slice(500, -500)
    np.testing.assert_allclose(to_float64(got[sl]), ref[sl], rtol=1e-6, atol=1e-8)


def test_highpass_removes_dc_and_keeps_a_tone():
    fs = 8000
    n = 8000
    t = np.arange(n) / fs
    source = from_float64(0.25 + 0.1 * np.sin(2 * np.pi * 400 * t))
    sos = design_butterworth(2, 40, "high", fs)
    out = np.empty_like(source)
    filtfilt_into(sos, source, out)
    sl = slice(n // 4, 3 * n // 4)
    body = to_float64(out[sl])
    assert abs(body.mean()) < 0.01
    amplitude = np.sqrt(2 * np.mean(body ** 2))
    assert amplitude == pytest.approx(0.1, rel=0.05)


def test_hilbert_envelope_tracks_amplitude_modulation():
    fs = 2000
    n = 8000
    t = np.arange(n) / fs
    mod = 1 + 0.5 * np.sin(2 * np.pi * 3 * t)
    source = from_float64(mod * np.sin(2 * np.pi * 80 * t))
    out = np.empty_like(source)
    hilbert_envelope(source, out, block=1024)
    sl = slice(n // 5, 4 * n // 5)
    rel = np.abs(to_float64(out[sl]) - mod[sl]) / mod[sl]
    assert float(np.max(rel)) < 0.05


def test_apply_runs_highpass_then_bell_then_envelope():
    fs = 4000.0
    n = 4000
    t = np.arange(n) / fs
    source = from_float64(0.2 + np.sin(2 * np.pi * 200 * t))
    settings = TransformSettings(
        bell=False,
        bell_hz=200,
        bell_q=1,
        bell_gain_db=0,
        iir=True,
        iir_mode="High pass",
        iir_family="Butterworth",
        iir_slope=12,
        iir_hz=20,
        hilbert=True,
        sample_rate_hz=fs,
    )
    out, envelope = apply_transforms(source, settings)
    assert envelope is True
    assert out.dtype == FLOAT
    body = to_float64(out[n // 4 : 3 * n // 4])
    assert body.mean() == pytest.approx(1.0, abs=0.15)
    assert body.min() > 0.5


def test_bad_cutoff_is_rejected():
    with pytest.raises(FilterError, match="Nyquist"):
        design_butterworth(2, 5000, "low", 8000)
    with pytest.raises(FilterError, match="Q"):
        design_bell(1000, 0, 6, 8000)
    settings = TransformSettings(
        bell=False,
        bell_hz=1_000_000,
        bell_q=1,
        bell_gain_db=6,
        iir=True,
        iir_mode="Low pass",
        iir_family="Butterworth",
        iir_slope=12,
        iir_hz=5000,
        hilbert=False,
        sample_rate_hz=8000,
    )
    with pytest.raises(FilterError, match="Nyquist"):
        plan_transforms(settings)
    silent = TransformSettings(
        bell=True,
        bell_hz=1000,
        bell_q=1,
        bell_gain_db=0,
        iir=False,
        iir_mode="Low pass",
        iir_family="Butterworth",
        iir_slope=12,
        iir_hz=100,
        hilbert=False,
        sample_rate_hz=8000,
    )
    with pytest.raises(FilterError, match="unchanged"):
        plan_transforms(silent)


def test_notes_mention_the_doubled_slope():
    text = iir_note("Butterworth", "High pass", 24, 1000)
    assert "48 dB/oct" in text
    assert "1000" in text
    bell = bell_note(1e6, 1, 6)
    assert "+6" in bell


def test_storage_is_ieee_binary128():
    assert mant_dig() == 113
    assert holds_113()
    assert one_bytes() == b"\x00" * 14 + b"\xff\x3f"
    assert FLOAT.itemsize == 16
    assert pi_q().text().startswith("3.1415926535897932384626433832795")


def _pack_real(values: np.ndarray) -> np.ndarray:
    packed = np.zeros(int(np.asarray(values).size) * 2, dtype=FLOAT)
    for index, value in enumerate(np.asarray(values, dtype=np.float64).ravel()):
        store_q(packed, 2 * index, float(value))
    return packed


def _unpack(packed: np.ndarray) -> np.ndarray:
    flat = to_float64(packed)
    return flat[0::2] + 1j * flat[1::2]


@pytest.mark.parametrize("n", [1, 2, 3, 6, 8, 9])
def test_dft_matches_numpy(n):
    rng = np.random.default_rng(n)
    values = rng.normal(size=n)
    packed = _pack_real(values)
    dft(packed, inverse=False)
    np.testing.assert_allclose(_unpack(packed), np.fft.fft(values), rtol=1e-12, atol=1e-12)
    dft(packed, inverse=True)
    back = _unpack(packed)
    np.testing.assert_allclose(back.real, values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(back.imag, 0, atol=1e-12)


def test_hilbert_matches_scipy_on_a_periodic_cosine():
    n = 64
    t = np.arange(n)
    source = np.cos(2 * np.pi * 5 * t / n)
    ref = np.abs(signal.hilbert(source))
    out = np.empty(n, dtype=FLOAT)
    hilbert_envelope(from_float64(source), out, block=n)
    np.testing.assert_allclose(to_float64(out), ref, rtol=1e-9, atol=1e-9)


def test_hilbert_matches_scipy_when_the_length_is_not_a_power_of_two():
    n = 48
    t = np.arange(n)
    source = np.cos(2 * np.pi * 5 * t / n)
    ref = np.abs(signal.hilbert(source))
    out = np.empty(n, dtype=FLOAT)
    hilbert_envelope(from_float64(source), out, block=n)
    np.testing.assert_allclose(to_float64(out), ref, rtol=1e-9, atol=1e-9)
