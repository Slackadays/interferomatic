"""Compile and call the binary128 filter used on a full bulk record.

Samples and coefficients are IEEE binary128 (113-bit significand), stored
as raw 16-byte values. NumPy has no arithmetic dtype for that format, so
``FLOAT`` is ``numpy.dtype('V16')`` and every operation goes through the
compiled kernel. A cast to float64 happens only in that kernel, for plots
and for checks. This is not ``numpy.float128`` (80-bit extended precision
on x86_64).
"""

from __future__ import annotations

import ctypes
import subprocess
import threading
from pathlib import Path

import numpy as np

FLOAT = np.dtype("V16")

_LOCK = threading.Lock()
_LIB = None
_PI = None


class Cancelled(Exception):
    """The user stopped a load or a transform before it finished."""


class RunState:
    """Counters shared with the C loops. The UI thread reads ``done``."""

    def __init__(self):
        self.done = ctypes.c_uint64(0)
        self.cancel = ctypes.c_int(0)
        self.total = 1

    @property
    def cancelled(self) -> bool:
        return self.cancel.value != 0

    def throw_if_cancelled(self) -> None:
        if self.cancelled:
            raise Cancelled()

    def fraction(self) -> float:
        total = self.total if self.total else 1
        return min(1.0, float(self.done.value) / float(total))


def _bind(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    u64 = ctypes.c_uint64
    pd = ctypes.POINTER(ctypes.c_uint64)
    pi = ctypes.POINTER(ctypes.c_int)
    lib.quad_mant_dig.argtypes = []
    lib.quad_mant_dig.restype = ctypes.c_int
    lib.quad_holds_113.argtypes = []
    lib.quad_holds_113.restype = ctypes.c_int
    lib.quad_one_bytes.argtypes = [vp]
    lib.quad_one_bytes.restype = None
    for name, args, rest in (
        ("q_set_f64", [vp, ctypes.c_double], None),
        ("q_get_f64", [vp], ctypes.c_double),
        ("q_copy", [vp, vp], None),
        ("q_add", [vp, vp, vp], None),
        ("q_sub", [vp, vp, vp], None),
        ("q_mul", [vp, vp, vp], None),
        ("q_div", [vp, vp, vp], None),
        ("q_neg", [vp, vp], None),
        ("q_abs", [vp, vp], None),
        ("q_sin", [vp, vp], None),
        ("q_cos", [vp, vp], None),
        ("q_tan", [vp, vp], None),
        ("q_acos", [vp, vp], None),
        ("q_pow", [vp, vp, vp], None),
        ("q_cmp", [vp, vp], ctypes.c_int),
        ("q_format", [vp, ctypes.c_char_p, ctypes.c_int], None),
        ("qc_set", [vp, vp, vp], None),
        ("qc_copy", [vp, vp], None),
        ("qc_real", [vp, vp], None),
        ("qc_imag", [vp, vp], None),
        ("qc_neg", [vp, vp], None),
        ("qc_conj", [vp, vp], None),
        ("qc_add", [vp, vp, vp], None),
        ("qc_sub", [vp, vp, vp], None),
        ("qc_mul", [vp, vp, vp], None),
        ("qc_div", [vp, vp, vp], None),
        ("qc_scale", [vp, vp, vp], None),
        ("f64_to_quad", [vp, vp, u64], None),
        ("quad_to_f64", [vp, vp, u64], None),
        ("q_odd_left", [vp, u64, vp], None),
        ("q_odd_right", [vp, u64, u64, vp], None),
        ("q_scale_array", [vp, vp, u64, vp], None),
        ("q_crossfade", [vp, vp, vp, u64], None),
        ("reverse_q", [vp, u64], None),
        ("minmax_decimate_q", [vp, u64, u64, vp, vp], u64),
        ("dft_q", [vp, u64, ctypes.c_int, pi], ctypes.c_int),
        ("hilbert_magnitude", [vp, vp, u64, pi], ctypes.c_int),
    ):
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = rest
    lib.i16_to_volts.argtypes = [
        vp,
        vp,
        u64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        pd,
        pi,
    ]
    lib.i16_to_volts.restype = ctypes.c_int
    lib.sosfilt_q.argtypes = [vp, ctypes.c_int, vp, vp, vp, u64, pd, pi]
    lib.sosfilt_q.restype = ctypes.c_int


def _build() -> ctypes.CDLL:
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        here = Path(__file__).resolve().parent
        source = here / "iir_ld.c"
        library = here / "libiir_ld.so"
        if not library.is_file() or library.stat().st_mtime < source.stat().st_mtime:
            tmp = library.with_suffix(".so.build")
            command = [
                "gcc",
                "-O3",
                "-std=gnu11",
                "-fPIC",
                "-shared",
                "-Wall",
                "-o",
                str(tmp),
                str(source),
                "-lquadmath",
                "-lm",
            ]
            try:
                subprocess.run(command, check=True, capture_output=True, text=True)
                tmp.replace(library)
            except FileNotFoundError as exc:
                raise RuntimeError("gcc is required to build Phazer's filter.") from exc
            except subprocess.CalledProcessError as exc:
                if tmp.is_file():
                    tmp.unlink()
                detail = (exc.stderr or exc.stdout or "").strip()
                raise RuntimeError(f"Could not build the filter library.\n{detail}") from exc
        lib = ctypes.CDLL(str(library))
        _bind(lib)
        if lib.quad_mant_dig() != 113 or not lib.quad_holds_113():
            raise RuntimeError("The filter library is not IEEE binary128.")
        one = ctypes.create_string_buffer(16)
        lib.quad_one_bytes(one)
        if bytes(one.raw) != b"\x00" * 14 + b"\xff\x3f":
            raise RuntimeError(
                "binary128 1.0 is not little-endian IEEE: " + bytes(one.raw).hex()
            )
        _LIB = lib
        return lib


def _lib() -> ctypes.CDLL:
    return _build()


def _qptr(array: np.ndarray) -> ctypes.c_void_p:
    if array.size and array.ctypes.data % 16 != 0:
        raise RuntimeError("binary128 buffer is not 16-byte aligned.")
    return ctypes.c_void_p(array.ctypes.data)


def _at(array: np.ndarray, index: int) -> ctypes.c_void_p:
    index = int(index)
    if index < 0 or index >= int(array.size):
        raise IndexError(index)
    addr = array.ctypes.data + index * 16
    if addr % 16 != 0:
        raise RuntimeError("binary128 element is not 16-byte aligned.")
    return ctypes.c_void_p(addr)


def _quad_array(array: np.ndarray, what: str) -> np.ndarray:
    if not isinstance(array, np.ndarray) or array.dtype != FLOAT:
        raise ValueError(f"{what} must be a binary128 array.")
    if array.flags["C_CONTIGUOUS"]:
        return array
    return np.ascontiguousarray(array)


def _check(rc: int, what: str) -> None:
    if rc == 1:
        raise Cancelled()
    if rc == 3:
        raise MemoryError(f"{what} ran out of memory.")
    if rc != 0:
        raise RuntimeError(f"{what} failed (code {rc}).")


def _counters(state: RunState | None):
    if state is None:
        return None, None
    return ctypes.byref(state.done), ctypes.byref(state.cancel)


def _cancel_ptr(state: RunState | None):
    if state is None:
        return None
    return ctypes.byref(state.cancel)


class Q:
    """One IEEE binary128 value."""

    def __init__(self, value=0):
        lib = _lib()
        self._buf = ctypes.create_string_buffer(16)
        if isinstance(value, Q):
            lib.q_copy(self.ptr, value.ptr)
        else:
            lib.q_set_f64(self.ptr, float(value))

    @property
    def ptr(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(ctypes.addressof(self._buf))

    def _other(self, other) -> Q:
        if isinstance(other, Q):
            return other
        return Q(other)

    def _real_op(self, other, name: str) -> Q:
        other_q = self._other(other)
        out = Q()
        getattr(_lib(), name)(out.ptr, self.ptr, other_q.ptr)
        return out

    def __add__(self, other):
        if isinstance(other, CQ):
            return CQ(self, 0) + other
        return self._real_op(other, "q_add")

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        if isinstance(other, CQ):
            return CQ(self, 0) - other
        return self._real_op(other, "q_sub")

    def __rsub__(self, other):
        if isinstance(other, CQ):
            return other - self
        return self._other(other) - self

    def __mul__(self, other):
        if isinstance(other, CQ):
            return other * self
        return self._real_op(other, "q_mul")

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        if isinstance(other, CQ):
            return CQ(self, 0) / other
        return self._real_op(other, "q_div")

    def __rtruediv__(self, other):
        if isinstance(other, CQ):
            return other / self
        return self._other(other) / self

    def __pow__(self, other):
        return self._real_op(other, "q_pow")

    def __neg__(self):
        out = Q()
        _lib().q_neg(out.ptr, self.ptr)
        return out

    def __abs__(self):
        out = Q()
        _lib().q_abs(out.ptr, self.ptr)
        return out

    def _cmp(self, other):
        if isinstance(other, CQ) or not isinstance(
            other, (Q, int, float, np.floating, np.integer)
        ):
            return None
        return int(_lib().q_cmp(self.ptr, self._other(other).ptr))

    def __eq__(self, other):
        compared = self._cmp(other)
        if compared is None:
            return NotImplemented
        return compared == 0

    def __lt__(self, other):
        compared = self._cmp(other)
        if compared is None:
            return NotImplemented
        return compared < 0

    def __le__(self, other):
        compared = self._cmp(other)
        if compared is None:
            return NotImplemented
        return compared <= 0

    def __gt__(self, other):
        compared = self._cmp(other)
        if compared is None:
            return NotImplemented
        return compared > 0

    def __ge__(self, other):
        compared = self._cmp(other)
        if compared is None:
            return NotImplemented
        return compared >= 0

    def sin(self) -> Q:
        out = Q()
        _lib().q_sin(out.ptr, self.ptr)
        return out

    def cos(self) -> Q:
        out = Q()
        _lib().q_cos(out.ptr, self.ptr)
        return out

    def tan(self) -> Q:
        out = Q()
        _lib().q_tan(out.ptr, self.ptr)
        return out

    def acos(self) -> Q:
        out = Q()
        _lib().q_acos(out.ptr, self.ptr)
        return out

    def text(self) -> str:
        buf = ctypes.create_string_buffer(128)
        _lib().q_format(self.ptr, buf, 128)
        return buf.value.decode()

    def __float__(self) -> float:
        return float(_lib().q_get_f64(self.ptr))

    def __repr__(self) -> str:
        return f"Q({self.text()})"


class CQ:
    """Complex binary128: two IEEE binary128 values, real then imag."""

    def __init__(self, re=0, im=0):
        lib = _lib()
        self._buf = ctypes.create_string_buffer(32)
        if isinstance(re, CQ):
            lib.qc_copy(self.ptr, re.ptr)
            return
        re_q = re if isinstance(re, Q) else Q(re)
        im_q = im if isinstance(im, Q) else Q(im)
        lib.qc_set(self.ptr, re_q.ptr, im_q.ptr)

    @property
    def ptr(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(ctypes.addressof(self._buf))

    @property
    def re(self) -> Q:
        out = Q()
        _lib().qc_real(out.ptr, self.ptr)
        return out

    @property
    def im(self) -> Q:
        out = Q()
        _lib().qc_imag(out.ptr, self.ptr)
        return out

    def conj(self) -> CQ:
        out = CQ()
        _lib().qc_conj(out.ptr, self.ptr)
        return out

    def __neg__(self):
        out = CQ()
        _lib().qc_neg(out.ptr, self.ptr)
        return out

    def __add__(self, other):
        if not isinstance(other, CQ):
            other = CQ(other, 0)
        out = CQ()
        _lib().qc_add(out.ptr, self.ptr, other.ptr)
        return out

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        if not isinstance(other, CQ):
            other = CQ(other, 0)
        out = CQ()
        _lib().qc_sub(out.ptr, self.ptr, other.ptr)
        return out

    def __rsub__(self, other):
        return CQ(other, 0) - self

    def __mul__(self, other):
        out = CQ()
        if isinstance(other, CQ):
            _lib().qc_mul(out.ptr, self.ptr, other.ptr)
        else:
            factor = other if isinstance(other, Q) else Q(other)
            _lib().qc_scale(out.ptr, self.ptr, factor.ptr)
        return out

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        out = CQ()
        if isinstance(other, CQ):
            _lib().qc_div(out.ptr, self.ptr, other.ptr)
        else:
            factor = other if isinstance(other, Q) else Q(other)
            _lib().qc_scale(out.ptr, self.ptr, (Q(1) / factor).ptr)
        return out

    def __rtruediv__(self, other):
        return CQ(other, 0) / self

    def __repr__(self) -> str:
        return f"CQ({self.re.text()}, {self.im.text()})"


def pi_q() -> Q:
    global _PI
    if _PI is None:
        _PI = Q(-1).acos()
    return _PI


def mant_dig() -> int:
    return int(_lib().quad_mant_dig())


def holds_113() -> bool:
    return bool(_lib().quad_holds_113())


def one_bytes() -> bytes:
    buf = ctypes.create_string_buffer(16)
    _lib().quad_one_bytes(buf)
    return bytes(buf.raw)


def from_float64(values) -> np.ndarray:
    """Promote float64 values to binary128. The float64 rounding stays."""
    src = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    out = np.empty(src.shape, dtype=FLOAT)
    if src.size:
        _lib().f64_to_quad(_qptr(src), _qptr(out), ctypes.c_uint64(src.size))
    return out


def to_float64(values) -> np.ndarray:
    """Round binary128 values to float64 with a C cast."""
    src = _quad_array(np.asarray(values), "array")
    out = np.empty(src.shape, dtype=np.float64)
    if src.size:
        _lib().quad_to_f64(_qptr(src), _qptr(out), ctypes.c_uint64(src.size))
    return out


def store_q(array: np.ndarray, index: int, value) -> None:
    if not isinstance(array, np.ndarray) or array.dtype != FLOAT or not array.flags["C_CONTIGUOUS"]:
        raise ValueError("store_q expects a contiguous binary128 array.")
    held = value if isinstance(value, Q) else Q(value)
    _lib().q_copy(_at(array, index), held.ptr)


def load_q(array: np.ndarray, index: int) -> Q:
    array = _quad_array(array, "array")
    out = Q()
    _lib().q_copy(out.ptr, _at(array, index))
    return out


def scale_array(src: np.ndarray, factor) -> np.ndarray:
    src = _quad_array(src, "array")
    out = np.empty(src.shape, dtype=FLOAT)
    held = factor if isinstance(factor, Q) else Q(factor)
    if src.size:
        _lib().q_scale_array(_qptr(out), _qptr(src), ctypes.c_uint64(src.size), held.ptr)
    return out


def odd_left(src: np.ndarray, edge: int) -> np.ndarray:
    src = _quad_array(src, "signal")
    edge = int(edge)
    if edge < 0 or src.size <= edge:
        raise ValueError("odd extension is longer than the signal.")
    out = np.empty(edge, dtype=FLOAT)
    if edge:
        _lib().q_odd_left(_qptr(src), ctypes.c_uint64(edge), _qptr(out))
    return out


def odd_right(src: np.ndarray, edge: int) -> np.ndarray:
    src = _quad_array(src, "signal")
    edge = int(edge)
    if edge < 0 or src.size <= edge:
        raise ValueError("odd extension is longer than the signal.")
    out = np.empty(edge, dtype=FLOAT)
    if edge:
        _lib().q_odd_right(
            _qptr(src),
            ctypes.c_uint64(src.size),
            ctypes.c_uint64(edge),
            _qptr(out),
        )
    return out


def crossfade(dst: np.ndarray, left: np.ndarray, right: np.ndarray) -> None:
    if dst.dtype != FLOAT or not dst.flags["C_CONTIGUOUS"]:
        raise ValueError("crossfade destination must be a contiguous binary128 array.")
    aa = _quad_array(left, "crossfade")
    bb = _quad_array(right, "crossfade")
    count = int(dst.size)
    if int(aa.size) < count or int(bb.size) < count:
        raise ValueError("crossfade inputs are shorter than the destination.")
    if count:
        _lib().q_crossfade(_qptr(dst), _qptr(aa), _qptr(bb), ctypes.c_uint64(count))


def codes_to_volts(
    codes: np.ndarray,
    volts: np.ndarray,
    sample_offset: float,
    sample_resolution: float,
    input_range_mv: float,
    dc_offset_mv: float,
    state: RunState | None = None,
) -> None:
    """Fill ``volts`` (binary128) from little-endian int16 codes."""
    lib = _lib()
    codes = np.ascontiguousarray(codes, dtype="<i2")
    if volts.dtype != FLOAT or volts.size != codes.size:
        raise ValueError("volts must be binary128 and the same length as codes.")
    if not volts.flags["C_CONTIGUOUS"]:
        raise ValueError("volts must be contiguous.")
    resolution = float(sample_resolution)
    if resolution == 0.0:
        raise ValueError("Sample resolution is zero.")
    if state is not None:
        state.total = int(codes.size)
        state.done.value = 0
    done, cancel = _counters(state)
    rc = lib.i16_to_volts(
        _qptr(codes),
        _qptr(volts),
        ctypes.c_uint64(codes.size),
        ctypes.c_double(float(sample_offset)),
        ctypes.c_double(resolution),
        ctypes.c_double(float(input_range_mv)),
        ctypes.c_double(float(dc_offset_mv)),
        done,
        cancel,
    )
    _check(rc, "Converting samples")


def sosfilt(
    sos: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    zi: np.ndarray | None = None,
    state: RunState | None = None,
) -> None:
    """Cascade second-order sections from ``src`` into ``dst``. They may alias."""
    lib = _lib()
    if getattr(sos, "dtype", None) != FLOAT or sos.ndim != 2 or sos.shape[1] != 6 or sos.shape[0] < 1:
        raise ValueError("sos must be binary128 with shape (sections, 6).")
    sos = np.ascontiguousarray(sos)
    if src.dtype != FLOAT or dst.dtype != FLOAT or src.size != dst.size:
        raise ValueError("src and dst must be binary128 arrays of the same length.")
    src = np.ascontiguousarray(src)
    if not dst.flags["C_CONTIGUOUS"]:
        raise ValueError("dst must be contiguous.")
    zi_ptr = None
    if zi is not None:
        if zi.dtype != FLOAT:
            raise ValueError("zi must be binary128.")
        zi = np.ascontiguousarray(zi)
        if zi.shape != (sos.shape[0], 2):
            raise ValueError("zi must have shape (sections, 2).")
        zi_ptr = _qptr(zi)
    if state is not None:
        state.total = int(src.size)
        state.done.value = 0
    done, cancel = _counters(state)
    rc = lib.sosfilt_q(
        _qptr(sos),
        ctypes.c_int(sos.shape[0]),
        zi_ptr,
        _qptr(src),
        _qptr(dst),
        ctypes.c_uint64(src.size),
        done,
        cancel,
    )
    _check(rc, "Filtering")


def reverse(samples: np.ndarray) -> None:
    """Reverse a contiguous binary128 vector in place."""
    lib = _lib()
    if samples.dtype != FLOAT or not samples.flags["C_CONTIGUOUS"]:
        raise ValueError("reverse expects a contiguous binary128 array.")
    lib.reverse_q(_qptr(samples), ctypes.c_uint64(samples.size))


def decimate(
    samples: np.ndarray,
    max_points: int,
    offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Min/max decimate a binary128 vector.

    Returns sample indices (float64, shifted by ``offset``) and volts
    cast to float64 for the plot.
    """
    lib = _lib()
    view = _quad_array(samples, "samples")
    count_in = int(view.size)
    cap = int(max_points)
    if count_in == 0 or cap < 2:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    alloc = count_in if count_in <= cap else cap
    out_x = np.empty(alloc, dtype=np.float64)
    out_y = np.empty(alloc, dtype=np.float64)
    count = int(
        lib.minmax_decimate_q(
            _qptr(view),
            ctypes.c_uint64(count_in),
            ctypes.c_uint64(cap),
            _qptr(out_x),
            _qptr(out_y),
        )
    )
    index = out_x[:count].copy()
    index += float(offset)
    return index, out_y[:count].copy()


def dft(packed: np.ndarray, inverse: bool = False, state: RunState | None = None) -> None:
    """In-place DFT of packed complex binary128 samples (real, imag, ...)."""
    lib = _lib()
    packed = _quad_array(packed, "DFT")
    if int(packed.size) % 2:
        raise ValueError("DFT packing must be real, imag pairs.")
    n = int(packed.size) // 2
    rc = lib.dft_q(
        _qptr(packed),
        ctypes.c_uint64(n),
        ctypes.c_int(1 if inverse else 0),
        _cancel_ptr(state),
    )
    _check(rc, "DFT")


def hilbert_magnitude(
    src: np.ndarray,
    dst: np.ndarray,
    state: RunState | None = None,
) -> None:
    """Write the analytic-signal magnitude of ``src`` into ``dst``."""
    lib = _lib()
    if src.dtype != FLOAT or dst.dtype != FLOAT:
        raise ValueError("Hilbert expects binary128 arrays.")
    if not src.flags["C_CONTIGUOUS"] or not dst.flags["C_CONTIGUOUS"]:
        raise ValueError("Hilbert expects contiguous arrays.")
    if int(src.size) != int(dst.size):
        raise ValueError("Hilbert src and dst lengths differ.")
    if int(src.size) == 0:
        return
    rc = lib.hilbert_magnitude(
        _qptr(src),
        _qptr(dst),
        ctypes.c_uint64(src.size),
        _cancel_ptr(state),
    )
    _check(rc, "Hilbert envelope")
