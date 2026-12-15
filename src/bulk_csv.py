"""C helper that writes bulk ``sample,amplitude`` rows.

``libbulk_csv.so`` is built by ``just build``, the same way ``libgage_acq.so``
is. It does not link the GaGe driver, so the Dear PyGui process can load it.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

_LIB_NAME = "libbulk_csv.so"
_LIB_PATH = Path(__file__).resolve().parent / _LIB_NAME
_lib = None
_load_failed = False


def helper_path() -> Path:
    return _LIB_PATH


def _load():
    global _lib, _load_failed
    if _lib is not None:
        return _lib
    if _load_failed:
        return None
    if not _LIB_PATH.is_file():
        _load_failed = True
        return None
    try:
        lib = ctypes.CDLL(str(_LIB_PATH), use_errno=True)
    except OSError:
        _load_failed = True
        return None
    lib.bulk_csv_write_rows.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.bulk_csv_write_rows.restype = ctypes.c_int64
    _lib = lib
    return lib


def available() -> bool:
    return _load() is not None


def write_rows(
    fd: int,
    codes: np.ndarray,
    start_index: int,
    sample_offset: float,
    sample_resolution: float,
    input_range_mv: float,
    dc_offset_mv: float,
) -> int:
    """Append rows for ``codes`` starting at ``start_index``. Returns bytes written."""
    lib = _load()
    if lib is None:
        raise RuntimeError(
            "Bulk CSV helper is not built. Run `just build` "
            f"so {_LIB_PATH.name} is next to the capture code."
        )
    samples = np.ascontiguousarray(np.asarray(codes, dtype="<i2").reshape(-1))
    n = int(samples.size)
    if n == 0:
        return 0
    ptr = samples.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
    wrote = lib.bulk_csv_write_rows(
        int(fd),
        ptr,
        n,
        int(start_index),
        float(sample_offset),
        float(sample_resolution),
        float(input_range_mv),
        float(dc_offset_mv),
    )
    if int(wrote) < 0:
        err = ctypes.get_errno()
        raise OSError(err, "Failed to write bulk CSV rows")
    return int(wrote)
