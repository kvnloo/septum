"""Process-wide ref-counted single-thread BLAS guard (direct ctypes, zero threadpoolctl).

Protects concurrent callers (and external threads using NumPy/SciPy BLAS) from
multi-threaded OpenBLAS pthread race conditions (e.g. OpenBLAS 0.3.29 bundled
with NumPy 2.2.6) without depending on ``threadpoolctl`` (whose >= 3.8.0
controlling-thread model silently ignores worker-thread limit calls).

MKL note: uses strictly the C-ABI ``MKL_Set_Num_Threads`` / ``MKL_Get_Max_Threads``
and per-thread ``MKL_Set_Num_Threads_Local`` entry points (never the lowercase
Fortran ``mkl_set_num_threads(const int*)`` pointer-taking symbol).
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import glob
import os
import sys
import threading

_LOCK = threading.Lock()
_DEPTH = 0
_HANDLES: list[tuple[ctypes.CDLL, str, str, int]] = []
# Cached entries: (lib, set_name, get_name, local_set_name_or_None)
_LIBS_CACHE: list[tuple[ctypes.CDLL, str, str, str | None]] | None = None

# Strictly C-ABI integer-by-value BLAS thread control entry points.
# Lowercase Fortran ``mkl_set_num_threads`` takes ``const int*`` and is intentionally omitted.
_CANDIDATE_PAIRS: tuple[tuple[str, str, str | None], ...] = (
    ("scipy_openblas_set_num_threads64_", "scipy_openblas_get_num_threads64_", None),
    ("scipy_openblas_set_num_threads", "scipy_openblas_get_num_threads", None),
    ("openblas_set_num_threads64_", "openblas_get_num_threads64_", None),
    ("openblas_set_num_threads", "openblas_get_num_threads", None),
    ("MKL_Set_Num_Threads", "MKL_Get_Max_Threads", "MKL_Set_Num_Threads_Local"),
    ("bli_thread_set_num_threads", "bli_thread_get_num_threads", None),
)


def _after_fork_child() -> None:
    """Reset guard state in a forked child and restore global BLAS count if forked mid-guard."""
    global _LOCK, _DEPTH, _HANDLES, _LIBS_CACHE
    saved = list(_HANDLES)
    _LOCK = threading.Lock()
    _DEPTH = 0
    _HANDLES = []
    _LIBS_CACHE = None
    for lib, set_name, _get_name, prev in reversed(saved):
        try:
            getattr(lib, set_name)(int(prev))
        except Exception:
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


def _candidate_lib_paths() -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()

    def _add(p: str) -> None:
        if p and p not in seen and os.path.isfile(p):
            seen.add(p)
            paths.append(p)

    # 1. Linux /proc/self/maps: finds every already-loaded OpenBLAS/MKL/BLIS shared library
    if sys.platform.startswith("linux") and os.path.isfile("/proc/self/maps"):
        try:
            with open("/proc/self/maps", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if ".so" not in line:
                        continue
                    low = line.lower()
                    if any(tok in low for tok in ("openblas", "libmkl", "libblis")):
                        parts = line.strip().split()
                        if len(parts) >= 6:
                            _add(parts[-1])
        except OSError:
            pass

    # 2. Cross-platform (Linux & macOS): inspect only already-imported numpy / scipy packages
    for mod_name in ("numpy", "scipy"):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        base = os.path.dirname(os.path.abspath(mod_file))
        parent = os.path.dirname(base)
        for lib_dir in (
            os.path.join(base, ".dylibs"),
            os.path.join(base, ".libs"),
            os.path.join(parent, f"{mod_name}.libs"),
        ):
            if os.path.isdir(lib_dir):
                for pat in ("*openblas*", "*mkl*", "*blis*"):
                    for cand in sorted(glob.glob(os.path.join(lib_dir, pat))):
                        _add(cand)
    return paths


def _discover_blas_libs_locked() -> list[tuple[ctypes.CDLL, str, str, str | None]]:
    """Discover loaded BLAS thread-control entry points. Caller must hold ``_LOCK``."""
    global _LIBS_CACHE
    if _LIBS_CACHE is not None:
        return _LIBS_CACHE

    found: list[tuple[ctypes.CDLL, str, str, str | None]] = []
    seen_funcs: set[int] = set()

    def _probe(lib: ctypes.CDLL) -> None:
        for set_name, get_name, local_name in _CANDIDATE_PAIRS:
            setter = getattr(lib, set_name, None)
            getter = getattr(lib, get_name, None)
            if setter is None or getter is None:
                continue
            addr = ctypes.cast(setter, ctypes.c_void_p).value
            if not addr or addr in seen_funcs:
                continue
            setter.argtypes = [ctypes.c_int]
            setter.restype = None
            getter.argtypes = []
            getter.restype = ctypes.c_int
            local_ok: str | None = None
            if local_name is not None:
                lfn = getattr(lib, local_name, None)
                if lfn is not None:
                    lfn.argtypes = [ctypes.c_int]
                    lfn.restype = ctypes.c_int
                    local_ok = local_name
            seen_funcs.add(int(addr))
            found.append((lib, set_name, get_name, local_ok))

    for path in _candidate_lib_paths():
        try:
            _probe(ctypes.CDLL(path))
        except OSError:
            continue
    try:
        _probe(ctypes.CDLL(None))
    except (OSError, TypeError):
        pass

    _LIBS_CACHE = found
    return found


def current_blas_threads() -> list[tuple[str, int]]:
    """Return ``(getter_name, n_threads)`` for all discovered BLAS backends (for diagnostics/tests)."""
    with _LOCK:
        libs = list(_discover_blas_libs_locked())
        out: list[tuple[str, int]] = []
        for lib, _set_name, get_name, _local_name in libs:
            try:
                out.append((get_name, int(getattr(lib, get_name)())))
            except Exception:
                pass
        return out


def _enter_guard() -> list[tuple[ctypes.CDLL, str, int]]:
    """Enter process-wide guard and apply per-thread MKL local overrides, returning per-thread saves."""
    global _DEPTH, _HANDLES
    local_saved: list[tuple[ctypes.CDLL, str, int]] = []
    with _LOCK:
        libs = _discover_blas_libs_locked()
        for lib, _set_name, _get_name, local_name in libs:
            if local_name is None:
                continue
            try:
                prev_local = int(getattr(lib, local_name)(1))
                local_saved.append((lib, local_name, prev_local))
            except Exception:
                continue
        if _DEPTH == 0:
            saved: list[tuple[ctypes.CDLL, str, str, int]] = []
            for lib, set_name, get_name, local_name in libs:
                try:
                    if local_name is not None:
                        cur_local = int(getattr(lib, local_name)(0))
                        try:
                            prev_global = int(getattr(lib, get_name)())
                            if prev_global > 1:
                                getattr(lib, set_name)(1)
                                saved.append((lib, set_name, get_name, prev_global))
                        finally:
                            getattr(lib, local_name)(cur_local)
                    else:
                        prev = int(getattr(lib, get_name)())
                        if prev > 1:
                            getattr(lib, set_name)(1)
                            saved.append((lib, set_name, get_name, prev))
                except Exception:
                    continue
            _HANDLES = saved
        _DEPTH += 1
    return local_saved


def _exit_guard(local_saved: list[tuple[ctypes.CDLL, str, int]]) -> None:
    global _DEPTH, _HANDLES
    with _LOCK:
        _DEPTH -= 1
        if _DEPTH <= 0:
            _DEPTH = 0
            for lib, set_name, _get_name, prev in reversed(_HANDLES):
                try:
                    getattr(lib, set_name)(int(prev))
                except Exception:
                    pass
            _HANDLES = []
        for lib, local_name, prev_local in reversed(local_saved):
            try:
                getattr(lib, local_name)(int(prev_local))
            except Exception:
                pass


@contextmanager
def single_thread_blas():
    """Limit active BLAS backends to 1 thread across concurrent callers, restoring exact count on exit."""
    local_saved = _enter_guard()
    try:
        yield
    finally:
        _exit_guard(local_saved)
