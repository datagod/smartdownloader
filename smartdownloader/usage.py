"""System CPU and GPU use for the progress gauges.

CPU comes from the Windows system timers. GPU comes from the NVIDIA driver.
Neither reading starts a second process.
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes


def busy_percent(previous: tuple[int, int], current: tuple[int, int]) -> int:
    """Percent of time that was busy between two ``(idle, total)`` samples."""

    idle = current[0] - previous[0]
    total = current[1] - previous[1]
    if total <= 0:
        return 0
    used = total - idle
    if used < 0:
        return 0
    return max(0, min(100, round(100 * used / total)))


class _FileTime(ctypes.Structure):
    _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]


def _filetime_ticks(value: _FileTime) -> int:
    return (int(value.high) << 32) | int(value.low)


def _windows_sample() -> tuple[int, int] | None:
    idle, kernel, user = _FileTime(), _FileTime(), _FileTime()
    ok = ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle),
        ctypes.byref(kernel),
        ctypes.byref(user),
    )
    if not ok:
        return None
    idle_ticks = _filetime_ticks(idle)
    # Kernel time already includes the idle time.
    total = _filetime_ticks(kernel) + _filetime_ticks(user)
    return idle_ticks, total


class _CpuSampler:
    def __init__(self) -> None:
        self._previous: tuple[int, int] | None = None

    def percent(self) -> int | None:
        if sys.platform != "win32":
            return None
        sample = _windows_sample()
        if sample is None:
            return None
        previous = self._previous
        self._previous = sample
        if previous is None:
            return 0
        return busy_percent(previous, sample)


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _GpuSampler:
    def __init__(self) -> None:
        self._lib: ctypes.WinDLL | None = None
        self._failed = False

    def percent(self) -> int | None:
        if self._failed:
            return None
        if self._lib is None and not self._open():
            return None
        lib = self._lib
        if lib is None:
            return None
        count = ctypes.c_uint()
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
            return None
        best: int | None = None
        for index in range(min(int(count.value), 8)):
            handle = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) != 0:
                continue
            util = _Utilization()
            if lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util)) != 0:
                continue
            value = max(0, min(100, int(util.gpu)))
            best = value if best is None else max(best, value)
        return best

    def _open(self) -> bool:
        if sys.platform != "win32":
            self._failed = True
            return False
        try:
            lib = ctypes.WinDLL("nvml.dll")
        except OSError:
            self._failed = True
            return False
        lib.nvmlInit_v2.restype = ctypes.c_int
        lib.nvmlInit_v2.argtypes = []
        lib.nvmlDeviceGetCount_v2.restype = ctypes.c_int
        lib.nvmlDeviceGetCount_v2.argtypes = [ctypes.POINTER(ctypes.c_uint)]
        lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
        lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int
        lib.nvmlDeviceGetUtilizationRates.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_Utilization),
        ]
        started = lib.nvmlInit_v2()
        if started not in {0, 5}:
            self._failed = True
            return False
        self._lib = lib
        return True


_cpu = _CpuSampler()
_gpu = _GpuSampler()


def read_usage() -> tuple[int | None, int | None]:
    """Current CPU percent and GPU percent. GPU is None when no NVIDIA driver is available."""

    try:
        cpu = _cpu.percent()
    except Exception:
        cpu = None
    try:
        gpu = _gpu.percent()
    except Exception:
        gpu = None
    return cpu, gpu
