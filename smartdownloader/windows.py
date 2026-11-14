"""Keep helper programs off the desktop on Windows."""

from __future__ import annotations

import subprocess
import sys

_INSTALLED = False


def console_popen_kwargs() -> dict:
    """Arguments that start a child process with no command window."""

    if sys.platform != "win32":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {
        "creationflags": subprocess.CREATE_NO_WINDOW,
        "startupinfo": startupinfo,
    }


def hide_console_windows() -> None:
    """Make later subprocesses, including yt-dlp's, start without a console.

    Call this before yt-dlp is imported. yt-dlp subclasses ``subprocess.Popen``
    at import time, and that subclass is what launches FFmpeg and Node.
    """

    global _INSTALLED
    if _INSTALLED or sys.platform != "win32":
        _INSTALLED = True
        return
    original = subprocess.Popen

    class _HiddenPopen(original):
        _hides_console = True

        def __init__(self, *args, **kwargs):
            flags = kwargs.get("creationflags") or 0
            kwargs["creationflags"] = flags | subprocess.CREATE_NO_WINDOW
            info = kwargs.get("startupinfo") or subprocess.STARTUPINFO()
            info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            info.wShowWindow = subprocess.SW_HIDE
            kwargs["startupinfo"] = info
            super().__init__(*args, **kwargs)

    subprocess.Popen = _HiddenPopen
    _INSTALLED = True
