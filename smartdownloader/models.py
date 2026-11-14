"""Shared data objects for downloads and the GUI."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pace:
    """Work finished so far. ``unit`` is ``media`` (seconds), ``bytes``, or ``percent``."""

    done: float
    total: float
    unit: str
    kind: str = ""


@dataclass
class Progress:
    """Snapshot of the download that is running right now."""

    title: str
    phase: str
    percent: float | None
    detail: str
    pace: Pace | None = None
    side_pace: Pace | None = None
    step: int = 0
    steps: int = 0


@dataclass
class VideoResult:
    """Outcome for one video."""

    video_id: str
    title: str
    status: str
    message: str = ""
    video_path: str | None = None
    transcript_path: str | None = None


def summarize(results: list[VideoResult], cancelled: bool) -> str:
    """One-line summary for the progress panel."""

    labels = (
        ("saved", "saved"),
        ("no_captions", "without captions"),
        ("skipped", "skipped"),
        ("failed", "failed"),
    )
    counts = {key: 0 for key, _label in labels}
    for result in results:
        if result.status in counts:
            counts[result.status] += 1
    parts = [f"{counts[key]} {label}" for key, label in labels if counts[key]]

    if cancelled:
        if parts:
            return "Cancelled — " + ", ".join(parts)
        return "Cancelled"
    if len(results) == 1:
        result = results[0]
        if result.status == "saved":
            return "Saved video and transcript"
        if result.status == "no_captions":
            if result.message and result.message != "No captions available":
                return "Saved video — " + result.message
            return "Saved video (no captions)"
        if result.status == "skipped":
            return "Already downloaded — skipped"
        if result.status == "failed":
            return "Failed — " + (result.message or "could not download")
    if not parts:
        return "No videos found"
    return "Finished — " + ", ".join(parts)


def final_phase(results: list[VideoResult], cancelled: bool) -> str:
    if cancelled:
        return "Cancelled"
    if not results or all(result.status == "failed" for result in results):
        return "Error"
    return "Finished"
