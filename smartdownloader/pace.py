"""Finish time and processing speed for the progress panel."""

from __future__ import annotations

import time
from dataclasses import dataclass

from smartdownloader.models import Pace


@dataclass(frozen=True)
class PaceReadout:
    unit: str
    kind: str
    speed: float | None
    seconds_left: float | None
    ready: bool


class PaceTracker:
    """Estimate speed from recent progress samples."""

    def __init__(self) -> None:
        self.phase = ""
        self._unit = ""
        self._kind = ""
        self._total = 0.0
        self._samples: list[tuple[float, float]] = []

    def clear(self) -> None:
        self.phase = ""
        self._unit = ""
        self._kind = ""
        self._total = 0.0
        self._samples.clear()

    def push(self, pace: Pace | None, *, phase: str, now: float) -> PaceReadout | None:
        if pace is None or pace.total <= 0 or not pace.unit:
            if phase != self.phase:
                self.clear()
            return self.project(now)
        done = max(0.0, float(pace.done))
        total = float(pace.total)
        if (
            pace.unit != self._unit
            or pace.kind != self._kind
            or (self._samples and done + 0.5 < self._samples[-1][1])
        ):
            self._samples.clear()
        self._unit = pace.unit
        self._kind = pace.kind
        self.phase = phase
        self._total = total
        if self._samples and now <= self._samples[-1][0]:
            now = self._samples[-1][0] + 0.001
        self._samples.append((now, min(done, total)))
        cutoff = now - 20.0
        while len(self._samples) > 2 and self._samples[0][0] < cutoff:
            self._samples.pop(0)
        return self.project(now)

    def project(self, now: float) -> PaceReadout | None:
        if not self._samples or self._total <= 0:
            return None
        if len(self._samples) < 2:
            return PaceReadout(self._unit, self._kind, None, None, False)
        start_at, start_done = self._samples[0]
        end_at, end_done = self._samples[-1]
        span = end_at - start_at
        gained = end_done - start_done
        if span < 1.0 or gained < 0:
            return PaceReadout(self._unit, self._kind, None, None, False)
        rate = gained / span
        if rate <= 1e-9:
            return PaceReadout(self._unit, self._kind, 0.0, None, False)
        predicted = end_done + rate * max(0.0, now - end_at)
        remaining = self._total - predicted
        seconds_left = 0.0 if remaining <= 0 else remaining / rate
        return PaceReadout(self._unit, self._kind, rate, seconds_left, True)


class RunEstimate:
    """Finish time for a batch, from how long finished videos have taken."""

    def __init__(self) -> None:
        self.started: float | None = None
        self.steps = 0
        self.finished_at: list[float] = []

    def start(self, now: float) -> None:
        self.started = now
        self.steps = 0
        self.finished_at.clear()

    def note_steps(self, steps: int) -> None:
        if steps > 1:
            self.steps = steps

    def note_finished(self, now: float) -> None:
        self.finished_at.append(now)

    def seconds_left(self, now: float) -> float | None:
        if self.started is None or self.steps <= 1 or not self.finished_at:
            return None
        done = len(self.finished_at)
        if done >= self.steps:
            return 0.0
        average = (self.finished_at[-1] - self.started) / done
        expected = self.started + average * self.steps
        return max(0.0, expected - now)


def format_remaining(seconds: float) -> str:
    remaining = max(0, int(round(seconds)))
    if remaining < 90:
        return f"About {remaining} s left"
    if remaining < 3600:
        minutes = max(1, round(remaining / 60))
        return f"About {minutes} min left"
    minutes = round(remaining / 60)
    hours, mins = divmod(minutes, 60)
    if mins:
        return f"About {hours} hr {mins} min left"
    return f"About {hours} hr left"


def format_finish_clock(now_epoch: float, seconds_left: float) -> str:
    when = time.localtime(now_epoch + max(0.0, seconds_left))
    clock = time.strftime("%I:%M %p", when).lstrip("0")
    return f"Done about {clock}"


def format_media_speed(seconds_per_second: float) -> str:
    times = max(0.0, seconds_per_second)
    if times >= 10:
        realtime = f"{times:.0f}× realtime"
    else:
        realtime = f"{times:.1f}× realtime"
    minutes = times / 60.0
    if minutes >= 0.01:
        amount = f"{minutes:.2f} min of video / s"
    else:
        amount = f"{times:.2f} s of video / s"
    return f"{realtime}\n{amount}"


def format_byte_speed(bytes_per_second: float) -> str:
    rate = max(0.0, bytes_per_second)
    if rate >= 1024 * 1024:
        return f"{rate / 1024 / 1024:.1f} MB/s"
    if rate >= 1024:
        return f"{rate / 1024:.0f} KB/s"
    return f"{rate:.0f} B/s"


def _kind_label(kind: str) -> str:
    if kind == "download":
        return "Download"
    if kind == "speakers":
        return "Speakers"
    if kind == "transcript":
        return "Transcript"
    if kind == "extract":
        return "Audio"
    if kind == "convert":
        return "Convert"
    return ""


def _one_block(readout: PaceReadout | None, now_epoch: float, *, with_clock: bool) -> list[str]:
    if readout is None or not readout.ready or readout.speed is None:
        return []
    label = _kind_label(readout.kind)
    lines: list[str] = []
    if readout.unit == "media":
        speed_lines = format_media_speed(readout.speed).split("\n")
        if label and speed_lines:
            speed_lines[0] = f"{label} {speed_lines[0]}"
        lines.extend(speed_lines)
    elif readout.unit == "bytes":
        speed = format_byte_speed(readout.speed)
        lines.append(f"{label} {speed}".strip())
    if readout.seconds_left is None:
        return lines
    left = format_remaining(readout.seconds_left)
    if label and readout.unit not in {"media", "bytes"}:
        left = f"{label} · {left[0].lower()}{left[1:]}"
    lines.append(left)
    if with_clock:
        lines.append(format_finish_clock(now_epoch, readout.seconds_left))
    return lines


def status_text(
    main: PaceReadout | None,
    side: PaceReadout | None,
    run_seconds: float | None,
    now_epoch: float,
) -> str:
    """Lines for the panel beside the speedometers."""

    clock_target: PaceReadout | None = None
    if run_seconds is None:
        candidates = [
            item
            for item in (main, side)
            if item is not None and item.ready and item.seconds_left is not None
        ]
        if candidates:
            clock_target = max(candidates, key=lambda item: item.seconds_left or 0.0)
    blocks = [
        _one_block(main, now_epoch, with_clock=main is clock_target),
        _one_block(side, now_epoch, with_clock=side is clock_target),
    ]
    lines = [line for block in blocks for line in block]
    if run_seconds is not None:
        left = format_remaining(run_seconds)
        lines.append(f"The run has {left[0].lower()}{left[1:]}")
        lines.append(
            "The run finishes about " + format_finish_clock(now_epoch, run_seconds).removeprefix("Done about ")
        )
    if not lines:
        return "Estimating the finish time"
    return "\n".join(lines)
