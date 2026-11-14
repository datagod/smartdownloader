"""Small speedometer drawn while a job is running."""

from __future__ import annotations

import math
import tkinter as tk
from dataclasses import dataclass

import customtkinter as ctk


def _font_family(font: object) -> str:
    try:
        family = font.cget("family")  # type: ignore[attr-defined]
    except Exception:
        return "Segoe UI"
    text = str(family or "").strip()
    return text or "Segoe UI"


def needle_angle(percent: float) -> float:
    """Degrees for a semicircle gauge. 0% points left, 100% points right."""

    clamped = max(0.0, min(100.0, float(percent)))
    return 180.0 - clamped * 1.8


@dataclass(frozen=True)
class MeterColors:
    background: str
    ok: str
    warn: str
    error: str
    needle: str
    text: str
    tick: str


class Speedometer(ctk.CTkFrame):
    """Semicircular gauge with a needle. ``None`` draws the dial as n/a."""

    def __init__(self, master, title: str, colors: MeterColors, font) -> None:
        super().__init__(master, fg_color="transparent")
        self._title = title
        self._colors = colors
        self._font_family = _font_family(font)
        self._target: int | None = None
        self._shown: float | None = None
        self.canvas = tk.Canvas(
            self,
            width=148,
            height=108,
            highlightthickness=0,
            bd=0,
            bg=colors.background,
        )
        self.canvas.pack()
        self.caption = ctk.CTkLabel(
            self,
            text=title,
            font=font,
            text_color=colors.tick,
        )
        self.caption.pack(pady=(0, 2))
        self._paint()

    def set_colors(self, colors: MeterColors) -> None:
        self._colors = colors
        self.canvas.configure(bg=colors.background)
        self.caption.configure(text_color=colors.tick)
        self._paint()

    def set_reading(self, percent: int | None) -> None:
        self._target = None if percent is None else max(0, min(100, int(percent)))
        if self._target is None:
            self._shown = None
        elif self._shown is None:
            self._shown = float(self._target)
        else:
            self._shown = self._shown * 0.35 + float(self._target) * 0.65
        self._paint()

    def _paint(self) -> None:
        colors = self._colors
        canvas = self.canvas
        canvas.delete("all")
        cx, cy, radius = 74, 70, 56
        box = (cx - radius, cy - radius, cx + radius, cy + radius)
        zones = (
            (0, 60, colors.ok),
            (60, 85, colors.warn),
            (85, 100, colors.error),
        )
        for start_percent, end_percent, color in zones:
            span = (end_percent - start_percent) * 1.8
            start = 180 - end_percent * 1.8
            canvas.create_arc(
                *box,
                start=start,
                extent=span,
                style="arc",
                outline=color,
                width=10,
            )
        for mark in (0, 25, 50, 75, 100):
            angle = math.radians(needle_angle(mark))
            inner = radius - 18
            outer = radius - 6
            canvas.create_line(
                cx + inner * math.cos(angle),
                cy - inner * math.sin(angle),
                cx + outer * math.cos(angle),
                cy - outer * math.sin(angle),
                fill=colors.tick,
                width=2,
            )
        if self._shown is None:
            canvas.create_text(
                cx,
                cy - 6,
                text="n/a",
                fill=colors.text,
                font=(self._font_family, 14, "bold"),
            )
            return
        angle = math.radians(needle_angle(self._shown))
        length = radius - 22
        canvas.create_line(
            cx,
            cy,
            cx + length * math.cos(angle),
            cy - length * math.sin(angle),
            fill=colors.needle,
            width=3,
            capstyle="round",
        )
        canvas.create_oval(cx - 5, cy - 5, cx + 5, cy + 5, fill=colors.needle, outline=colors.needle)
        canvas.create_text(
            cx,
            cy + 18,
            text=f"{round(self._shown)}%",
            fill=colors.text,
            font=(self._font_family, 13, "bold"),
        )
