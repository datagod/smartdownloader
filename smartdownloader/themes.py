"""Window themes. Standard keeps the blue look. The others replace the colors."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from smartdownloader.config import THEME_OPTIONS, app_dir


@dataclass(frozen=True)
class Palette:
    bg: tuple[str, str]
    card: tuple[str, str]
    top: tuple[str, str]
    text: tuple[str, str]
    muted: tuple[str, str]
    entry: tuple[str, str]
    entry_border: tuple[str, str]
    accent: tuple[str, str]
    accent_hover: tuple[str, str]
    accent_text: tuple[str, str]
    progress: tuple[str, str]
    track: tuple[str, str]
    idle: tuple[str, str]
    menu: tuple[str, str]
    menu_hover: tuple[str, str]
    radius: int
    frame_border: int
    frame_border_color: tuple[str, str]


@dataclass(frozen=True)
class Theme:
    key: str
    label: str
    blurb: str
    force_dark: bool
    font: str
    card_radius: int
    swatch: str
    muted: tuple[str, str]
    error: str
    accent: str
    ok: str
    warn: str
    info: str
    skip: str
    muted_tag: str
    bar_done: str
    bar_error: str
    bar_cancel: str
    cancel: str
    cancel_hover: str
    palette: Palette | None = None

    def phase_color(self, phase: str) -> str | None:
        colors = {
            "Resolving": self.info,
            "Downloading": self.info,
            "Saving transcript": self.info,
            "Transcribing": self.info,
            "Finished": self.ok,
            "Cancelled": self.warn,
            "Error": self.error,
        }
        return colors.get(phase)

    def bar_color(self, phase: str) -> str:
        colors = {
            "Finished": self.bar_done,
            "Error": self.bar_error,
            "Cancelled": self.bar_cancel,
        }
        return colors.get(phase, self.accent)


def _palette(**kwargs: object) -> Palette:
    return Palette(**kwargs)  # type: ignore[arg-type]


_STANDARD = Theme(
    key="standard",
    label="Standard",
    blurb="Blue window. Follows light or dark.",
    force_dark=False,
    font="Segoe UI",
    card_radius=12,
    swatch="#1F6AA5",
    muted=("gray30", "gray70"),
    error="#f1948a",
    accent="#1f6aa5",
    ok="#7dcea0",
    warn="#e0a85a",
    info="#8ecae6",
    skip="#8ecae6",
    muted_tag="#8a8a8a",
    bar_done="#2e8b57",
    bar_error="#a94442",
    bar_cancel="#b8860b",
    cancel="#8b3a3a",
    cancel_hover="#a84848",
)

_COLORFUL = Theme(
    key="colorful",
    label="Colorful",
    blurb="Hot pink, cyan, and gold.",
    force_dark=False,
    font="Segoe UI",
    card_radius=16,
    swatch="#ff2f86",
    muted=("#8a3d78", "#ffc2e8"),
    error="#ff2d55",
    accent="#ff2f86",
    ok="#00a86b",
    warn="#ff9f1c",
    info="#00b4d8",
    skip="#7b61ff",
    muted_tag="#c46bd4",
    bar_done="#00c853",
    bar_error="#ff1744",
    bar_cancel="#ff9100",
    cancel="#c2185b",
    cancel_hover="#e91e63",
    palette=_palette(
        bg=("#fff1e4", "#160818"),
        card=("#ffe0f2", "#311044"),
        top=("#ffd0c0", "#4a1868"),
        text=("#3d1258", "#fff4fb"),
        muted=("#8a3d78", "#ffc2e8"),
        entry=("#fffaf6", "#220818"),
        entry_border=("#ff4fa3", "#00e5ff"),
        accent=("#ff2f86", "#ff3d9a"),
        accent_hover=("#e0126a", "#ff7ab8"),
        accent_text=("#3d1258", "#fff4fb"),
        progress=("#ffb703", "#00e5ff"),
        track=("#ffc2e0", "#5a2078"),
        idle=("#ffb3d4", "#6a2888"),
        menu=("#fff0f6", "#2a1038"),
        menu_hover=("#ffd0ea", "#4a1860"),
        radius=16,
        frame_border=0,
        frame_border_color=("#ff8ac4", "#ff4fa3"),
    ),
)

_MAINFRAME = Theme(
    key="mainframe",
    label="Mainframe",
    blurb="Green text on a black screen.",
    force_dark=True,
    font="Consolas",
    card_radius=0,
    swatch="#33ff66",
    muted=("#1f8f3a", "#1f8f3a"),
    error="#ff5555",
    accent="#33ff66",
    ok="#39ff14",
    warn="#d6ff4a",
    info="#7cff6b",
    skip="#1f8f3a",
    muted_tag="#1f8f3a",
    bar_done="#33ff66",
    bar_error="#ff5555",
    bar_cancel="#d6ff4a",
    cancel="#3d1010",
    cancel_hover="#6a1818",
    palette=_palette(
        bg=("#000000", "#000000"),
        card=("#001400", "#001400"),
        top=("#002200", "#002200"),
        text=("#33ff66", "#33ff66"),
        muted=("#1f8f3a", "#1f8f3a"),
        entry=("#000000", "#000000"),
        entry_border=("#33ff66", "#33ff66"),
        accent=("#003300", "#003300"),
        accent_hover=("#005500", "#005500"),
        accent_text=("#39ff14", "#39ff14"),
        progress=("#33ff66", "#33ff66"),
        track=("#002200", "#002200"),
        idle=("#003300", "#003300"),
        menu=("#001400", "#001400"),
        menu_hover=("#004400", "#004400"),
        radius=0,
        frame_border=1,
        frame_border_color=("#33ff66", "#33ff66"),
    ),
)

_AMBER = Theme(
    key="amber",
    label="Amber",
    blurb="Amber text on a black screen.",
    force_dark=True,
    font="Consolas",
    card_radius=0,
    swatch="#ffb000",
    muted=("#a86b00", "#a86b00"),
    error="#ff6a3d",
    accent="#ffb000",
    ok="#ffe08a",
    warn="#ffbf00",
    info="#ffcc66",
    skip="#c4841a",
    muted_tag="#a86b00",
    bar_done="#ffb000",
    bar_error="#ff6a3d",
    bar_cancel="#ffe08a",
    cancel="#4a2208",
    cancel_hover="#7a3a10",
    palette=_palette(
        bg=("#100800", "#100800"),
        card=("#1a0e00", "#1a0e00"),
        top=("#2a1600", "#2a1600"),
        text=("#ffb000", "#ffb000"),
        muted=("#a86b00", "#a86b00"),
        entry=("#100800", "#100800"),
        entry_border=("#ffb000", "#ffb000"),
        accent=("#3a2200", "#3a2200"),
        accent_hover=("#5a3800", "#5a3800"),
        accent_text=("#ffcc66", "#ffcc66"),
        progress=("#ffb000", "#ffb000"),
        track=("#2a1600", "#2a1600"),
        idle=("#3a2200", "#3a2200"),
        menu=("#1a0e00", "#1a0e00"),
        menu_hover=("#4a2e00", "#4a2e00"),
        radius=0,
        frame_border=1,
        frame_border_color=("#ffb000", "#ffb000"),
    ),
)

_OCEAN = Theme(
    key="ocean",
    label="Ocean",
    blurb="Teal and deep navy.",
    force_dark=False,
    font="Segoe UI",
    card_radius=12,
    swatch="#1aa6a6",
    muted=("#1d6a78", "#9ad7d0"),
    error="#ff8fa3",
    accent="#128f8f",
    ok="#1f9d6a",
    warn="#e0a85a",
    info="#2ec4b6",
    skip="#5dade2",
    muted_tag="#6aa8b0",
    bar_done="#1f9d6a",
    bar_error="#c94c64",
    bar_cancel="#d4a017",
    cancel="#8b3a4a",
    cancel_hover="#a8485c",
    palette=_palette(
        bg=("#e7f6f6", "#03181e"),
        card=("#d4efef", "#062830"),
        top=("#c5e8ea", "#0a3a44"),
        text=("#06343c", "#e7fffb"),
        muted=("#1d6a78", "#9ad7d0"),
        entry=("#f7ffff", "#021216"),
        entry_border=("#1aa6a6", "#2ec4b6"),
        accent=("#0e8a8a", "#1aa6a6"),
        accent_hover=("#0b6e6e", "#3ad4c4"),
        accent_text=("#f4fffe", "#f4fffe"),
        progress=("#0e8a8a", "#2ec4b6"),
        track=("#b7e0e2", "#0d4550"),
        idle=("#8ec8cc", "#146070"),
        menu=("#e7f6f6", "#062830"),
        menu_hover=("#c5e8ea", "#0e4e5c"),
        radius=12,
        frame_border=0,
        frame_border_color=("#1aa6a6", "#2ec4b6"),
    ),
)

THEMES: tuple[Theme, ...] = (_STANDARD, _COLORFUL, _MAINFRAME, _AMBER, _OCEAN)
_BY_KEY = {theme.key: theme for theme in THEMES}


def theme_for(key: str) -> Theme:
    return _BY_KEY.get(key, _STANDARD)


def appearance_for(theme: str, appearance: str) -> str:
    """Mainframe and Amber stay dark. Other themes follow Appearance."""

    if theme_for(theme).force_dark:
        return "dark"
    if appearance in {"dark", "light", "system"}:
        return appearance
    return "dark"


def _pair(colors: tuple[str, str]) -> list[str]:
    return [colors[0], colors[1]]


def theme_document(theme: Theme) -> dict:
    """CustomTkinter theme file. Both entries match when the theme is always dark."""

    palette = theme.palette
    if palette is None:
        raise ValueError(f"{theme.key} uses the built-in blue theme")
    radius = palette.radius
    pill = 0 if radius == 0 else 1000
    return {
        "CTk": {"fg_color": _pair(palette.bg)},
        "CTkToplevel": {"fg_color": _pair(palette.bg)},
        "CTkFrame": {
            "corner_radius": radius,
            "border_width": palette.frame_border,
            "fg_color": _pair(palette.card),
            "top_fg_color": _pair(palette.top),
            "border_color": _pair(palette.frame_border_color),
        },
        "CTkButton": {
            "corner_radius": radius,
            "border_width": 0,
            "fg_color": _pair(palette.accent),
            "hover_color": _pair(palette.accent_hover),
            "border_color": _pair(palette.entry_border),
            "text_color": _pair(palette.accent_text),
            "text_color_disabled": _pair(palette.muted),
        },
        "CTkLabel": {
            "corner_radius": 0,
            "border_width": 0,
            "fg_color": "transparent",
            "border_color": _pair(palette.entry_border),
            "text_color": _pair(palette.text),
        },
        "CTkEntry": {
            "corner_radius": radius,
            "border_width": 2,
            "fg_color": _pair(palette.entry),
            "border_color": _pair(palette.entry_border),
            "text_color": _pair(palette.text),
            "placeholder_text_color": _pair(palette.muted),
        },
        "CTkCheckBox": {
            "corner_radius": radius,
            "border_width": 3,
            "fg_color": _pair(palette.accent),
            "border_color": _pair(palette.entry_border),
            "hover_color": _pair(palette.accent_hover),
            "checkmark_color": _pair(palette.accent_text),
            "text_color": _pair(palette.text),
            "text_color_disabled": _pair(palette.muted),
        },
        "CTkSwitch": {
            "corner_radius": 1000,
            "border_width": 3,
            "button_length": 0,
            "fg_color": _pair(palette.idle),
            "progress_color": _pair(palette.accent),
            "button_color": _pair(palette.text),
            "button_hover_color": _pair(palette.accent_text),
            "text_color": _pair(palette.text),
            "text_color_disabled": _pair(palette.muted),
        },
        "CTkRadioButton": {
            "corner_radius": 1000,
            "border_width_checked": 6,
            "border_width_unchecked": 3,
            "fg_color": _pair(palette.accent),
            "border_color": _pair(palette.entry_border),
            "hover_color": _pair(palette.accent_hover),
            "text_color": _pair(palette.text),
            "text_color_disabled": _pair(palette.muted),
        },
        "CTkProgressBar": {
            "corner_radius": pill,
            "border_width": 0,
            "fg_color": _pair(palette.track),
            "progress_color": _pair(palette.progress),
            "border_color": _pair(palette.entry_border),
        },
        "CTkSlider": {
            "corner_radius": pill,
            "button_corner_radius": pill,
            "border_width": 6,
            "button_length": 0,
            "fg_color": _pair(palette.track),
            "progress_color": _pair(palette.idle),
            "button_color": _pair(palette.accent),
            "button_hover_color": _pair(palette.accent_hover),
        },
        "CTkOptionMenu": {
            "corner_radius": radius,
            "fg_color": _pair(palette.accent),
            "button_color": _pair(palette.accent_hover),
            "button_hover_color": _pair(palette.accent_hover),
            "text_color": _pair(palette.accent_text),
            "text_color_disabled": _pair(palette.muted),
        },
        "CTkComboBox": {
            "corner_radius": radius,
            "border_width": 2,
            "fg_color": _pair(palette.entry),
            "border_color": _pair(palette.entry_border),
            "button_color": _pair(palette.idle),
            "button_hover_color": _pair(palette.accent_hover),
            "text_color": _pair(palette.text),
            "text_color_disabled": _pair(palette.muted),
        },
        "CTkScrollbar": {
            "corner_radius": pill,
            "border_spacing": 4,
            "fg_color": "transparent",
            "button_color": _pair(palette.idle),
            "button_hover_color": _pair(palette.accent),
        },
        "CTkSegmentedButton": {
            "corner_radius": radius,
            "border_width": 2,
            "fg_color": _pair(palette.track),
            "selected_color": _pair(palette.accent),
            "selected_hover_color": _pair(palette.accent_hover),
            "unselected_color": _pair(palette.track),
            "unselected_hover_color": _pair(palette.idle),
            "text_color": _pair(palette.accent_text),
            "text_color_disabled": _pair(palette.muted),
        },
        "CTkTextbox": {
            "corner_radius": radius,
            "border_width": palette.frame_border,
            "fg_color": _pair(palette.entry),
            "border_color": _pair(palette.entry_border),
            "text_color": _pair(palette.text),
            "scrollbar_button_color": _pair(palette.idle),
            "scrollbar_button_hover_color": _pair(palette.accent),
        },
        "CTkScrollableFrame": {"label_fg_color": _pair(palette.top)},
        "DropdownMenu": {
            "fg_color": _pair(palette.menu),
            "hover_color": _pair(palette.menu_hover),
            "text_color": _pair(palette.text),
        },
        "CTkFont": {
            "macOS": {"family": theme.font, "size": 13, "weight": "normal"},
            "Windows": {"family": theme.font, "size": 13, "weight": "normal"},
            "Linux": {"family": theme.font, "size": 13, "weight": "normal"},
        },
    }


def theme_file(theme: Theme) -> str:
    folder = os.path.join(app_dir(), "themes")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{theme.key}.json")
    document = theme_document(theme)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(document, handle, indent=2)
        handle.write("\n")
    return path


def apply_library_theme(theme: str, appearance: str) -> str:
    """Load colors before widgets are created. Returns the appearance mode used."""

    import customtkinter as ctk

    chosen = theme_for(theme)
    mode = appearance_for(chosen.key, appearance)
    ctk.set_appearance_mode(mode)
    if chosen.palette is None:
        ctk.set_default_color_theme("blue")
    else:
        ctk.set_default_color_theme(theme_file(chosen))
    return mode


def theme_keys() -> set[str]:
    return {key for key, _label in THEME_OPTIONS}
