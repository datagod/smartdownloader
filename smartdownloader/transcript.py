"""Turn YouTube captions into a readable transcript."""

from __future__ import annotations

import html
import json
import re
from typing import Any

_TIME_LINE = re.compile(
    r"((?:(?:\d+):)?\d{1,2}:\d{2}[.,]\d{3})\s+-->\s+"
    r"((?:(?:\d+):)?\d{1,2}:\d{2}[.,]\d{3})"
)
_TIMESTAMP = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})")
_VTT_TAG = re.compile(r"</?[^>]+>")
_VTT_STAMP = re.compile(r"<\d{2}:\d{2}:\d{2}[.,]\d{3}>")
_IGNORED_LANGS = {"live_chat", "live-chat"}

_LANGUAGE_NAMES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "it": "Italian",
    "ru": "Russian",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "hi": "Hindi",
    "ar": "Arabic",
}


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strip_caption_markup(text: str) -> str:
    text = _VTT_STAMP.sub("", text)
    text = _VTT_TAG.sub("", text)
    text = html.unescape(text)
    text = text.replace("\xa0", " ").replace("\u200b", "")
    return normalize_space(text)


def parse_timestamp(value: str) -> float:
    match = _TIMESTAMP.fullmatch(value.strip())
    if not match:
        raise ValueError(f"Bad timestamp: {value}")
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    millis = int(match.group(4))
    return hours * 3600 + minutes * 60 + seconds + millis / 1000.0


def parse_timed_text(content: str) -> list[tuple[float, str]]:
    """Parse WebVTT or SRT cues into ``(start_seconds, text)``."""

    content = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    cues: list[tuple[float, str]] = []
    for block in re.split(r"\n\s*\n", content):
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        timing_index = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing_index is None:
            continue
        match = _TIME_LINE.search(lines[timing_index])
        if not match:
            continue
        text = strip_caption_markup(" ".join(lines[timing_index + 1 :]))
        if not text:
            continue
        cues.append((parse_timestamp(match.group(1)), text))
    return cues


def parse_json3(payload: str | dict[str, Any]) -> list[tuple[float, str]]:
    """Parse YouTube's json3 timed-text payload."""

    if isinstance(payload, str):
        payload = json.loads(payload.lstrip("\ufeff"))
    events = payload.get("events") if isinstance(payload, dict) else None
    if not isinstance(events, list):
        return []
    cues: list[tuple[float, str]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        segments = event.get("segs")
        if not isinstance(segments, list):
            continue
        parts: list[str] = []
        for segment in segments:
            if isinstance(segment, dict):
                parts.append(str(segment.get("utf8") or ""))
        text = normalize_space("".join(parts).replace("\n", " "))
        if not text:
            continue
        start_ms = event.get("tStartMs", 0)
        try:
            start = float(start_ms) / 1000.0
        except (TypeError, ValueError):
            start = 0.0
        cues.append((start, text))
    return cues


def _norm_word(token: str) -> str:
    return re.sub(r"[^\w']", "", token, flags=re.UNICODE).lower()


def collapse_rolling_captions(cues: list[tuple[float, str]]) -> list[tuple[float, str]]:
    """Collapse YouTube's rolling auto-captions into stable lines.

    Auto-captions repeat a growing line, then slide forward by a few words.
    Manual captions that do not overlap are left as separate lines.
    """

    output: list[tuple[float, str]] = []
    for start, text in cues:
        text = normalize_space(text)
        if not text:
            continue
        if not output:
            output.append((start, text))
            continue
        prev_start, prev = output[-1]
        if text == prev or prev.startswith(text):
            continue
        if text.startswith(prev):
            output[-1] = (prev_start, text)
            continue
        prev_words = prev.split()
        new_words = text.split()
        prev_norm = [_norm_word(word) for word in prev_words]
        new_norm = [_norm_word(word) for word in new_words]
        overlap = 0
        max_k = min(len(prev_norm), len(new_norm))
        for size in range(max_k, 0, -1):
            if prev_norm[-size:] == new_norm[:size] and any(prev_norm[-size:]):
                overlap = size
                break
        if overlap and overlap == len(new_words):
            continue
        prev_count = len(prev_words) or 1
        rolling = overlap >= 3 or (overlap >= 2 and overlap / prev_count >= 0.5)
        if overlap and rolling and overlap < len(new_words):
            addition = " ".join(new_words[overlap:]).strip()
            if addition:
                output[-1] = (prev_start, f"{prev} {addition}".strip())
            continue
        output.append((start, text))
    return output


def cues_from_subtitle(content: str, extension: str) -> list[tuple[float, str]]:
    extension = extension.lower().lstrip(".")
    cues: list[tuple[float, str]] = []
    if extension == "json3" or content.lstrip("\ufeff").lstrip().startswith("{"):
        try:
            cues = parse_json3(content)
        except json.JSONDecodeError:
            cues = []
    if not cues:
        cues = parse_timed_text(content)
    return collapse_rolling_captions(cues)


def caption_language_label(code: str, kind: str) -> str:
    base = code.split("-", 1)[0].lower()
    name = _LANGUAGE_NAMES.get(base, code)
    if kind == "local":
        source = "local"
    elif kind == "manual":
        source = "manual"
    else:
        source = "automatic"
    if code.lower().endswith("-orig"):
        return f"{name}, original audio ({source})"
    if code.lower() != base and base in _LANGUAGE_NAMES:
        return f"{name} [{code}] ({source})"
    return f"{name} ({source})"


def _usable_codes(codes: object) -> list[str]:
    if not isinstance(codes, dict):
        return []
    usable = []
    for code in codes:
        if not isinstance(code, str):
            continue
        lowered = code.lower()
        if lowered in _IGNORED_LANGS or "live" in lowered:
            continue
        usable.append(code)
    return usable


def _rank_specific(code: str, preferred: str) -> tuple[int, str]:
    lowered = code.lower()
    pref = preferred.lower()
    if lowered == pref:
        return (0, lowered)
    if lowered == f"{pref}-orig":
        return (1, lowered)
    return (2, lowered)


def _matches(code: str, preferred: str) -> bool:
    lowered = code.lower()
    pref = preferred.lower()
    return lowered == pref or lowered.startswith(pref + "-")


def _rank_best_manual(code: str) -> tuple[int, str]:
    lowered = code.lower()
    if lowered == "en":
        return (0, lowered)
    if lowered.startswith("en-"):
        return (1, lowered)
    return (2, lowered)


def _rank_best_auto(code: str) -> tuple[int, str]:
    lowered = code.lower()
    if lowered.endswith("-orig"):
        return (0, lowered)
    if lowered == "en":
        return (1, lowered)
    if lowered.startswith("en-"):
        return (2, lowered)
    return (3, lowered)


def choose_caption_track(
    info: dict[str, Any],
    preferred: str,
    prefer_manual: bool,
    allow_auto: bool,
) -> tuple[str, str] | None:
    """Pick ``(language_code, 'manual'|'automatic')`` from a yt-dlp info dict."""

    manual = _usable_codes(info.get("subtitles"))
    auto = _usable_codes(info.get("automatic_captions"))
    if preferred in {"best", "auto", ""}:
        manual_ranked = sorted(manual, key=_rank_best_manual)
        auto_ranked = sorted(auto, key=_rank_best_auto)
    else:
        manual_ranked = sorted(
            (code for code in manual if _matches(code, preferred)),
            key=lambda code: _rank_specific(code, preferred),
        )
        auto_ranked = sorted(
            (code for code in auto if _matches(code, preferred)),
            key=lambda code: _rank_specific(code, preferred),
        )
    if prefer_manual and manual_ranked:
        return manual_ranked[0], "manual"
    if allow_auto and auto_ranked:
        return auto_ranked[0], "automatic"
    return None


def format_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_duration(seconds: object) -> str | None:
    try:
        value = int(seconds)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    return format_timestamp(value)


def render_transcript(
    *,
    title: str,
    channel: str,
    video_id: str,
    url: str,
    uploaded: str,
    duration: str | None,
    captions: str,
    cues: list[tuple[float, str]],
) -> str:
    lines = [
        f"Title: {normalize_space(title) or video_id}",
        f"Channel: {normalize_space(channel) or 'Unknown'}",
        f"Video ID: {video_id}",
        f"URL: {url}",
        f"Uploaded: {uploaded or 'Unknown'}",
    ]
    if duration:
        lines.append(f"Duration: {duration}")
    lines.append(f"Captions: {captions}")
    lines.append("")
    if not cues:
        lines.append("(No captions available for this video.)")
        lines.append("")
    for start, text in cues:
        lines.append(f"[{format_timestamp(start)}] {text}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def format_upload_date(value: object) -> str:
    if isinstance(value, str) and re.fullmatch(r"\d{8}", value):
        return f"{value[:4]}-{value[4:6]}-{value[6:8]}"
    return "Unknown"
