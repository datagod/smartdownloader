"""User settings stored under %APPDATA%\\SmartDownloader."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field

QUALITY_OPTIONS: list[tuple[str, str]] = [
    ("highest", "Highest available"),
    ("2160", "2160p (4K)"),
    ("1440", "1440p"),
    ("1080", "1080p"),
    ("720", "720p"),
    ("480", "480p"),
    ("360", "360p"),
]

LANGUAGE_OPTIONS: list[tuple[str, str]] = [
    ("best", "Best available"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("pt", "Portuguese"),
    ("it", "Italian"),
    ("ru", "Russian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("zh", "Chinese"),
    ("hi", "Hindi"),
    ("ar", "Arabic"),
]

APPEARANCE_OPTIONS: list[tuple[str, str]] = [
    ("dark", "Dark"),
    ("light", "Light"),
    ("system", "Match Windows"),
]

THEME_OPTIONS: list[tuple[str, str]] = [
    ("standard", "Standard"),
    ("colorful", "Colorful"),
    ("mainframe", "Mainframe"),
    ("amber", "Amber"),
    ("ocean", "Ocean"),
]

TRANSCRIPT_SOURCE_OPTIONS: list[tuple[str, str]] = [
    ("captions", "Download YouTube captions"),
    ("local", "Transcribe locally after download"),
]

WHISPER_MODEL_OPTIONS: list[tuple[str, str]] = [
    ("tiny", "Tiny (fastest)"),
    ("base", "Base"),
    ("small", "Small"),
    ("medium", "Medium"),
    ("large-v3", "Large (most accurate)"),
]

_LANGUAGE_CODE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})?$")
SPEAKER_COUNT_MIN = 1
SPEAKER_COUNT_MAX = 8


def quality_label(quality: str) -> str:
    for key, label in QUALITY_OPTIONS:
        if key == quality:
            return label
    return QUALITY_OPTIONS[0][1]


def language_label(language: str) -> str:
    for key, label in LANGUAGE_OPTIONS:
        if key == language:
            return label
    return language


def theme_label(theme: str) -> str:
    for key, label in THEME_OPTIONS:
        if key == theme:
            return label
    return THEME_OPTIONS[0][1]


def appearance_label(appearance: str) -> str:
    for key, label in APPEARANCE_OPTIONS:
        if key == appearance:
            return label
    return APPEARANCE_OPTIONS[0][1]


def transcript_source_label(source: str) -> str:
    for key, label in TRANSCRIPT_SOURCE_OPTIONS:
        if key == source:
            return label
    return TRANSCRIPT_SOURCE_OPTIONS[0][1]


def whisper_model_label(model: str) -> str:
    for key, label in WHISPER_MODEL_OPTIONS:
        if key == model:
            return label
    return WHISPER_MODEL_OPTIONS[1][1]


def select_format(quality: str, has_ffmpeg: bool) -> str:
    """yt-dlp format selector for the saved quality.

    Separate video and audio streams (the ``+`` form) need FFmpeg to merge.
    Without it, pick a single file so the download still finishes.
    """

    if quality not in {key for key, _label in QUALITY_OPTIONS}:
        quality = "highest"
    if not has_ffmpeg:
        if quality == "highest":
            return "best[ext=mp4]/best"
        return (
            f"best[height<={quality}][ext=mp4]/"
            f"best[height<={quality}]/best"
        )
    if quality == "highest":
        return "bestvideo+bestaudio/best"
    return (
        f"bestvideo[height<={quality}]+bestaudio/"
        f"best[height<={quality}]/best"
    )


def app_dir() -> str:
    base = os.environ.get("APPDATA")
    if not base:
        base = os.path.join(os.path.expanduser("~"), ".config")
    path = os.path.join(base, "SmartDownloader")
    os.makedirs(path, exist_ok=True)
    return path


def settings_path() -> str:
    return os.path.join(app_dir(), "settings.json")


def default_video_dir() -> str:
    return os.path.join(os.path.expanduser("~"), "Videos", "SmartDownloader")


def default_transcript_dir() -> str:
    return os.path.join(
        os.path.expanduser("~"), "Documents", "SmartDownloader", "Transcripts"
    )


def _as_bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    return default


def _as_dir(value: object, default: str) -> str:
    if isinstance(value, str) and value.strip():
        return os.path.abspath(os.path.expanduser(value.strip()))
    return default


def _as_limit(value: object) -> int:
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    return max(0, min(5000, number))


def _as_speaker_count(value: object) -> int:
    try:
        count = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 2
    if count < SPEAKER_COUNT_MIN or count > SPEAKER_COUNT_MAX:
        return 2
    return count


def _as_speaker_names(value: object, limit: int) -> list[str]:
    """Keep one cleaned name per speaker. Blank entries stay so later names keep their place."""

    if not isinstance(value, (list, tuple)):
        return []
    names: list[str] = []
    for item in value[:limit]:
        text = " ".join(str(item).replace(":", " ").split())
        if len(text) > 60:
            text = text[:60].rstrip()
        names.append(text)
    while names and not names[-1]:
        names.pop()
    return names


def _as_last_url(value: object) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if len(text) > 2048:
        return text[:2048]
    return text


URL_HISTORY_LIMIT = 100


def _as_url_history(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    history: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = _as_last_url(item)
        if not text or text in seen:
            continue
        seen.add(text)
        history.append(text)
        if len(history) >= URL_HISTORY_LIMIT:
            break
    return history


def remember_url_history(history: list[str], urls: list[str]) -> list[str]:
    """Most recent URL first. A repeat moves to the front."""

    newest: list[str] = []
    seen: set[str] = set()
    for url in reversed(urls):
        text = _as_last_url(url)
        if not text or text in seen:
            continue
        seen.add(text)
        newest.append(text)
    for url in history:
        text = _as_last_url(url)
        if not text or text in seen:
            continue
        seen.add(text)
        newest.append(text)
        if len(newest) >= URL_HISTORY_LIMIT:
            break
    return newest[:URL_HISTORY_LIMIT]


def _as_language(value: object) -> str:
    if value == "best":
        return "best"
    if isinstance(value, str) and _LANGUAGE_CODE.match(value):
        return value
    return "en"


def _as_choice(value: object, options: list[tuple[str, str]], default: str) -> str:
    allowed = {key for key, _label in options}
    if isinstance(value, str) and value in allowed:
        return value
    return default


@dataclass
class Settings:
    video_dir: str = ""
    transcript_dir: str = ""
    quality: str = "highest"
    language: str = "en"
    transcript_source: str = "captions"
    whisper_model: str = "base"
    detect_speakers: bool = False
    speaker_count: int = 2
    speaker_names: list[str] = field(default_factory=list)
    prefer_manual: bool = True
    allow_auto_captions: bool = True
    organize_by_channel: bool = True
    skip_existing: bool = True
    channel_limit: int = 0
    channel_sort: str = "desc"
    channel_batch: int = 0
    appearance: str = "dark"
    theme: str = "standard"
    cookies_file: str = ""
    last_url: str = ""
    url_history: list[str] = field(default_factory=list)
    convert_output_dir: str = ""

    def __post_init__(self) -> None:
        if not self.video_dir:
            self.video_dir = default_video_dir()
        if not self.transcript_dir:
            self.transcript_dir = default_transcript_dir()
        if self.quality not in {key for key, _label in QUALITY_OPTIONS}:
            self.quality = "highest"
        if self.appearance not in {key for key, _label in APPEARANCE_OPTIONS}:
            self.appearance = "dark"
        if self.theme not in {key for key, _label in THEME_OPTIONS}:
            self.theme = "standard"
        self.language = _as_language(self.language)
        self.transcript_source = _as_choice(
            self.transcript_source, TRANSCRIPT_SOURCE_OPTIONS, "captions"
        )
        self.whisper_model = _as_choice(self.whisper_model, WHISPER_MODEL_OPTIONS, "base")
        self.detect_speakers = _as_bool(self.detect_speakers, False)
        self.speaker_count = _as_speaker_count(self.speaker_count)
        self.speaker_names = _as_speaker_names(self.speaker_names, self.speaker_count)
        self.channel_limit = _as_limit(self.channel_limit)
        if self.channel_sort not in {"asc", "desc"}:
            self.channel_sort = "desc"
        self.channel_batch = _as_limit(self.channel_batch)
        self.video_dir = os.path.abspath(os.path.expanduser(self.video_dir))
        self.transcript_dir = os.path.abspath(os.path.expanduser(self.transcript_dir))
        self.cookies_file = self.cookies_file.strip()
        output_dir = self.convert_output_dir.strip()
        self.convert_output_dir = os.path.abspath(os.path.expanduser(output_dir)) if output_dir else ""
        self.last_url = _as_last_url(self.last_url)
        self.url_history = _as_url_history(self.url_history)
        if self.last_url and self.last_url not in self.url_history:
            self.url_history.insert(0, self.last_url)
            del self.url_history[URL_HISTORY_LIMIT:]
        elif not self.last_url and self.url_history:
            self.last_url = self.url_history[0]

    @classmethod
    def load(cls, path: str | None = None) -> Settings:
        path = path or settings_path()
        try:
            with open(path, encoding="utf-8") as handle:
                raw = json.load(handle)
        except (OSError, json.JSONDecodeError, UnicodeError):
            return cls()
        if not isinstance(raw, dict):
            return cls()
        return cls(
            video_dir=_as_dir(raw.get("video_dir"), default_video_dir()),
            transcript_dir=_as_dir(raw.get("transcript_dir"), default_transcript_dir()),
            quality=raw.get("quality") if isinstance(raw.get("quality"), str) else "highest",
            language=_as_language(raw.get("language")),
            transcript_source=_as_choice(
                raw.get("transcript_source"), TRANSCRIPT_SOURCE_OPTIONS, "captions"
            ),
            whisper_model=_as_choice(raw.get("whisper_model"), WHISPER_MODEL_OPTIONS, "base"),
            detect_speakers=_as_bool(raw.get("detect_speakers"), False),
            speaker_count=_as_speaker_count(raw.get("speaker_count")),
            speaker_names=_as_speaker_names(
                raw.get("speaker_names"),
                _as_speaker_count(raw.get("speaker_count")),
            ),
            prefer_manual=_as_bool(raw.get("prefer_manual"), True),
            allow_auto_captions=_as_bool(raw.get("allow_auto_captions"), True),
            organize_by_channel=_as_bool(raw.get("organize_by_channel"), True),
            skip_existing=_as_bool(raw.get("skip_existing"), True),
            channel_limit=_as_limit(raw.get("channel_limit")),
            channel_sort=raw.get("channel_sort") if isinstance(raw.get("channel_sort"), str) else "desc",
            channel_batch=_as_limit(raw.get("channel_batch")),
            appearance=raw.get("appearance") if isinstance(raw.get("appearance"), str) else "dark",
            theme=raw.get("theme") if isinstance(raw.get("theme"), str) else "standard",
            cookies_file=raw.get("cookies_file") if isinstance(raw.get("cookies_file"), str) else "",
            last_url=_as_last_url(raw.get("last_url")),
            url_history=_as_url_history(raw.get("url_history")),
            convert_output_dir=_as_dir(raw.get("convert_output_dir"), ""),
        )

    def save(self, path: str | None = None) -> None:
        path = path or settings_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(asdict(self), handle, indent=2)
            handle.write("\n")
