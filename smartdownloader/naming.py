"""File names and YouTube URL classification."""

from __future__ import annotations

import os
import re
import urllib.parse

VIDEO_EXTENSIONS = (".mp4", ".mkv", ".webm", ".mov", ".m4a")
TRANSCRIPT_EXTENSIONS = (".txt",)
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

_YOUTUBE_HOSTS = {"youtube.com", "youtu.be", "music.youtube.com"}
_RESERVED_WINDOWS = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def clean_pasted_url(value: str) -> str:
    return value.strip().strip("<>\"'`")


def ensure_scheme(url: str) -> str:
    url = clean_pasted_url(url)
    if url.startswith("//"):
        return "https:" + url
    if not re.match(r"https?://", url, re.IGNORECASE):
        return "https://" + url
    return url


def normalize_youtube_url(url: str) -> str:
    parts = urllib.parse.urlparse(ensure_scheme(url))
    return urllib.parse.urlunparse(parts._replace(fragment=""))


def is_youtube_url(url: str) -> bool:
    try:
        host = urllib.parse.urlparse(ensure_scheme(url)).hostname or ""
    except ValueError:
        return False
    host = host.lower().rstrip(".")
    if host.startswith("www.") or host.startswith("m."):
        host = host.split(".", 1)[1]
    return host in _YOUTUBE_HOSTS or host.endswith(".youtube.com")


def classify_url(url: str) -> str:
    """Return ``video``, ``collection``, ``unknown``, or ``empty``."""

    raw = clean_pasted_url(url)
    if not raw:
        return "empty"
    if not is_youtube_url(raw):
        return "unknown"
    parts = urllib.parse.urlparse(ensure_scheme(raw))
    path = parts.path or "/"
    lowered = path.lower()
    if re.search(r"/(?:watch|shorts|live|embed|v)(?:/|$)", lowered) or _is_short_share(parts):
        return "video"
    if lowered.startswith("/playlist") or "list=" in (parts.query or "").lower():
        return "collection"
    if re.search(r"^/(?:@[^/]+|channel/[^/]+|c/[^/]+|user/[^/]+)", lowered):
        return "collection"
    if re.fullmatch(r"/UC[\w-]{22}", path):
        return "collection"
    return "unknown"


def _is_short_share(parts: urllib.parse.ParseResult) -> bool:
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host not in {"youtu.be"} and not host.endswith(".youtu.be"):
        return False
    slug = parts.path.strip("/").split("/", 1)[0]
    return bool(VIDEO_ID_RE.match(slug))


def to_collection_url(url: str) -> str:
    """Point a channel link at its Videos tab. Playlists stay as they are."""

    url = normalize_youtube_url(url)
    parts = urllib.parse.urlparse(url)
    if "/playlist" in parts.path.lower() or "list=" in (parts.query or "").lower():
        return url
    path = parts.path.rstrip("/")
    match = re.search(
        r"^(/(?:@[^/]+|channel/[^/]+|c/[^/]+|user/[^/]+|UC[\w-]{22}))(?:/(?P<tab>[^/]+))?$",
        path,
    )
    if not match:
        return url
    tab = (match.group("tab") or "").lower()
    if tab in {"videos", "shorts", "streams"}:
        kept = match.group(1) + "/" + match.group("tab")
        return urllib.parse.urlunparse(parts._replace(path=kept, fragment=""))
    return urllib.parse.urlunparse(
        parts._replace(path=match.group(1) + "/videos", query="", fragment="")
    )


def split_urls(text: str) -> list[str]:
    parts = re.split(r"\s+", text.strip())
    return [normalize_youtube_url(part) for part in parts if part.strip()]


def safe_filename(name: str) -> str:
    name = name.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    name = re.sub(r'[<>:"/\\|?*]', " ", name)
    name = re.sub(r"[\x00-\x1f]", "", name)
    name = re.sub(r"\s+", " ", name).strip().rstrip(". ")
    if not name:
        return "untitled"
    if name.upper() in _RESERVED_WINDOWS:
        return f"_{name}"
    return name


def make_stem(title: str, video_id: str, max_title: int = 80) -> str:
    title = safe_filename(title) or "video"
    suffix = f" - {video_id}"
    if len(title) > max_title:
        title = title[:max_title].rstrip(". ") or "video"
    return title + suffix


def fit_stem(folder: str, title: str, video_id: str, max_path: int = 240) -> str:
    """Keep ``folder/stem.mp4`` under the classic Windows path limit."""

    suffix = f" - {video_id}"
    title = safe_filename(title) or "video"
    folder = os.path.abspath(folder)
    budget = max_path - len(folder) - 1 - 4
    budget = max(budget, len(suffix) + 1)
    stem = title + suffix
    if len(stem) <= budget:
        return stem
    trimmed = title[: budget - len(suffix)].rstrip(". ") or "video"
    return trimmed + suffix


def video_outtmpl(directory: str, stem: str) -> str:
    """yt-dlp output template. Forward slashes, with literal percent signs escaped."""

    directory = os.path.abspath(directory).replace("\\", "/").replace("%", "%%")
    filename = stem.replace("%", "%%") + ".%(ext)s"
    return directory.rstrip("/") + "/" + filename


def subtitle_outtmpl(directory: str, video_id: str) -> str:
    directory = os.path.abspath(directory).replace("\\", "/").replace("%", "%%")
    filename = video_id.replace("%", "%%") + ".%(ext)s"
    return directory.rstrip("/") + "/" + filename


def is_saved_file(name: str, video_id: str, extensions: tuple[str, ...]) -> bool:
    lower = name.lower()
    if ".part" in lower or ".temp." in lower or re.search(r"\.f\d{1,4}\.", lower):
        return False
    for extension in extensions:
        if lower.endswith(f" - {video_id}{extension}".lower()):
            return True
    return False


def video_id_from_filename(name: str) -> str | None:
    """Video id from a finished ``Title - VideoId.ext`` file."""

    lower = name.lower()
    if ".part" in lower or ".temp." in lower or re.search(r"\.f\d{1,4}\.", lower):
        return None
    match = re.fullmatch(r".+ - ([A-Za-z0-9_-]{11})(\.[^.]+)", name)
    if not match or match.group(2).lower() not in VIDEO_EXTENSIONS:
        return None
    return match.group(1)


def saved_video_ids(root: str) -> set[str]:
    """Ids of finished videos in ``root`` and its immediate subfolders."""

    found: set[str] = set()
    if not root or not os.path.isdir(root):
        return found
    directories = [root]
    try:
        children = os.listdir(root)
    except OSError:
        return found
    for name in children:
        path = os.path.join(root, name)
        if os.path.isdir(path):
            directories.append(path)
    for directory in directories:
        try:
            names = os.listdir(directory)
        except OSError:
            continue
        for name in names:
            video_id = video_id_from_filename(name)
            if video_id:
                found.add(video_id)
    return found


def transcript_target(
    video_path: str,
    video_dir: str,
    transcript_dir: str,
    *,
    organize_by_channel: bool,
) -> tuple[str, str, str, str]:
    """Return ``(transcript path, title, video id, channel)`` for a saved video.

    A file this app already wrote is named ``Title - VideoId``. Reprocess
    overwrites that transcript when it is already in the transcript folder.
    """

    video_path = os.path.abspath(video_path)
    video_dir = os.path.abspath(video_dir)
    transcript_dir = os.path.abspath(transcript_dir)
    stem, _extension = os.path.splitext(os.path.basename(video_path))
    match = re.fullmatch(r"(?P<title>.+) - (?P<id>[A-Za-z0-9_-]{11})", stem)
    video_id = ""
    title = stem or "video"
    if match and VIDEO_ID_RE.match(match.group("id")):
        video_id = match.group("id")
        title = match.group("title").strip() or "video"
    parent = os.path.dirname(video_path)
    channel = ""
    if os.path.normcase(parent) != os.path.normcase(video_dir):
        channel = os.path.basename(parent)
    if video_id:
        existing = find_existing(transcript_dir, video_id, TRANSCRIPT_EXTENSIONS)
        if existing:
            return existing, title, video_id, channel
        folder = transcript_dir
        if organize_by_channel and channel:
            folder = os.path.join(transcript_dir, safe_filename(channel)[:60])
        return os.path.join(folder, fit_stem(folder, title, video_id) + ".txt"), title, video_id, channel
    folder = transcript_dir
    if organize_by_channel and channel:
        folder = os.path.join(transcript_dir, safe_filename(channel)[:60])
    return os.path.join(folder, (safe_filename(stem) or "transcript") + ".txt"), title, video_id, channel


def find_existing(root: str, video_id: str, extensions: tuple[str, ...]) -> str | None:
    """Find a finished file for ``video_id`` in ``root`` or one subfolder."""

    if not root or not os.path.isdir(root):
        return None

    def match(directory: str) -> str | None:
        try:
            names = os.listdir(directory)
        except OSError:
            return None
        for name in names:
            if is_saved_file(name, video_id, extensions):
                return os.path.join(directory, name)
        return None

    found = match(root)
    if found:
        return found
    try:
        children = os.listdir(root)
    except OSError:
        return None
    for name in children:
        path = os.path.join(root, name)
        if os.path.isdir(path):
            found = match(path)
            if found:
                return found
    return None


def shorten_path(path: str, limit: int = 42) -> str:
    path = os.path.normpath(path)
    if len(path) <= limit:
        return path
    keep = max(8, limit - 3)
    head = keep // 2
    tail = keep - head
    return path[:head] + "..." + path[-tail:]
