"""Order a channel and remember which videos are already saved."""

from __future__ import annotations

import datetime
import json
import os
import re
import time
import urllib.parse
from dataclasses import dataclass

from smartdownloader.naming import VIDEO_ID_RE, safe_filename, to_collection_url


def entry_timestamp(entry: dict) -> int | None:
    """Unix time from a flat playlist entry, when YouTube provided one."""

    for key in ("timestamp", "release_timestamp"):
        value = entry.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    upload = entry.get("upload_date")
    if isinstance(upload, str) and len(upload) == 8 and upload.isdigit():
        try:
            moment = datetime.datetime(
                int(upload[0:4]),
                int(upload[4:6]),
                int(upload[6:8]),
                tzinfo=datetime.timezone.utc,
            )
        except ValueError:
            return None
        return int(moment.timestamp())
    return None


def date_text(timestamp: int | None) -> str:
    if not isinstance(timestamp, int) or timestamp <= 0:
        return ""
    return datetime.datetime.fromtimestamp(timestamp, datetime.timezone.utc).strftime("%Y-%m-%d")


def sort_videos(videos: list[dict], order: str) -> list[dict]:
    """Newest first, or oldest first. Videos without a date keep the list order."""

    newest_first = order != "asc"

    def key(video: dict) -> tuple:
        stamp = video.get("timestamp")
        index = int(video.get("index") or 0)
        has_date = isinstance(stamp, int) and stamp > 0
        if newest_first:
            if has_date:
                return (0, -int(stamp), index)
            return (1, index, 0)
        if has_date:
            return (0, int(stamp), index)
        return (1, -index, 0)

    return sorted(videos, key=key)


def videos_per_run(batch: int, channel_limit: int) -> int:
    """How many missing videos this run takes. 0 means all of them.

    The Download tab's At a time value wins. When that is 0, the settings
    channel limit is used. When that is also 0, the rest of the channel is taken.
    """

    if batch > 0:
        return batch
    if channel_limit > 0:
        return channel_limit
    return 0


def select_batch(
    videos: list[dict],
    saved_ids: set[str],
    per_run: int,
) -> tuple[list[dict], list[dict]]:
    """Return ``(this run, still missing)`` in the already sorted order."""

    pending = [video for video in videos if video.get("id") not in saved_ids]
    if per_run > 0:
        return pending[:per_run], pending
    return list(pending), pending


def progress_path(video_folder: str, *, organize_by_channel: bool, channel_key: str) -> str:
    if organize_by_channel:
        return os.path.join(video_folder, "smartdownloader-progress.json")
    slug = safe_filename(channel_key)[:80] or "channel"
    return os.path.join(video_folder, f"smartdownloader-progress-{slug}.json")


def save_progress(
    path: str,
    *,
    channel: str,
    channel_id: str,
    url: str,
    sort: str,
    batch: int,
    videos: list[dict],
    saved_ids: set[str],
) -> None:
    rows = []
    for position, video in enumerate(videos):
        video_id = str(video.get("id") or "")
        if not video_id:
            continue
        raw_index = video.get("index")
        index = int(raw_index) if isinstance(raw_index, int) else position
        stamp = video.get("timestamp")
        timestamp = int(stamp) if isinstance(stamp, int) and stamp > 0 else None
        row = {
            "id": video_id,
            "title": str(video.get("title") or video_id),
            "date": str(video.get("date") or ""),
            "index": index,
            "downloaded": video_id in saved_ids,
        }
        if timestamp is not None:
            row["timestamp"] = timestamp
        rows.append(row)
    document = {
        "channel": channel,
        "channel_id": channel_id,
        "url": url,
        "sort": "asc" if sort == "asc" else "desc",
        "batch": max(0, batch),
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "videos": rows,
    }
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    temporary = path + ".writing"
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(document, handle, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


_UCID_RE = re.compile(r"^UC[\w-]{22}$")
_UCID_IN_PATH = re.compile(r"/(UC[\w-]{22})(?:/|$)")
_SOFT_PATH = re.compile(r"/(?:@|c/|user/)[^/]+", re.IGNORECASE)


def timestamp_from_date(value: str) -> int | None:
    """UTC midnight for a stored YYYY-MM-DD date."""

    if len(value) != 10 or value[4] != "-" or value[7] != "-":
        return None
    try:
        moment = datetime.datetime(
            int(value[0:4]),
            int(value[5:7]),
            int(value[8:10]),
            tzinfo=datetime.timezone.utc,
        )
    except ValueError:
        return None
    return int(moment.timestamp())


def playlist_head(limit: int) -> str:
    """yt-dlp ``playlist_items`` for the first ``limit`` entries.

    A bounded range stops the channel-list generator after that many videos.
    """

    return f"1:{max(1, int(limit))}"


def collection_key(url: str) -> str:
    """Identity for a channel Videos tab or a playlist."""

    text = url.strip()
    if not text:
        return ""
    normalized = to_collection_url(text).rstrip("/")
    parts = urllib.parse.urlparse(normalized)
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    elif host.startswith("m."):
        host = host[2:]
    list_id = (urllib.parse.parse_qs(parts.query).get("list") or [""])[0]
    if list_id:
        return f"list:{list_id}"
    path = urllib.parse.unquote(parts.path).rstrip("/")
    path = _SOFT_PATH.sub(lambda match: match.group(0).lower(), path)
    return f"{host}{path}"


def channel_id_in_url(url: str) -> str:
    text = url.strip()
    if not text:
        return ""
    path = urllib.parse.urlparse(to_collection_url(text)).path
    match = _UCID_IN_PATH.search(path)
    return match.group(1) if match else ""


def _ucid(value: str) -> str:
    value = value.strip()
    return value if _UCID_RE.fullmatch(value) else ""


def videos_from_document(document: dict) -> list[dict]:
    """Rebuild the video dicts ``sort_videos`` expects from a progress file.

    Older files store a date and the sorted order, and no timestamp or index.
    """

    rows = document.get("videos")
    if not isinstance(rows, list):
        return []
    parsed: list[dict] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        if not VIDEO_ID_RE.fullmatch(str(item.get("id") or "")):
            continue
        parsed.append(item)
    count = len(parsed)
    saved_sort = document.get("sort")
    videos: list[dict] = []
    for position, item in enumerate(parsed):
        video_id = str(item.get("id") or "")
        stamp = item.get("timestamp")
        if isinstance(stamp, (int, float)) and int(stamp) > 0:
            timestamp: int | None = int(stamp)
        else:
            timestamp = timestamp_from_date(str(item.get("date") or ""))
        raw_index = item.get("index")
        if isinstance(raw_index, int):
            index = raw_index
        elif saved_sort == "asc":
            index = count - 1 - position
        else:
            index = position
        videos.append(
            {
                "id": video_id,
                "title": str(item.get("title") or video_id),
                "url": f"https://www.youtube.com/watch?v={video_id}",
                "timestamp": timestamp,
                "index": index,
                "date": str(item.get("date") or "") or date_text(timestamp),
            }
        )
    return videos


def listing_caught_up(
    head: list[dict],
    known_ids: set[str],
    window: int,
    listed: int,
) -> bool:
    """True when this page reached a saved video or the end of the channel.

    ``listed`` is how many entries YouTube returned before private videos are
    skipped. A short filtered list can still have another page behind it.
    """

    if listed < window:
        return True
    return any(str(video.get("id") or "") in known_ids for video in head)


def merge_listing(saved: list[dict], head: list[dict]) -> list[dict]:
    """Add videos from the newest page that are missing from the saved list.

    New videos receive indexes before the saved ones so a list without dates
    still sorts newest first.
    """

    fresh_by_id = {
        str(video.get("id")): video
        for video in head
        if video.get("id")
    }
    updated: list[dict] = []
    known: set[str] = set()
    for video in saved:
        item = dict(video)
        video_id = str(item.get("id") or "")
        known.add(video_id)
        newer = fresh_by_id.get(video_id)
        if newer:
            if newer.get("title"):
                item["title"] = newer["title"]
            stamp = newer.get("timestamp")
            if isinstance(stamp, int) and stamp > 0:
                item["timestamp"] = stamp
                item["date"] = str(newer.get("date") or "") or date_text(stamp)
        updated.append(item)
    fresh = [video for video in head if video.get("id") and str(video["id"]) not in known]
    if not fresh:
        return updated
    indexes = [int(video["index"]) for video in updated if isinstance(video.get("index"), int)]
    base = min(indexes) if indexes else 0
    start = base - len(fresh)
    merged: list[dict] = []
    for offset, video in enumerate(fresh):
        item = dict(video)
        item["index"] = start + offset
        merged.append(item)
    merged.extend(updated)
    return merged


def _is_progress_name(name: str) -> bool:
    return name == "smartdownloader-progress.json" or (
        name.startswith("smartdownloader-progress-") and name.endswith(".json")
    )


def iter_progress_files(video_dir: str):
    """Progress files in the video folder and in one channel subfolder."""

    try:
        names = os.listdir(video_dir)
    except OSError:
        return
    for name in names:
        path = os.path.join(video_dir, name)
        if _is_progress_name(name) and os.path.isfile(path):
            yield path
            continue
        if not os.path.isdir(path):
            continue
        try:
            nested_names = os.listdir(path)
        except OSError:
            continue
        for nested in nested_names:
            if not _is_progress_name(nested):
                continue
            nested_path = os.path.join(path, nested)
            if os.path.isfile(nested_path):
                yield nested_path


def load_progress(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(document, dict):
        return None
    return document


@dataclass(frozen=True)
class SavedList:
    path: str
    channel: str
    channel_id: str
    url: str
    videos: list[dict]


def find_saved_list(video_dir: str, url: str, channel_id: str = "") -> SavedList | None:
    """Find the progress file for this channel or playlist.

    A matching URL wins. A channel id matches a channel list when the URLs
    differ, for example ``@name`` and ``/channel/UC…``. A playlist is matched
    by its list id only.
    """

    want_key = collection_key(url)
    want_id = _ucid(channel_id) or channel_id_in_url(url)
    best: tuple[tuple[int, str], SavedList] | None = None
    for path in iter_progress_files(video_dir):
        document = load_progress(path)
        if not document:
            continue
        file_url = str(document.get("url") or "")
        file_key = collection_key(file_url) if file_url else ""
        file_id = _ucid(str(document.get("channel_id") or "")) or channel_id_in_url(file_url)
        url_match = bool(want_key and file_key and want_key == file_key)
        id_match = bool(
            want_id
            and file_id
            and want_id == file_id
            and not want_key.startswith("list:")
            and not file_key.startswith("list:")
        )
        if not url_match and not id_match:
            continue
        videos = videos_from_document(document)
        if not videos:
            continue
        saved = SavedList(
            path=path,
            channel=str(document.get("channel") or "Collection"),
            channel_id=file_id,
            url=file_url,
            videos=videos,
        )
        rank = (1 if url_match else 0, str(document.get("updated") or ""))
        if best is None or rank > best[0]:
            best = (rank, saved)
    return best[1] if best else None
