"""Download YouTube videos and write plain-text transcripts."""

from __future__ import annotations

import os
import queue
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from smartdownloader.channel import (
    date_text,
    entry_timestamp,
    find_saved_list,
    listing_caught_up,
    merge_listing,
    playlist_head,
    progress_path,
    save_progress,
    select_batch,
    sort_videos,
    videos_per_run,
)
from smartdownloader.config import Settings, select_format
from smartdownloader.speech import (
    LocalTranscriptionError,
    TranscriptionCancelled,
    transcribe_media,
)
from smartdownloader.models import Pace, Progress, VideoResult, final_phase, summarize
from smartdownloader.pace import format_byte_speed
from smartdownloader.naming import (
    VIDEO_EXTENSIONS,
    VIDEO_ID_RE,
    classify_url,
    find_existing,
    fit_stem,
    is_youtube_url,
    normalize_youtube_url,
    safe_filename,
    saved_video_ids,
    subtitle_outtmpl,
    to_collection_url,
    transcript_target,
    video_outtmpl,
)
from smartdownloader.transcript import (
    caption_language_label,
    choose_caption_track,
    cues_from_subtitle,
    format_duration,
    format_upload_date,
    render_transcript,
)

Confirm = Callable[[str, int, int | None, str], bool]
ProgressCallback = Callable[[Progress], None]
ResultCallback = Callable[[VideoResult], None]
LogCallback = Callable[[str], None]
CancelCallback = Callable[[], bool]


@dataclass
class _TranscriptWork:
    """A video file that still needs its transcript written."""

    video_path: str | None
    transcript_path: str
    info: dict[str, Any]
    title: str
    video_id: str
    index: int
    total: int
    use_local: bool
    temp_dir: str | None
    track: tuple[str, str] | None


class _LaneProgress:
    """Keep the progress bar on the download while a transcript is also running."""

    def __init__(self, on_progress: ProgressCallback) -> None:
        self._on_progress = on_progress
        self._lock = threading.Lock()
        self._download: Progress | None = None
        self._transcript: Progress | None = None
        self._downloads_done = False

    def set_download(self, progress: Progress) -> None:
        with self._lock:
            self._download = progress
            self._publish()

    def set_transcript(self, progress: Progress) -> None:
        with self._lock:
            self._transcript = progress
            self._publish()

    def clear_transcript(self) -> None:
        with self._lock:
            self._transcript = None
            self._publish()

    def downloads_finished(self) -> None:
        with self._lock:
            self._downloads_done = True
            self._publish()

    def _publish(self) -> None:
        if self._downloads_done:
            if self._transcript is not None:
                self._on_progress(self._transcript)
            elif self._download is not None:
                self._on_progress(self._download)
            return
        if self._download is None:
            if self._transcript is not None:
                self._on_progress(self._transcript)
            return
        detail = self._download.detail
        transcript = self._transcript
        if transcript is not None and transcript.detail:
            detail = f"{detail}    Transcript: {transcript.title} — {transcript.detail}"
        self._on_progress(
            Progress(
                self._download.title,
                self._download.phase,
                self._download.percent,
                detail,
                pace=self._download.pace,
                side_pace=None if transcript is None else transcript.pace,
                step=self._download.step or (0 if transcript is None else transcript.step),
                steps=self._download.steps or (0 if transcript is None else transcript.steps),
            )
        )


class _TranscriptLane:
    """Write transcripts on one thread while the caller keeps downloading."""

    def __init__(
        self,
        finish: Callable[[_TranscriptWork], VideoResult],
        on_result: ResultCallback,
        cancelled: CancelCallback,
    ) -> None:
        self._finish = finish
        self._on_result = on_result
        self._cancelled = cancelled
        self._queue: queue.Queue[_TranscriptWork | None] = queue.Queue()
        self._lock = threading.Lock()
        self.results: list[VideoResult] = []
        self.stopped = False
        self._thread = threading.Thread(target=self._run, name="transcribe", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit(self, work: _TranscriptWork) -> None:
        self._queue.put(work)

    def record(self, result: VideoResult) -> None:
        with self._lock:
            if result.status == "cancelled":
                self.stopped = True
            else:
                self.results.append(result)
        self._on_result(result)

    def close(self) -> None:
        self._queue.put(None)
        while self._thread.is_alive():
            self._thread.join(0.2)

    def _run(self) -> None:
        while True:
            work = self._queue.get()
            try:
                if work is None:
                    return
                if self._cancelled():
                    _release_work(work)
                    continue
                try:
                    result = self._finish(work)
                except UserCancelled:
                    _release_work(work)
                    self.record(VideoResult(work.video_id, work.title, "cancelled", "Stopped", work.video_path))
                    continue
                except Exception as exc:
                    _release_work(work)
                    result = VideoResult(
                        work.video_id,
                        work.title,
                        "failed",
                        clean_error(exc),
                        work.video_path,
                    )
                self.record(result)
            finally:
                self._queue.task_done()


def _release_work(work: _TranscriptWork) -> None:
    if work.temp_dir:
        shutil.rmtree(work.temp_dir, ignore_errors=True)
        work.temp_dir = None

_ffmpeg_lock = threading.Lock()
_ffmpeg_path: str | None = None
_ffmpeg_ready = False
_runtime_lock = threading.Lock()
_runtimes: dict[str, dict[str, str]] | None = None
_IGNORED_WARNINGS = (
    "no impersonate target",
    "no supported javascript runtime",
)


class UserCancelled(Exception):
    def __init__(self) -> None:
        super().__init__("Cancelled by user")


def ffmpeg_path() -> str | None:
    """System FFmpeg if it is installed, otherwise the bundled binary."""

    global _ffmpeg_path, _ffmpeg_ready
    with _ffmpeg_lock:
        if _ffmpeg_ready:
            return _ffmpeg_path
        _ffmpeg_ready = True
        system = shutil.which("ffmpeg")
        if system:
            _ffmpeg_path = system
            return _ffmpeg_path
        try:
            import imageio_ffmpeg
        except ImportError:
            _ffmpeg_path = None
            return None
        try:
            _ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            _ffmpeg_path = None
        return _ffmpeg_path


def javascript_runtimes() -> dict[str, dict[str, str]]:
    """Runtimes yt-dlp can use to unlock full YouTube resolutions."""

    global _runtimes
    with _runtime_lock:
        if _runtimes is not None:
            return dict(_runtimes)
        found: dict[str, dict[str, str]] = {}
        for name in ("deno", "node", "bun", "quickjs"):
            path = shutil.which(name)
            if name == "quickjs" and not path:
                path = shutil.which("qjs")
            if path:
                found[name] = {"path": path}
        _runtimes = found
        return dict(found)


def tools_status() -> tuple[str, bool]:
    ffmpeg_text, ffmpeg_ok = ffmpeg_status()
    runtimes = javascript_runtimes()
    runtime_name = next(
        (name for name in ("deno", "node", "quickjs", "bun") if name in runtimes),
        None,
    )
    parts = [ffmpeg_text if ffmpeg_ok else "FFmpeg missing"]
    if runtime_name:
        parts.append(f"JavaScript: {runtime_name}")
    else:
        parts.append("Install Node.js 22+ for full quality")
    return "  ·  ".join(parts), ffmpeg_ok and runtime_name is not None


def ffmpeg_status() -> tuple[str, bool]:
    path = ffmpeg_path()
    if not path:
        return (
            "FFmpeg not found — downloads will use a single lower-quality file.",
            False,
        )
    system = shutil.which("ffmpeg")
    if system and os.path.abspath(system) == os.path.abspath(path):
        return "FFmpeg ready (system)", True
    return "FFmpeg ready (bundled)", True


def download_job(
    url: str,
    mode: str,
    settings: Settings,
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
    on_result: ResultCallback,
    on_log: LogCallback,
    confirm: Confirm,
) -> None:
    """Download one video, or every video in a channel or playlist."""

    try:
        _run_job(
            url,
            mode,
            settings,
            cancelled=cancelled,
            on_progress=on_progress,
            on_result=on_result,
            on_log=on_log,
            confirm=confirm,
        )
    except UserCancelled:
        on_log("Cancelled.")
        on_progress(Progress("Download cancelled", "Cancelled", 0, "Cancelled"))
    except Exception as exc:
        if _is_cancel(exc):
            on_log("Cancelled.")
            on_progress(Progress("Download cancelled", "Cancelled", 0, "Cancelled"))
            return
        message = clean_error(exc)
        on_log(message)
        on_progress(Progress("Download failed", "Error", 0, message))


def reprocess_files(
    paths: list[str],
    settings: Settings,
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
    on_result: ResultCallback,
    on_log: LogCallback,
) -> None:
    """Rewrite transcripts for videos that are already on disk."""

    results: list[VideoResult] = []
    stopped = False
    total = len(paths)
    try:
        for index, path in enumerate(paths, start=1):
            _check(cancelled)
            result = _reprocess_one(
                path,
                settings,
                cancelled=cancelled,
                on_progress=on_progress,
                on_log=on_log,
                index=index,
                total=total,
            )
            if result.status == "cancelled":
                stopped = True
                on_result(result)
                break
            results.append(result)
            on_result(result)
    except UserCancelled:
        stopped = True
    _finish(results, stopped or cancelled(), on_progress)


def _reprocess_one(
    video_path: str,
    settings: Settings,
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
    on_log: LogCallback,
    index: int,
    total: int,
) -> VideoResult:
    title = os.path.splitext(os.path.basename(video_path))[0] or video_path
    if not os.path.isfile(video_path):
        message = "The video file is no longer there"
        on_log(f"Failed: {title}: {message}")
        return VideoResult("", title, "failed", message)
    transcript_path, title, video_id, channel = transcript_target(
        video_path,
        settings.video_dir,
        settings.transcript_dir,
        organize_by_channel=settings.organize_by_channel,
    )
    info = {
        "id": video_id or "local-file",
        "title": title,
        "channel": channel or "Local file",
        "webpage_url": (
            f"https://www.youtube.com/watch?v={video_id}" if video_id else video_path
        ),
    }
    try:
        saved, note = _transcribe_local(
            video_path,
            transcript_path,
            info,
            settings,
            cancelled=cancelled,
            on_progress=on_progress,
            on_log=on_log,
            index=index,
            total=total,
            title=title,
        )
    except UserCancelled:
        return VideoResult(video_id, title, "cancelled", "Stopped", video_path, None)
    if saved:
        return VideoResult(video_id, title, "saved", "Saved", video_path, saved)
    return VideoResult(
        video_id,
        title,
        "no_captions",
        note or "No speech recognized",
        video_path,
        None,
    )


def _run_job(
    url: str,
    mode: str,
    settings: Settings,
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
    on_result: ResultCallback,
    on_log: LogCallback,
    confirm: Confirm,
) -> None:
    url = normalize_youtube_url(url)
    if not is_youtube_url(url):
        on_progress(
            Progress(
                "Download failed",
                "Error",
                0,
                "Only YouTube video, channel, and playlist links are supported.",
            )
        )
        return

    kind = classify_url(url)
    if mode == "video" and kind == "collection":
        on_progress(
            Progress(
                "This is a channel or playlist",
                "Error",
                0,
                "Switch to Entire channel to download every video.",
            )
        )
        return
    if kind == "unknown":
        on_progress(
            Progress(
                "Link not recognized",
                "Error",
                0,
                "Paste a link to a video, a channel, or a playlist.",
            )
        )
        return

    _check(cancelled)
    if not ffmpeg_path():
        on_log(
            "FFmpeg was not found. Each video will download as a single file, "
            "which is often lower than the highest resolution."
        )
    if not javascript_runtimes():
        on_log(
            "No JavaScript runtime was found. Install Node.js 22 or newer "
            "so the highest resolutions can be unlocked."
        )

    if mode == "channel":
        _download_collection(
            url,
            settings,
            cancelled=cancelled,
            on_progress=on_progress,
            on_result=on_result,
            on_log=on_log,
            confirm=confirm,
        )
        return

    on_progress(Progress("Looking up video…", "Resolving", None, "Reading video details"))
    result = _download_one(
        url,
        settings,
        cancelled=cancelled,
        on_progress=on_progress,
        on_log=on_log,
        index=1,
        total=1,
    )
    if result.status != "cancelled":
        on_result(result)
    _finish([result] if result.status != "cancelled" else [], result.status == "cancelled", on_progress)


def _download_collection(
    url: str,
    settings: Settings,
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
    on_result: ResultCallback,
    on_log: LogCallback,
    confirm: Confirm,
) -> None:
    on_progress(Progress("Looking up videos…", "Resolving", None, "Fetching the video list"))
    known_channel_id = ""
    if classify_url(url) == "video":
        on_log("This is a video link. Finding the channel it belongs to…")
        info = _probe(url, settings, cancelled, on_log)
        channel_url = info.get("channel_url") or info.get("uploader_url")
        if not channel_url:
            on_progress(
                Progress(
                    "Channel not found",
                    "Error",
                    0,
                    "Could not find the channel for this video.",
                )
            )
            return
        name = str(info.get("channel") or info.get("uploader") or "Channel")
        on_log(f"Channel: {name}")
        known_channel_id = str(info.get("channel_id") or "")
        url = str(channel_url)

    collection_url = to_collection_url(url)
    saved_list = find_saved_list(settings.video_dir, collection_url, known_channel_id)
    if saved_list is not None:
        name = saved_list.channel
        videos = saved_list.videos
        channel_id = saved_list.channel_id or known_channel_id
        total_estimate: int | None = len(videos)
        on_log(f"Using the saved channel list ({len(videos)} videos).")
        on_progress(Progress("Looking up videos…", "Resolving", None, "Checking for new videos"))
        on_log("Checking the channel for new videos.")
        added: int | None = None
        try:
            name, videos, total_estimate, channel_id, added = _refresh_saved_list(
                collection_url,
                settings,
                cancelled,
                on_log,
                name=name,
                videos=videos,
                channel_id=channel_id,
            )
        except UserCancelled:
            raise
        except Exception as exc:
            if _is_cancel(exc):
                raise
            detail = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
            on_log(f"Could not check for new videos. The saved list will be used. {detail}")
        if added is not None:
            if added:
                on_log(f"{added} new video(s) added to the saved list.")
            else:
                on_log("No new videos on the channel.")
    else:
        name, videos, total_estimate, channel_id, _listed = _list_videos(
            collection_url, settings, cancelled, on_log
        )
        if not videos and not collection_url.rstrip("/").endswith("/videos"):
            retry = to_collection_url(collection_url.rstrip("/") + "/videos")
            if retry != collection_url:
                on_log("No videos on that page. Trying the channel's Videos tab…")
                name, videos, total_estimate, channel_id, _listed = _list_videos(
                    retry, settings, cancelled, on_log
                )

    if not videos:
        on_progress(Progress(name, "Error", 0, "No downloadable videos found."))
        on_log("No downloadable videos found.")
        return

    _check(cancelled)
    ordered = sort_videos(videos, settings.channel_sort)
    if not any(isinstance(video.get("timestamp"), int) and video.get("timestamp") for video in ordered):
        on_log(
            "YouTube did not include dates. Newest first keeps the channel's list order, "
            "and oldest first reverses it."
        )
    saved = saved_video_ids(settings.video_dir)
    per_run = videos_per_run(settings.channel_batch, settings.channel_limit)
    chosen, pending = select_batch(ordered, saved, per_run)
    already = len(ordered) - len(pending)
    video_folder, _transcript_folder = _folders(settings, name)
    catalog = progress_path(
        video_folder,
        organize_by_channel=settings.organize_by_channel,
        channel_key=channel_id or name,
    )
    _write_channel_progress(
        catalog,
        name=name,
        channel_id=channel_id,
        url=collection_url,
        settings=settings,
        videos=ordered,
        saved=saved,
        on_log=on_log,
    )
    on_log(f"Progress file: {catalog}")
    order_label = "Newest first" if settings.channel_sort != "asc" else "Oldest first"
    if not chosen:
        on_log(f"Every video from {name} is already in the folder.")
        on_progress(Progress(name, "Finished", 100, "Every video is already in the folder."))
        return
    waiting = len(pending) - len(chosen)
    note = f"{order_label}. {already} already in the folder. {waiting} left after this run."
    on_log(f"{name}: {len(ordered)} video(s). Downloading {len(chosen)}. {note}")

    if not confirm(name, len(chosen), total_estimate or len(ordered), note):
        on_log("Channel download cancelled.")
        on_progress(Progress(name, "Cancelled", 0, "Cancelled"))
        return

    lanes = _LaneProgress(on_progress)
    if len(chosen) > 1:
        on_log(
            "Downloads and transcripts run together. "
            "The next video starts while the previous transcript is still being written."
        )

    def finish_transcript(work: _TranscriptWork) -> VideoResult:
        try:
            return _finish_transcript(
                work,
                settings,
                cancelled=cancelled,
                on_progress=lanes.set_transcript,
                on_log=on_log,
            )
        finally:
            lanes.clear_transcript()

    lane = _TranscriptLane(finish_transcript, on_result, cancelled)
    lane.start()
    stopped = False
    try:
        for index, video in enumerate(chosen, start=1):
            _check(cancelled)
            if index > 1:
                _pause(cancelled, 1.0)
            outcome = _download_one(
                video["url"],
                settings,
                cancelled=cancelled,
                on_progress=lanes.set_download,
                on_log=on_log,
                index=index,
                total=len(chosen),
                known_title=video["title"],
                defer_transcript=True,
            )
            if isinstance(outcome, _TranscriptWork):
                lane.submit(outcome)
            elif outcome.status == "cancelled":
                stopped = True
                on_result(outcome)
                break
            else:
                lane.record(outcome)
            saved = saved_video_ids(settings.video_dir)
            _write_channel_progress(
                catalog,
                name=name,
                channel_id=channel_id,
                url=collection_url,
                settings=settings,
                videos=ordered,
                saved=saved,
                on_log=on_log,
            )
    except UserCancelled:
        stopped = True
    finally:
        lanes.downloads_finished()
        lane.close()
    _finish(lane.results, stopped or lane.stopped or cancelled(), on_progress)


def _finish(results: list[VideoResult], cancelled: bool, on_progress: ProgressCallback) -> None:
    summary = summarize(results, cancelled)
    phase = final_phase(results, cancelled)
    percent = 0 if phase == "Error" and not results else 100
    title = "Ready" if phase == "Finished" else summary
    if phase == "Finished":
        title = summary
    on_progress(Progress(title, phase, percent, summary))


def _download_one(
    url: str,
    settings: Settings,
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
    on_log: LogCallback,
    index: int,
    total: int,
    known_title: str | None = None,
    defer_transcript: bool = False,
) -> VideoResult | _TranscriptWork:
    title = known_title or url
    try:
        _check(cancelled)
        _emit(
            on_progress,
            title,
            "Resolving",
            None,
            _scope("Reading video details", index, total),
        )
        info = _probe(url, settings, cancelled, on_log)
        return _download_probed(
            info,
            settings,
            cancelled=cancelled,
            on_progress=on_progress,
            on_log=on_log,
            index=index,
            total=total,
            defer_transcript=defer_transcript,
        )
    except UserCancelled:
        return VideoResult("", title, "cancelled", "Stopped")
    except Exception as exc:
        if _is_cancel(exc):
            return VideoResult("", title, "cancelled", "Stopped")
        message = clean_error(exc)
        on_log(f"Failed: {title}: {message}")
        _emit(on_progress, title, "Error", 0, _scope(message, index, total))
        return VideoResult("", title, "failed", message)


def _download_probed(
    info: dict[str, Any],
    settings: Settings,
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
    on_log: LogCallback,
    index: int,
    total: int,
    defer_transcript: bool = False,
) -> VideoResult | _TranscriptWork:
    if info.get("_type") in {"playlist", "multi_video"}:
        raise RuntimeError("This URL is a playlist. Switch to Entire channel.")

    video_id = str(info.get("id") or "")
    if not VIDEO_ID_RE.match(video_id):
        raise RuntimeError("Could not read a video id from this URL.")

    title = str(info.get("title") or video_id)
    channel = str(info.get("channel") or info.get("uploader") or "Unknown")
    if info.get("is_live") or info.get("live_status") in {"is_live", "is_upcoming"}:
        message = "Live and upcoming streams are skipped"
        on_log(f"Skipped: {title}: {message}")
        return VideoResult(video_id, title, "skipped", message)

    video_folder, transcript_folder = _folders(settings, channel)
    stem = fit_stem(video_folder, title, video_id)
    transcript_stem = fit_stem(transcript_folder, title, video_id)
    if len(transcript_stem) < len(stem):
        stem = transcript_stem
    transcript_path = os.path.join(transcript_folder, stem + ".txt")

    existing_video = find_existing(settings.video_dir, video_id, VIDEO_EXTENSIONS)
    existing_transcript = find_existing(settings.transcript_dir, video_id, (".txt",))
    need_video = not (settings.skip_existing and _nonempty(existing_video))
    need_transcript = not (settings.skip_existing and _nonempty(existing_transcript))

    if not need_video and not need_transcript:
        on_log(f"Skipped (already downloaded): {title}")
        _emit(
            on_progress,
            title,
            "Downloading",
            100,
            _scope("Already downloaded", index, total),
        )
        return VideoResult(
            video_id,
            title,
            "skipped",
            "Already downloaded",
            existing_video,
            existing_transcript,
        )

    use_local = need_transcript and settings.transcript_source == "local"
    track = None
    if need_transcript and not use_local and (
        settings.prefer_manual or settings.allow_auto_captions
    ):
        track = choose_caption_track(
            info,
            settings.language,
            settings.prefer_manual,
            settings.allow_auto_captions,
        )
        if track is None:
            on_log(f"No {settings.language} captions listed for {title}.")

    temp_dir = tempfile.mkdtemp(prefix="smartdownloader-")
    video_path = existing_video if not need_video else None
    try:
        _check(cancelled)
        if need_video:
            _emit(
                on_progress,
                title,
                "Downloading",
                0,
                _scope("Starting download", index, total),
            )
            stats = _emit_download(
                _watch_url(info, video_id),
                video_id,
                settings,
                video_folder,
                stem,
                temp_dir,
                track if need_transcript and not use_local else None,
                cancelled,
                on_progress,
                on_log,
                index,
                total,
                title,
            )
            video_path = find_existing(settings.video_dir, video_id, VIDEO_EXTENSIONS)
            if _nonempty(video_path):
                note = stats.line(title, _file_size(video_path))
                if note:
                    on_log(note)
        elif need_transcript and track is not None:
            _emit(
                on_progress,
                title,
                "Saving transcript",
                None,
                _scope("Downloading captions", index, total),
            )
            _emit_subtitles_only(
                _watch_url(info, video_id),
                video_id,
                settings,
                temp_dir,
                track,
                cancelled,
                on_log,
            )

        if need_video and not _nonempty(video_path):
            raise RuntimeError("The download finished without a video file.")

        if video_path:
            on_log(f"Video: {video_path}")

        if not need_transcript:
            if existing_transcript:
                return VideoResult(
                    video_id, title, "saved", "Saved", video_path, existing_transcript
                )
            return VideoResult(
                video_id,
                title,
                "no_captions",
                "No captions available",
                video_path,
                None,
            )

        work = _TranscriptWork(
            video_path=video_path,
            transcript_path=transcript_path,
            info=info,
            title=title,
            video_id=video_id,
            index=index,
            total=total,
            use_local=use_local,
            temp_dir=None if use_local else temp_dir,
            track=track,
        )
        if not use_local:
            temp_dir = None
        if defer_transcript:
            return work
        return _finish_transcript(
            work,
            settings,
            cancelled=cancelled,
            on_progress=on_progress,
            on_log=on_log,
        )
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


def _finish_transcript(
    work: _TranscriptWork,
    settings: Settings,
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
    on_log: LogCallback,
) -> VideoResult:
    """Write the transcript for a video that is already on disk."""

    try:
        if work.use_local:
            saved_transcript, transcript_note = _transcribe_local(
                work.video_path,
                work.transcript_path,
                work.info,
                settings,
                cancelled=cancelled,
                on_progress=on_progress,
                on_log=on_log,
                index=work.index,
                total=work.total,
                title=work.title,
            )
        else:
            saved_transcript, transcript_note = _save_caption_file(
                work,
                cancelled=cancelled,
                on_progress=on_progress,
                on_log=on_log,
            )
        if saved_transcript:
            return VideoResult(
                work.video_id,
                work.title,
                "saved",
                "Saved",
                work.video_path,
                saved_transcript,
            )
        return VideoResult(
            work.video_id,
            work.title,
            "no_captions",
            transcript_note or "No captions available",
            work.video_path,
            None,
        )
    finally:
        _release_work(work)


def _save_caption_file(
    work: _TranscriptWork,
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
    on_log: LogCallback,
) -> tuple[str | None, str | None]:
    _check(cancelled)
    subtitle_file = _find_subtitle(work.temp_dir or "")
    cues: list[tuple[float, str]] = []
    captions = "None"
    track = work.track
    if subtitle_file and track is not None:
        _emit(
            on_progress,
            work.title,
            "Saving transcript",
            None,
            _scope("Writing transcript", work.index, work.total),
        )
        extension = os.path.splitext(subtitle_file)[1]
        with open(subtitle_file, encoding="utf-8", errors="replace") as handle:
            cues = cues_from_subtitle(handle.read(), extension)
        captions = caption_language_label(track[0], track[1])
    if not cues:
        on_log(f"No captions saved for {work.title}.")
        return None, None
    _write_transcript(work.transcript_path, work.info, cues, captions)
    on_log(f"Transcript: {work.transcript_path}")
    return work.transcript_path, None


def _transcribe_local(
    video_path: str | None,
    transcript_path: str,
    info: dict[str, Any],
    settings: Settings,
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
    on_log: LogCallback,
    index: int,
    total: int,
    title: str,
) -> tuple[str | None, str | None]:
    """Transcribe a saved video. Returns ``(path, None)`` or ``(None, note)``."""

    if not _nonempty(video_path):
        note = "The video file is missing, so local transcription did not run"
        on_log(f"{title}: {note}.")
        return None, note
    assert video_path is not None
    _emit(
        on_progress,
        title,
        "Transcribing",
        None,
        _scope("Preparing local transcription", index, total),
    )

    def report(
        percent: float | None,
        detail: str,
        media_done: float | None = None,
        media_total: float | None = None,
    ) -> None:
        pace = None
        if (
            isinstance(media_done, (int, float))
            and isinstance(media_total, (int, float))
            and media_total > 0
        ):
            kind = "speakers" if "speaker" in detail.lower() else "transcript"
            pace = Pace(float(media_done), float(media_total), "media", kind)
        _emit(
            on_progress,
            title,
            "Transcribing",
            percent,
            _scope(detail, index, total),
            pace=pace,
            step=index,
            steps=total,
        )

    try:
        cues, captions = transcribe_media(
            video_path,
            language=settings.language,
            model_name=settings.whisper_model,
            cancelled=cancelled,
            on_progress=report,
            on_log=on_log,
            detect_speakers=settings.detect_speakers,
            speaker_count=settings.speaker_count,
            speaker_names=settings.speaker_names,
        )
    except TranscriptionCancelled as exc:
        raise UserCancelled() from exc
    except LocalTranscriptionError as exc:
        on_log(f"Local transcription failed for {title}: {exc}")
        return None, str(exc)
    if not cues:
        note = "No speech recognized"
        on_log(f"{title}: {note}.")
        return None, note
    _emit(
        on_progress,
        title,
        "Saving transcript",
        None,
        _scope("Writing transcript", index, total),
    )
    _write_transcript(transcript_path, info, cues, captions)
    on_log(f"Transcript: {transcript_path}")
    return transcript_path, None


_TRANSCODE_STEPS = {
    "Merger",
    "VideoRemuxer",
    "VideoConvertor",
    "Concat",
    "CopyStream",
    "FixupM3u8",
    "FixupStretched",
    "FixupTimestamp",
}
_SUBTITLE_SUFFIXES = (
    ".vtt",
    ".srt",
    ".ass",
    ".ttml",
    ".srv1",
    ".srv2",
    ".srv3",
    ".json",
    ".json3",
)


def _format_size(amount: float) -> str:
    size = max(0.0, amount)
    if size >= 1024 * 1024 * 1024:
        return f"{size / 1024 / 1024 / 1024:.2f} GB"
    if size >= 1024 * 1024:
        return f"{size / 1024 / 1024:.1f} MB"
    if size >= 1024:
        return f"{size / 1024:.0f} KB"
    return f"{size:.0f} B"


def _event_bytes(event: dict[str, Any]) -> float:
    for key in ("downloaded_bytes", "total_bytes"):
        value = event.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    return 0.0


def _is_subtitle_file(filename: str) -> bool:
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return name.endswith(_SUBTITLE_SUFFIXES)


def format_download_performance(
    title: str,
    downloaded: float,
    download_seconds: float,
    produced: float,
    transcode_seconds: float,
) -> str | None:
    """One log line for a finished download and, when it ran, the transcode."""

    if downloaded <= 0 or download_seconds <= 0:
        return None
    label = f"{title}: " if title else ""
    downloaded_text = _format_size(downloaded)
    download_rate = format_byte_speed(downloaded / download_seconds)
    if transcode_seconds < 0.05 or produced <= 0:
        return f"{label}Downloaded {downloaded_text} at {download_rate}."
    transcode_rate = format_byte_speed(produced / transcode_seconds)
    if abs(produced - downloaded) <= max(downloaded * 0.01, 1):
        transcode_text = f"Transcoded at {transcode_rate}."
    else:
        transcode_text = f"Transcoded {_format_size(produced)} at {transcode_rate}."
    return f"{label}Downloaded {downloaded_text} at {download_rate}. {transcode_text}"


class _DownloadPerformance:
    """Bytes and timings collected from yt-dlp while one video is saved."""

    def __init__(self) -> None:
        self.transcode_seconds = 0.0
        self._files: dict[str, tuple[float, float]] = {}
        self._anonymous = 0
        self._wall_start: float | None = None
        self._wall_end: float | None = None
        self._transcode_open: dict[str, float] = {}

    def note_progress(self, event: dict[str, Any], now: float) -> None:
        status = event.get("status")
        if status not in {"downloading", "finished"}:
            return
        if self._wall_start is None:
            self._wall_start = now
        if status != "finished":
            return
        key = self._file_key(event)
        if _is_subtitle_file(key):
            return
        size = _event_bytes(event)
        if size <= 0:
            return
        elapsed = event.get("elapsed")
        seconds = float(elapsed) if isinstance(elapsed, (int, float)) and elapsed > 0 else 0.0
        previous = self._files.get(key)
        if previous is None:
            self._files[key] = (size, seconds)
        else:
            self._files[key] = (max(previous[0], size), seconds or previous[1])
        self._wall_end = now

    def note_postprocessor(self, event: dict[str, Any], now: float) -> None:
        name = str(event.get("postprocessor") or "")
        if name not in _TRANSCODE_STEPS:
            return
        status = event.get("status")
        if status == "started":
            self._transcode_open[name] = now
        elif status == "finished":
            began = self._transcode_open.pop(name, None)
            if began is not None and now > began:
                self.transcode_seconds += now - began

    def download_seconds(self) -> float:
        samples = list(self._files.values())
        if not samples:
            return 0.0
        elapsed = [seconds for _size, seconds in samples]
        if all(seconds > 0 for seconds in elapsed):
            return sum(elapsed)
        if (
            self._wall_start is not None
            and self._wall_end is not None
            and self._wall_end > self._wall_start
        ):
            return self._wall_end - self._wall_start
        return sum(seconds for seconds in elapsed if seconds > 0)

    def line(self, title: str, produced: int | None = None) -> str | None:
        downloaded = sum(size for size, _seconds in self._files.values())
        seconds = self.download_seconds()
        if downloaded <= 0 or seconds <= 0:
            return None
        output = float(produced) if produced and produced > 0 else downloaded
        return format_download_performance(
            title,
            downloaded,
            seconds,
            output,
            self.transcode_seconds,
        )

    def _file_key(self, event: dict[str, Any]) -> str:
        filename = event.get("filename") or event.get("tmpfilename") or ""
        text = str(filename).strip()
        if text:
            return text
        self._anonymous += 1
        return f"#{self._anonymous}"


def _file_size(path: str | None) -> int | None:
    if not path:
        return None
    try:
        size = os.path.getsize(path)
    except OSError:
        return None
    return size if size > 0 else None


def _emit_download(
    url: str,
    video_id: str,
    settings: Settings,
    video_folder: str,
    stem: str,
    temp_dir: str,
    track: tuple[str, str] | None,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
    on_log: LogCallback,
    index: int,
    total: int,
    title: str,
) -> _DownloadPerformance:
    stats = _DownloadPerformance()
    last_emit = 0.0

    def hook(event: dict[str, Any]) -> None:
        nonlocal last_emit
        _check(cancelled)
        stats.note_progress(event, time.monotonic())
        status = event.get("status")
        now = time.monotonic()
        if status == "downloading" and now - last_emit < 0.25:
            return
        last_emit = now
        if status == "downloading":
            percent = _percent_from_hook(event)
            detail = _hook_detail(event)
            _emit(
                on_progress,
                title,
                "Downloading",
                percent,
                _scope(detail, index, total),
                pace=_download_pace(event, percent),
                step=index,
                steps=total,
            )
        elif status == "finished":
            _emit(
                on_progress,
                title,
                "Downloading",
                100,
                _scope("Processing file", index, total),
                step=index,
                steps=total,
            )

    opts = _common_opts(settings, cancelled, on_log)
    opts["format"] = select_format(settings.quality, ffmpeg_path() is not None)
    opts["outtmpl"] = {
        "default": video_outtmpl(video_folder, stem),
        "subtitle": subtitle_outtmpl(temp_dir, video_id),
    }
    opts["progress_hooks"] = [hook]
    opts["postprocessor_hooks"] = [
        lambda event: _note_postprocessor(stats, event, cancelled)
    ]
    if track is not None:
        _apply_subtitle_opts(opts, track)
    _process(url, opts)
    return stats


def _note_postprocessor(
    stats: _DownloadPerformance,
    event: dict[str, Any],
    cancelled: CancelCallback,
) -> None:
    _check(cancelled)
    stats.note_postprocessor(event, time.monotonic())


def _emit_subtitles_only(
    url: str,
    video_id: str,
    settings: Settings,
    temp_dir: str,
    track: tuple[str, str],
    cancelled: CancelCallback,
    on_log: LogCallback,
) -> None:
    opts = _common_opts(settings, cancelled, on_log)
    opts["skip_download"] = True
    _apply_subtitle_opts(opts, track)
    subtitle_template = subtitle_outtmpl(temp_dir, video_id)
    opts["outtmpl"] = {"default": subtitle_template, "subtitle": subtitle_template}
    _process(url, opts)


def _apply_subtitle_opts(opts: dict[str, Any], track: tuple[str, str]) -> None:
    """Ask yt-dlp for one caption track.

    Language filters are regular expressions. Anchor them so ``en`` does not
    also match a language whose code merely contains those letters.
    """

    lang, kind = track
    opts["writesubtitles"] = kind == "manual"
    opts["writeautomaticsub"] = kind == "automatic"
    opts["subtitleslangs"] = ["^" + re.escape(lang) + "$"]
    opts["subtitlesformat"] = "json3/vtt/srt"


def _probe(
    url: str,
    settings: Settings,
    cancelled: CancelCallback,
    on_log: LogCallback,
) -> dict[str, Any]:
    opts = _common_opts(settings, cancelled, on_log)
    opts["skip_download"] = True
    yt_dlp = _yt_dlp()
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    if not isinstance(info, dict):
        raise RuntimeError("YouTube did not return video details.")
    return info


def _watch_url(info: dict[str, Any], video_id: str) -> str:
    for key in ("webpage_url", "original_url", "url"):
        value = info.get(key)
        if isinstance(value, str) and value.startswith("http"):
            return value
    return f"https://www.youtube.com/watch?v={video_id}"


def _process(url: str, opts: dict[str, Any]) -> None:
    """Download with a fresh extraction.

    Reusing a probed info dict would run yt-dlp's processing twice and can
    drop formats or captions. A second request is the reliable path.
    """

    yt_dlp = _yt_dlp()
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    if not isinstance(info, dict):
        raise RuntimeError("YouTube did not return video details.")


def _write_channel_progress(
    path: str,
    *,
    name: str,
    channel_id: str,
    url: str,
    settings: Settings,
    videos: list[dict],
    saved: set[str],
    on_log: LogCallback,
) -> None:
    try:
        save_progress(
            path,
            channel=name,
            channel_id=channel_id,
            url=url,
            sort=settings.channel_sort,
            batch=videos_per_run(settings.channel_batch, settings.channel_limit),
            videos=videos,
            saved_ids=saved,
        )
    except OSError as exc:
        on_log(f"Could not write the progress file: {exc}")


def _list_videos(
    url: str,
    settings: Settings,
    cancelled: CancelCallback,
    on_log: LogCallback,
    limit: int | None = None,
) -> tuple[str, list[dict], int | None, str, int]:
    opts = _common_opts(settings, cancelled, on_log)
    opts["extract_flat"] = "in_playlist"
    opts["skip_download"] = True
    opts["noplaylist"] = False
    opts["ignoreerrors"] = True
    if limit is not None and limit > 0:
        opts["playlist_items"] = playlist_head(limit)
    # Relative dates such as "3 years ago" become timestamps for sorting.
    opts["extractor_args"] = {"youtubetab": {"approximate_date": ["yes"]}}
    yt_dlp = _yt_dlp()
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    _check(cancelled)
    if not isinstance(info, dict):
        raise RuntimeError("YouTube did not return the channel list.")
    name = str(info.get("channel") or info.get("uploader") or info.get("title") or "Collection")
    name = re.sub(r"\s+-\s+Videos$", "", name).strip() or "Collection"
    channel_id = str(info.get("channel_id") or info.get("uploader_id") or info.get("id") or "")
    total = info.get("playlist_count") or info.get("n_entries")
    try:
        total_estimate = int(total) if total else None
    except (TypeError, ValueError):
        total_estimate = None
    videos: list[dict] = []
    listed = 0
    for entry in info.get("entries") or []:
        _check(cancelled)
        listed += 1
        if not isinstance(entry, dict):
            continue
        video_id = str(entry.get("id") or "")
        if not VIDEO_ID_RE.match(video_id):
            url_field = str(entry.get("url") or "")
            if VIDEO_ID_RE.match(url_field):
                video_id = url_field
            else:
                continue
        title = str(entry.get("title") or video_id)
        if title in {"[Private video]", "[Deleted video]"}:
            continue
        stamp = entry_timestamp(entry)
        videos.append(
            {
                "id": video_id,
                "title": title,
                "url": f"https://www.youtube.com/watch?v={video_id}",
                "timestamp": stamp,
                "index": len(videos),
                "date": date_text(stamp),
            }
        )
    return name, videos, total_estimate, channel_id, listed


def _refresh_saved_list(
    url: str,
    settings: Settings,
    cancelled: CancelCallback,
    on_log: LogCallback,
    *,
    name: str,
    videos: list[dict],
    channel_id: str,
) -> tuple[str, list[dict], int | None, str, int]:
    """Check the newest videos and add any that are missing from the saved list.

    The first request is one page. It grows only when every video on that page
    is new. A full channel list is read when the new videos fill several pages.
    """

    known = {str(video.get("id") or "") for video in videos}
    window = 30
    while True:
        _check(cancelled)
        fresh_name, head, total, fresh_id, listed = _list_videos(
            url, settings, cancelled, on_log, limit=window
        )
        if fresh_name and fresh_name != "Collection":
            name = fresh_name
        if fresh_id:
            channel_id = fresh_id
        if listing_caught_up(head, known, window, listed):
            added = sum(1 for video in head if str(video.get("id") or "") not in known)
            merged = merge_listing(videos, head)
            estimate = total if isinstance(total, int) and total > 0 else len(merged)
            return name, merged, estimate, channel_id, added
        if window >= 240:
            on_log("Many new videos. Reading the full channel list.")
            full_name, full, full_total, full_id, _listed = _list_videos(
                url, settings, cancelled, on_log
            )
            if not full:
                return name, videos, len(videos), channel_id, 0
            added = sum(1 for video in full if str(video.get("id") or "") not in known)
            return full_name or name, full, full_total, full_id or channel_id, added
        window *= 3
        on_log("Looking further down the channel list.")


def _folders(settings: Settings, channel: str) -> tuple[str, str]:
    subfolder = safe_filename(channel)[:60] if settings.organize_by_channel else ""
    video_folder = os.path.join(settings.video_dir, subfolder)
    transcript_folder = os.path.join(settings.transcript_dir, subfolder)
    os.makedirs(video_folder, exist_ok=True)
    os.makedirs(transcript_folder, exist_ok=True)
    return video_folder, transcript_folder


def _write_transcript(
    path: str,
    info: dict[str, Any],
    cues: list[tuple[float, str]],
    captions: str,
) -> None:
    video_id = str(info.get("id") or "")
    content = render_transcript(
        title=str(info.get("title") or video_id),
        channel=str(info.get("channel") or info.get("uploader") or "Unknown"),
        video_id=video_id,
        url=str(info.get("webpage_url") or f"https://www.youtube.com/watch?v={video_id}"),
        uploaded=format_upload_date(info.get("upload_date")),
        duration=format_duration(info.get("duration")),
        captions=captions,
        cues=cues,
    )
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = path + ".writing"
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    os.replace(temporary, path)


def _find_subtitle(directory: str) -> str | None:
    if not os.path.isdir(directory):
        return None
    found: list[str] = []
    for name in os.listdir(directory):
        lower = name.lower()
        if lower.endswith((".json3", ".vtt", ".srt")):
            found.append(os.path.join(directory, name))
    if not found:
        return None
    found.sort(key=lambda path: (0 if path.lower().endswith(".json3") else 1, path))
    return found[0]


def _common_opts(
    settings: Settings,
    cancelled: CancelCallback,
    on_log: LogCallback,
) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": False,
        "noprogress": True,
        "noplaylist": True,
        "socket_timeout": 30,
        "retries": 5,
        "fragment_retries": 5,
        "extractor_retries": 3,
        "concurrent_fragment_downloads": 4,
        "windowsfilenames": True,
        "ignoreerrors": False,
        "continuedl": True,
        "overwrites": True,
        "logger": _YtLogger(on_log, cancelled),
    }
    ffmpeg = ffmpeg_path()
    if ffmpeg:
        opts["ffmpeg_location"] = ffmpeg
        opts["merge_output_format"] = "mp4"
    runtimes = javascript_runtimes()
    if runtimes:
        opts["js_runtimes"] = runtimes
    try:
        import yt_dlp_ejs  # noqa: F401
    except ImportError:
        opts["remote_components"] = ["ejs:github"]
    cookies = settings.cookies_file.strip()
    if cookies:
        if os.path.isfile(cookies):
            opts["cookiefile"] = cookies
        else:
            on_log(f"Warning: cookies file not found, continuing without it: {cookies}")
    return opts


def _download_pace(event: dict[str, Any], percent: float | None) -> Pace | None:
    downloaded = event.get("downloaded_bytes") or 0
    total = event.get("total_bytes") or event.get("total_bytes_estimate")
    try:
        if total and float(total) > 0:
            return Pace(float(downloaded), float(total), "bytes", "download")
    except (TypeError, ValueError):
        return None
    if percent is None:
        return None
    return Pace(float(percent), 100.0, "percent", "download")


def _percent_from_hook(event: dict[str, Any]) -> float | None:
    downloaded = event.get("downloaded_bytes") or 0
    total = event.get("total_bytes") or event.get("total_bytes_estimate")
    try:
        if total:
            return max(0.0, min(100.0, float(downloaded) * 100.0 / float(total)))
        fragments = event.get("fragment_count")
        if fragments:
            index = event.get("fragment_index") or 0
            return max(0.0, min(100.0, float(index) * 100.0 / float(fragments)))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return None


def _hook_detail(event: dict[str, Any]) -> str:
    parts: list[str] = ["Downloading"]
    speed = event.get("speed")
    eta = event.get("eta")
    if isinstance(speed, (int, float)) and speed > 0:
        if speed >= 1024 * 1024:
            parts.append(f"{speed / 1024 / 1024:.1f} MB/s")
        elif speed >= 1024:
            parts.append(f"{speed / 1024:.0f} KB/s")
        else:
            parts.append(f"{speed:.0f} B/s")
    if isinstance(eta, (int, float)) and eta >= 0:
        parts.append(f"ETA {_format_eta(int(eta))}")
    return " · ".join(parts)


def _format_eta(seconds: int) -> str:
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _scope(text: str, index: int, total: int) -> str:
    if total > 1:
        prefix = f"Video {index} of {total}"
        return f"{prefix} · {text}" if text else prefix
    return text


def _emit(
    on_progress: ProgressCallback,
    title: str,
    phase: str,
    percent: float | None,
    detail: str,
    pace: Pace | None = None,
    step: int = 0,
    steps: int = 0,
) -> None:
    on_progress(
        Progress(
            title,
            phase,
            percent,
            detail,
            pace=pace,
            step=step,
            steps=steps,
        )
    )


def _pause(cancelled: CancelCallback, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _check(cancelled)
        time.sleep(0.1)


def _check(cancelled: CancelCallback) -> None:
    if cancelled():
        raise UserCancelled()


def _nonempty(path: str | None) -> bool:
    if not path:
        return False
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False


def clean_error(exc: BaseException) -> str:
    text = str(exc).strip() or exc.__class__.__name__
    text = re.sub(r"^ERROR:\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    lowered = text.lower()
    if any(phrase in lowered for phrase in ("sign in", "not a bot", "confirm your age")):
        text += " Add a cookies.txt file in Settings if this video needs a signed-in browser."
    return text[:500]


def _is_cancel(exc: BaseException) -> bool:
    if isinstance(exc, UserCancelled) or exc.__class__.__name__ == "DownloadCancelled":
        return True
    return "cancelled by user" in str(exc).lower()


_API_PAGE = re.compile(r"page\s+(\d+)\s*:\s*Downloading API JSON", re.IGNORECASE)
_LIST_PAGE = re.compile(r"Downloading page\s+(\d+)", re.IGNORECASE)


def _listing_note(message: str) -> str | None:
    """YouTube returns a channel list in slices. Say that in plain language."""

    match = _API_PAGE.search(message)
    if match:
        return f"Reading the channel list, page {int(match.group(1))}"
    match = _LIST_PAGE.search(message)
    if match:
        return f"Reading the channel list, page {int(match.group(1))}"
    if "Downloading API" in message:
        return "Reading the channel list"
    return None


class _YtLogger:
    def __init__(self, on_log: LogCallback, cancelled: CancelCallback) -> None:
        self._on_log = on_log
        self._cancelled = cancelled

    def _check(self) -> None:
        if self._cancelled():
            raise UserCancelled()

    def debug(self, message: str) -> None:
        self._check()
        if not message or message.startswith("[debug]") or message.startswith("[download]"):
            return
        note = _listing_note(message)
        if note:
            self._on_log(note)

    def info(self, message: str) -> None:
        self.debug(message)

    def warning(self, message: str) -> None:
        self._check()
        if not message:
            return
        lowered = message.lower()
        if any(key in lowered for key in _IGNORED_WARNINGS):
            return
        self._on_log("Warning: " + message)

    def error(self, message: str) -> None:
        if message:
            self._on_log("Error: " + message)


def _yt_dlp() -> Any:
    from smartdownloader.windows import hide_console_windows

    hide_console_windows()
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is not installed. From the project folder run: "
            "pip install -r requirements.txt"
        ) from exc
    return yt_dlp
