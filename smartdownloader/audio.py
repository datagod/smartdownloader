"""Copy a time range out of a downloaded video as an audio file."""

from __future__ import annotations

import os
import queue
import re
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass

from smartdownloader.models import Pace, Progress
from smartdownloader.naming import VIDEO_EXTENSIONS, safe_filename

CancelCallback = Callable[[], bool]
ProgressCallback = Callable[[Progress], None]
LogCallback = Callable[[str], None]

AUDIO_FORMATS: dict[str, dict[str, object]] = {
    "MP3": {
        "extension": ".mp3",
        "qualities": ("128 kbps", "192 kbps", "320 kbps"),
        "default": "192 kbps",
    },
    "M4A": {
        "extension": ".m4a",
        "qualities": ("128 kbps", "192 kbps", "256 kbps"),
        "default": "192 kbps",
    },
    "Opus": {
        "extension": ".opus",
        "qualities": ("96 kbps", "128 kbps", "160 kbps"),
        "default": "128 kbps",
    },
    "WAV": {
        "extension": ".wav",
        "qualities": ("16-bit 44.1 kHz", "16-bit 48 kHz"),
        "default": "16-bit 48 kHz",
    },
    "FLAC": {
        "extension": ".flac",
        "qualities": ("44.1 kHz", "48 kHz"),
        "default": "48 kHz",
    },
}

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d\d):(\d\d(?:\.\d+)?)")
_OUT_TIME_RE = re.compile(r"^out_time=(\d+):(\d\d):(\d\d(?:\.\d+)?)")
_PARTIAL_RE = re.compile(r"\.f\d{1,4}\.", re.IGNORECASE)


class AudioExtractError(RuntimeError):
    """The audio file could not be written."""


@dataclass(frozen=True)
class AudioJob:
    """One clip to write from a video that is already on disk."""

    source: str
    start: float
    stop: float
    output: str
    file_type: str
    quality: str
    title: str


def audio_extension(file_type: str) -> str:
    spec = AUDIO_FORMATS.get(file_type)
    if spec is None:
        raise AudioExtractError("Choose MP3, M4A, Opus, WAV, or FLAC.")
    return str(spec["extension"])


def audio_qualities(file_type: str) -> tuple[str, ...]:
    spec = AUDIO_FORMATS.get(file_type) or AUDIO_FORMATS["MP3"]
    return tuple(spec["qualities"])  # type: ignore[arg-type]


def default_audio_quality(file_type: str) -> str:
    spec = AUDIO_FORMATS.get(file_type) or AUDIO_FORMATS["MP3"]
    return str(spec["default"])


def parse_time(text: str) -> float | None:
    """Read ``90``, ``1:30``, or ``1:02:03.5`` as seconds."""

    raw = text.strip()
    if not raw:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", raw):
        value = float(raw)
        return value if value >= 0 else None
    parts = raw.split(":")
    if len(parts) not in {2, 3}:
        return None
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return None
    if any(number < 0 for number in numbers):
        return None
    if len(numbers) == 2:
        minutes, seconds = numbers
        if minutes != int(minutes) or seconds >= 60:
            return None
        return minutes * 60 + seconds
    hours, minutes, seconds = numbers
    if hours != int(hours) or minutes != int(minutes) or minutes >= 60 or seconds >= 60:
        return None
    return hours * 3600 + minutes * 60 + seconds


def format_time(seconds: float) -> str:
    """``0:00``, ``1:30``, or ``1:02:03``."""

    if seconds < 0 or seconds != seconds:
        seconds = 0.0
    whole = int(seconds)
    tenths = int(round((seconds - whole) * 10))
    if tenths >= 10:
        whole += 1
        tenths = 0
    suffix = f".{tenths}" if tenths else ""
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}{suffix}"
    return f"{minutes}:{secs:02d}{suffix}"


def validate_clip(start: float | None, stop: float | None, duration: float | None) -> str | None:
    """Return a message when the range cannot be cut, or None when it can."""

    if start is None or start < 0:
        return "Start must be a time such as 0:00 or 1:30."
    if stop is None:
        return "Stop must be a time such as 1:30 or 1:02:03."
    if stop <= start:
        return "Stop has to be after the start."
    if duration is not None and stop > duration + 0.05:
        return f"Stop is past the end of the video ({format_time(duration)})."
    return None


def list_video_folders(root: str) -> list[str]:
    """Folders under ``root`` that contain a downloaded video.

    The video folder itself is included only when a video is saved directly in it.
    """

    if not root or not os.path.isdir(root):
        return []
    root_abs = os.path.abspath(root)
    folders: list[str] = []
    if videos_in_folder(root_abs):
        folders.append(root_abs)
    try:
        children = os.listdir(root_abs)
    except OSError:
        return folders
    nested: list[str] = []
    for name in children:
        path = os.path.join(root_abs, name)
        if os.path.isdir(path) and videos_in_folder(path):
            nested.append(os.path.abspath(path))
    nested.sort(key=lambda path: os.path.basename(path).casefold())
    return folders + nested


def folder_choice_label(folder: str, root: str) -> str:
    """Name shown for a source folder. The video folder itself is labeled Video folder."""

    if root and os.path.normcase(os.path.abspath(folder)) == os.path.normcase(os.path.abspath(root)):
        return "Video folder"
    return os.path.basename(folder) or folder


def videos_in_folder(folder: str) -> list[str]:
    """Downloaded videos saved directly in ``folder``."""

    if not folder or not os.path.isdir(folder):
        return []
    found: list[str] = []
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    for name in names:
        if _is_partial(name) or not name.lower().endswith(VIDEO_EXTENSIONS):
            continue
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            found.append(os.path.abspath(path))
    found.sort(key=lambda path: os.path.basename(path).casefold())
    return found


def list_downloaded_videos(root: str) -> list[str]:
    """Video files in ``root`` and its immediate subfolders, skipping partial downloads."""

    if not root or not os.path.isdir(root):
        return []
    directories = [root]
    try:
        children = os.listdir(root)
    except OSError:
        return []
    for name in children:
        path = os.path.join(root, name)
        if os.path.isdir(path):
            directories.append(path)
    found: list[str] = []
    for directory in directories:
        try:
            names = os.listdir(directory)
        except OSError:
            continue
        for name in names:
            if _is_partial(name) or not name.lower().endswith(VIDEO_EXTENSIONS):
                continue
            path = os.path.join(directory, name)
            if os.path.isfile(path):
                found.append(os.path.abspath(path))
    found.sort(key=lambda path: audio_choice_label(path, root).casefold())
    return found


def audio_choice_label(path: str, root: str) -> str:
    """File name, with the channel folder when the video is not in the root."""

    name = os.path.basename(path)
    parent = os.path.dirname(os.path.abspath(path))
    base = os.path.abspath(root) if root else ""
    if base and os.path.normcase(parent) != os.path.normcase(base):
        return os.path.basename(parent) + " / " + name
    return name


def audio_output_path(folder: str, name: str, extension: str) -> str:
    clean = safe_filename(name)
    stem, ext = os.path.splitext(clean)
    if ext.lower() == extension.lower() and stem:
        clean = safe_filename(stem)
    return os.path.join(folder, clean + extension)


def encode_args(file_type: str, quality: str) -> list[str]:
    """FFmpeg codec arguments for one output type and quality label."""

    spec = AUDIO_FORMATS.get(file_type)
    if spec is None or quality not in spec["qualities"]:  # type: ignore[operator]
        raise AudioExtractError("Choose a quality for that file type.")
    if file_type == "MP3":
        return ["-c:a", "libmp3lame", "-b:a", _bitrate(quality)]
    if file_type == "M4A":
        return ["-c:a", "aac", "-b:a", _bitrate(quality)]
    if file_type == "Opus":
        return ["-c:a", "libopus", "-b:a", _bitrate(quality)]
    rate = "44100" if "44.1" in quality else "48000"
    if file_type == "WAV":
        return ["-c:a", "pcm_s16le", "-ar", rate]
    if file_type == "FLAC":
        return ["-c:a", "flac", "-ar", rate]
    raise AudioExtractError("Choose MP3, M4A, Opus, WAV, or FLAC.")


def duration_from_ffmpeg_text(text: str) -> float | None:
    match = _DURATION_RE.search(text)
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def progress_seconds(line: str) -> float | None:
    match = _OUT_TIME_RE.match(line.strip())
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def probe_duration(path: str, ffmpeg: str) -> float:
    from smartdownloader.windows import console_popen_kwargs

    try:
        completed = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", path],
            capture_output=True,
            check=False,
            **console_popen_kwargs(),
        )
    except OSError as exc:
        raise AudioExtractError("FFmpeg could not read that video.") from exc
    text = completed.stderr.decode("utf-8", "replace")
    seconds = duration_from_ffmpeg_text(text)
    if seconds is None or seconds <= 0:
        raise AudioExtractError("Could not read the length of that video.")
    return seconds


def extract_audio(
    job: AudioJob,
    ffmpeg: str,
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
) -> None:
    """Write ``job.output``. Raises ``UserCancelled`` or ``AudioExtractError``."""

    from smartdownloader.downloader import UserCancelled
    from smartdownloader.windows import console_popen_kwargs

    if cancelled():
        raise UserCancelled()
    if not os.path.isfile(job.source):
        raise AudioExtractError("The video file is no longer there.")
    span = job.stop - job.start
    if span <= 0:
        raise AudioExtractError("Stop has to be after the start.")
    folder = os.path.dirname(os.path.abspath(job.output))
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as exc:
        raise AudioExtractError(f"Could not create the audio folder. {exc}") from exc
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
        "-y",
        "-ss",
        f"{job.start:.3f}",
        "-i",
        job.source,
        "-t",
        f"{span:.3f}",
        "-vn",
        *encode_args(job.file_type, job.quality),
        job.output,
    ]
    _emit_extract(on_progress, job, 0.0, "Starting")
    try:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **console_popen_kwargs(),
        )
    except OSError as exc:
        raise AudioExtractError("FFmpeg could not start.") from exc
    lines: queue.Queue[str | None] = queue.Queue()
    errors: list[str] = []

    def _pump_out() -> None:
        stream = proc.stdout
        if stream is None:
            lines.put(None)
            return
        try:
            for raw in iter(stream.readline, b""):
                lines.put(raw.decode("utf-8", "replace"))
        finally:
            lines.put(None)

    def _pump_err() -> None:
        stream = proc.stderr
        if stream is None:
            return
        errors.append(stream.read().decode("utf-8", "replace"))

    out_thread = threading.Thread(target=_pump_out, name="audio-out", daemon=True)
    err_thread = threading.Thread(target=_pump_err, name="audio-err", daemon=True)
    out_thread.start()
    err_thread.start()
    failed: AudioExtractError | None = None
    success = False
    code = 1
    try:
        while True:
            if cancelled():
                _stop_process(proc)
                raise UserCancelled()
            try:
                line = lines.get(timeout=0.1)
            except queue.Empty:
                if proc.poll() is not None and lines.empty():
                    break
                continue
            if line is None:
                break
            done = progress_seconds(line)
            if done is None:
                continue
            if done > span:
                done = span
            percent = min(100.0, max(0.0, done / span * 100.0))
            _emit_extract(on_progress, job, percent, f"{format_time(done)} of {format_time(span)}", done, span)
        code = proc.wait(timeout=30)
        success = code == 0
    except UserCancelled:
        _stop_process(proc)
        raise
    except Exception as exc:
        _stop_process(proc)
        failed = AudioExtractError("FFmpeg stopped before the audio file was finished.")
        failed.__cause__ = exc
    finally:
        if not success:
            _remove_output(job.output)
        out_thread.join(timeout=2)
        err_thread.join(timeout=2)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
    if failed is not None:
        raise failed
    if code != 0:
        _remove_output(job.output)
        detail = " ".join("".join(errors).split())
        if len(detail) > 300:
            detail = detail[:297] + "..."
        raise AudioExtractError(detail or "FFmpeg could not write the audio file.")
    if not os.path.isfile(job.output) or os.path.getsize(job.output) <= 0:
        _remove_output(job.output)
        raise AudioExtractError("FFmpeg finished without an audio file.")
    _emit_extract(on_progress, job, 100.0, "Saved", span, span)


def run_audio_job(
    job: AudioJob,
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
    on_result,
    on_log: LogCallback,
) -> None:
    """Run one extract and report the outcome to the window."""

    from smartdownloader.downloader import UserCancelled, ffmpeg_path
    from smartdownloader.models import VideoResult

    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        message = "FFmpeg is required to extract audio."
        on_log(f"Failed: {job.title}: {message}")
        on_result(VideoResult("", job.title, "failed", message, job.source, None))
        on_progress(Progress(job.title, "Error", 0, message))
        return
    on_log(
        f"Extracting audio: {job.title} from {format_time(job.start)} to {format_time(job.stop)}."
    )
    try:
        extract_audio(job, ffmpeg, cancelled=cancelled, on_progress=on_progress)
    except UserCancelled:
        on_log(f"Stopped: {job.title}")
        on_result(VideoResult("", job.title, "cancelled", "Stopped", job.source, None))
        on_progress(Progress(job.title, "Cancelled", 0, "Cancelled"))
        return
    except AudioExtractError as exc:
        on_log(f"Failed: {job.title}: {exc}")
        on_result(VideoResult("", job.title, "failed", str(exc), job.source, None))
        on_progress(Progress(job.title, "Error", 0, str(exc)))
        return
    on_log(f"Audio: {job.output}")
    on_result(VideoResult("", job.title, "saved", "Saved", job.source, job.output))


def _emit_extract(
    on_progress: ProgressCallback,
    job: AudioJob,
    percent: float,
    detail: str,
    done: float = 0.0,
    total: float = 0.0,
) -> None:
    pace = Pace(done, total, "media", "extract") if total > 0 else None
    on_progress(Progress(job.title, "Extracting", percent, detail, pace=pace, step=1, steps=1))


def _bitrate(quality: str) -> str:
    number = quality.split()[0]
    return f"{number}k"


def _is_partial(name: str) -> bool:
    lower = name.lower()
    return ".part" in lower or ".temp." in lower or _PARTIAL_RE.search(name) is not None


def _stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.kill()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        return


def _remove_output(path: str) -> None:
    try:
        if os.path.isfile(path):
            os.remove(path)
    except OSError:
        return
