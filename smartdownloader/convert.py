"""Convert a video to the Retro_TV MPEG-2 program stream."""

from __future__ import annotations

import os
import queue
import re
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace

from smartdownloader.audio import duration_from_ffmpeg_text, format_time, progress_seconds
from smartdownloader.models import Pace, Progress
from smartdownloader.naming import safe_filename

CancelCallback = Callable[[], bool]
ProgressCallback = Callable[[Progress], None]
LogCallback = Callable[[str], None]

RETRO_TV = "Retro_TV"
RETRO_TV_SMALL = "RetroTV_Small"
RETRO_TV_2 = "RetroTV_2"

# Fit the source into a 16:9 frame, then store that frame as 720×480 with SAR 32:27.
# A 16:9 picture fills the frame. Any other shape gets black bars and is not stretched.
FOUR_BY_THREE = 4 / 3
SIXTEEN_BY_NINE = 16 / 9
THREE_BY_TWO = 3 / 2
RETRO_TV_FILTER = (
    "[0:v]scale=trunc(iw*sar/2)*2:trunc(ih/2)*2:flags=lanczos+accurate_rnd:"
    "in_color_matrix=auto:out_color_matrix=bt601:in_range=auto:out_range=limited,setsar=1,"
    "scale=1920:1080:force_original_aspect_ratio=decrease:flags=lanczos+accurate_rnd:"
    "in_color_matrix=bt601:out_color_matrix=bt601:out_range=limited,"
    "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:black,setsar=1,fps=30000/1001,"
    "scale=720:480:flags=lanczos+accurate_rnd:in_color_matrix=bt601:out_color_matrix=bt601:out_range=limited,"
    "setsar=32/27,format=yuv420p[v]"
)
RETRO_TV_PAD_FILTER = RETRO_TV_FILTER
# Scale straight into 720×480 square pixels. A wider picture gets bars above and below.
# A taller picture gets bars on the sides. The picture is not stretched.
RETRO_TV_2_FILTER = (
    "[0:v]scale=trunc(iw*sar/2)*2:trunc(ih/2)*2:flags=lanczos+accurate_rnd:"
    "in_color_matrix=auto:out_color_matrix=bt601:in_range=auto:out_range=limited,setsar=1,"
    "scale=720:480:force_original_aspect_ratio=decrease:force_divisible_by=2:"
    "flags=lanczos+accurate_rnd:in_color_matrix=bt601:out_color_matrix=bt601:out_range=limited,"
    "pad=720:480:(ow-iw)/2:(oh-ih)/2:black,setsar=1,fps=30000/1001,format=yuv420p[v]"
)

_BITRATE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*kb/s", re.IGNORECASE)
_FORMAT_BITRATE_RE = re.compile(r"bitrate:\s*(\d+(?:\.\d+)?)\s*kb/s", re.IGNORECASE)
_STREAM_RE = re.compile(
    r"Stream #\d+:\d+(?:\[[^\]]+\])?(?:\([^)]+\))?: (Video|Audio):",
    re.IGNORECASE,
)
_SIZE_RE = re.compile(r"(\d{2,5})x(\d{2,5})")
_SAR_RE = re.compile(r"SAR\s+(\d+)\s*:\s*(\d+)")
_DAR_RE = re.compile(r"DAR\s+(\d+)\s*:\s*(\d+)")
_ASPECT_NAMES = (
    (1, 1, "1:1"),
    (4, 3, "4:3"),
    (3, 2, "3:2"),
    (16, 9, "16:9"),
    (21, 9, "21:9"),
    (3, 4, "3:4"),
    (9, 16, "9:16"),
)
_SILENT_AUDIO = "anullsrc=channel_layout=stereo:sample_rate=48000"
CONVERT_EXTENSIONS = (
    ".mp4",
    ".mkv",
    ".webm",
    ".mov",
    ".m4v",
    ".avi",
    ".mpg",
    ".mpeg",
    ".ts",
    ".wmv",
    ".m2v",
)
_PARTIAL_RE = re.compile(r"\.f\d{1,4}\.", re.IGNORECASE)


class ConvertError(RuntimeError):
    """The Retro_TV file could not be written."""


@dataclass(frozen=True)
class SourceInfo:
    """What FFmpeg reported about one input file."""

    duration: float | None
    has_video: bool
    has_audio: bool
    aspect: float | None = None
    video_kbps: int | None = None
    audio_kbps: int | None = None
    format_kbps: int | None = None


VIDEO_QUALITY_CHOICES = (3, 4, 5, 6, 8, 10, 12)
KEEP_SOURCE_BITRATE = "keep the same quality / bitrate"
QMIN_CHOICES = (2, 3, 4, 5, 6, 8, 10, 12)
MAX_RATE_CHOICES = (
    ("8000 kb/s", "8000k"),
    ("6000 kb/s", "6000k"),
    ("5000 kb/s", "5000k"),
    ("4500 kb/s", "4500k"),
    ("3500 kb/s", "3500k"),
)
AUDIO_RATE_CHOICES = (
    ("192 kb/s", "192k"),
    ("160 kb/s", "160k"),
    ("128 kb/s", "128k"),
    ("96 kb/s", "96k"),
)
DEFAULT_QUANTIZER = 3
DEFAULT_QMIN = 2
DEFAULT_MAX_RATE = "8000k"
DEFAULT_AUDIO_RATE = "192k"
# Room above the video cap for 192 kb/s audio and pack overhead.
# An 8000 kb/s video cap muxes at 10000 kb/s.
_MUX_HEADROOM_KBPS = 2000
# Picture quality applied when the preset is chosen. Audio stays MP2 192 kb/s.
CONVERT_PRESETS: dict[str, str] = {
    RETRO_TV: "3",
    RETRO_TV_SMALL: "5",
    RETRO_TV_2: "3",
}
_QMAX_FLOOR = 12


def program_mux_rate(video_peak: str) -> str:
    """Mux rate in kb/s with room for the video peak, audio, and container overhead."""

    text = video_peak.strip().lower()
    if text.endswith("k"):
        kbps = int(text[:-1])
    else:
        kbps = int(text) // 1000
    return f"{kbps + _MUX_HEADROOM_KBPS}k"


def qmin_choices(quantizer: int) -> tuple[int, ...]:
    """Smallest-q values that can sit at or below the selected picture quality."""

    return tuple(value for value in QMIN_CHOICES if value <= quantizer)


def resolve_encode(
    quantizer: int,
    qmin: int,
    max_rate: str,
    audio_bitrate: str,
) -> tuple[int, int, int, str, str]:
    """Return quantizer, qmin, qmax, max rate, and audio bitrate."""

    if quantizer not in VIDEO_QUALITY_CHOICES:
        raise ConvertError("Choose a picture quality.")
    if qmin not in qmin_choices(quantizer):
        raise ConvertError("Smallest q has to be the quality number or lower.")
    if max_rate not in {value for _label, value in MAX_RATE_CHOICES}:
        raise ConvertError("Choose a max video rate.")
    if audio_bitrate not in {value for _label, value in AUDIO_RATE_CHOICES}:
        raise ConvertError("Choose an audio bitrate.")
    return quantizer, qmin, max(_QMAX_FLOOR, quantizer), max_rate, audio_bitrate


def encode_from_labels(
    quality: str,
    qmin: str,
    max_rate: str,
    audio: str,
) -> tuple[int, int, str, str]:
    """Map the Convert menu labels to quantizer, qmin, max rate, and audio bitrate."""

    quantizer = int(quality) if quality.isdigit() else -1
    smallest = int(qmin) if qmin.isdigit() else -1
    rate = dict(MAX_RATE_CHOICES).get(max_rate, "")
    audio_rate = dict(AUDIO_RATE_CHOICES).get(audio, "")
    resolved = resolve_encode(quantizer, smallest, rate, audio_rate)
    return resolved[0], resolved[1], resolved[3], resolved[4]


@dataclass(frozen=True)
class ConvertJob:
    """One video to write as a Retro_TV MPEG-2 program stream."""

    source: str
    output: str
    preset: str
    title: str
    quantizer: int = DEFAULT_QUANTIZER
    qmin: int = DEFAULT_QMIN
    max_rate: str = DEFAULT_MAX_RATE
    audio_bitrate: str = DEFAULT_AUDIO_RATE
    match_source_bitrate: bool = False
    start: float = 0.0
    stop: float | None = None


def clip_bounds(
    start: float,
    stop: float | None,
    duration: float | None,
) -> tuple[float, float | None]:
    """Fit a start and end inside the video.

    ``stop`` None means the end of the video. A range that covers the whole
    video returns ``(0.0, None)`` so the encode reads the file as it is.
    """

    begin = 0.0 if start <= 0 else float(start)
    end = None if stop is None else float(stop)
    if duration is not None and duration > 0:
        if begin >= duration:
            raise ConvertError(f"Start is past the end of the video ({format_time(duration)}).")
        if end is None or end > duration:
            end = duration
    if end is not None and end <= begin:
        raise ConvertError("End has to be after the start.")
    covers_file = begin <= 0.0005 and (
        end is None or (duration is not None and duration > 0 and end >= duration - 0.05)
    )
    if covers_file:
        return 0.0, None
    return begin, end


def matched_video_kbps(info: SourceInfo, path: str = "") -> int:
    """Video kbps to target. Audio stays at the RetroTV rate."""

    video = info.video_kbps
    if video is None and info.format_kbps:
        estimate = info.format_kbps - (info.audio_kbps or 0)
        if estimate >= 32:
            video = estimate
    if video is None and path and info.duration and info.duration > 0 and os.path.isfile(path):
        total = os.path.getsize(path) * 8 / 1000 / info.duration
        estimate = int(round(total - (info.audio_kbps or 0)))
        if estimate >= 32:
            video = estimate
    if video is None or video < 32:
        raise ConvertError("That video does not report a bitrate.")
    return int(video)


def is_retro_tv_output(path: str) -> bool:
    """True when ``path`` is already a Retro_TV file written by this tab."""

    stem, extension = os.path.splitext(os.path.basename(path))
    if extension.lower() != ".mpg":
        return False
    folded = stem.casefold()
    for preset in CONVERT_PRESETS:
        if folded.endswith(f" - {preset}".casefold()) or folded.endswith(f" - {preset} copy".casefold()):
            return True
    return False


def convert_sources(folder: str) -> tuple[list[str], int]:
    """Videos saved directly in ``folder``, plus how many Retro_TV files were kept.

    Subfolders are not included. Partial downloads are skipped.
    """

    if not folder or not os.path.isdir(folder):
        return [], 0
    try:
        names = os.listdir(folder)
    except OSError:
        return [], 0
    found: list[str] = []
    kept = 0
    for name in names:
        if _is_partial(name) or not name.lower().endswith(CONVERT_EXTENSIONS):
            continue
        path = os.path.abspath(os.path.join(folder, name))
        if not os.path.isfile(path):
            continue
        if is_retro_tv_output(path):
            kept += 1
            continue
        found.append(path)
    found.sort(key=lambda path: os.path.basename(path).casefold())
    return found, kept


def retro_tv_output_path(source: str, preset: str = RETRO_TV, folder: str = "") -> str:
    """MPEG-2 path named with the preset.

    ``folder`` is the output directory. An empty folder places the file beside ``source``.
    """

    label = preset if preset in CONVERT_PRESETS else RETRO_TV
    destination = folder.strip()
    if destination:
        destination = os.path.abspath(os.path.expanduser(destination))
    else:
        destination = os.path.dirname(os.path.abspath(source))
    stem = os.path.splitext(os.path.basename(source))[0].strip() or "video"
    name = safe_filename(f"{stem} - {label}") or label
    candidate = os.path.join(destination, name + ".mpg")
    if os.path.normcase(candidate) == os.path.normcase(os.path.abspath(source)):
        name = safe_filename(f"{stem} - {label} copy") or label
        candidate = os.path.join(destination, name + ".mpg")
    return candidate


def is_four_by_three(ratio: float | None) -> bool:
    """True when the display is four wide by three high, within a small tolerance."""

    if ratio is None or ratio <= 0:
        return False
    return abs(ratio - FOUR_BY_THREE) / FOUR_BY_THREE <= 0.015


def is_sixteen_by_nine(ratio: float | None) -> bool:
    """True when the display is sixteen wide by nine high, within a small tolerance."""

    if ratio is None or ratio <= 0:
        return False
    return abs(ratio - SIXTEEN_BY_NINE) / SIXTEEN_BY_NINE <= 0.015


def is_three_by_two(ratio: float | None) -> bool:
    """True when the display is three wide by two high, the shape of 720×480 square pixels."""

    if ratio is None or ratio <= 0:
        return False
    return abs(ratio - THREE_BY_TWO) / THREE_BY_TWO <= 0.015


def _fit_note(preset: str, aspect: float | None) -> str | None:
    """Describe black bars, or return None when the picture already fills the frame."""

    square = preset == RETRO_TV_2
    target = THREE_BY_TWO if square else SIXTEEN_BY_NINE
    if aspect is not None and aspect > 0 and abs(aspect - target) / target <= 0.015:
        return None
    shape = aspect_label(aspect)
    if aspect is None or aspect <= 0:
        return "Black bars were added so the picture fits the 720×480 frame."
    if square and aspect > target:
        return f"The picture is {shape}. Black bars were added above and below."
    if square:
        return f"The picture is {shape}. Black bars were added on the sides."
    return f"The picture is {shape}. Black bars were added so it fits the 720×480 frame."


def aspect_label(ratio: float | None) -> str:
    """A short name such as ``16:9`` or ``4:3``."""

    if ratio is None or ratio <= 0:
        return "an unknown shape"
    for width, height, label in _ASPECT_NAMES:
        target = width / height
        if abs(ratio - target) / target <= 0.015:
            return label
    return f"{ratio:.2f}:1"


def _aspect_from_video_line(line: str) -> float | None:
    size = _SIZE_RE.search(line)
    if size is None:
        return None
    width = int(size.group(1))
    height = int(size.group(2))
    dar = _DAR_RE.search(line)
    if dar is not None and int(dar.group(2)) > 0:
        return int(dar.group(1)) / int(dar.group(2))
    sar_width, sar_height = 1, 1
    sar = _SAR_RE.search(line)
    if sar is not None:
        sar_width, sar_height = int(sar.group(1)), int(sar.group(2))
    if height <= 0 or sar_width <= 0 or sar_height <= 0:
        return None
    return (width * sar_width / sar_height) / height


def source_info_from_ffmpeg_text(text: str) -> SourceInfo:
    """Read duration, stream kinds, and display shape from an ``ffmpeg -i`` report."""

    has_video = False
    has_audio = False
    aspect: float | None = None
    video_kbps: int | None = None
    audio_kbps: int | None = None
    format_match = _FORMAT_BITRATE_RE.search(text)
    format_kbps = int(round(float(format_match.group(1)))) if format_match else None
    for line in text.splitlines():
        if "attached pic" in line.lower():
            continue
        match = _STREAM_RE.search(line)
        if match is None:
            continue
        kind = match.group(1).lower()
        rate_match = _BITRATE_RE.search(line)
        rate = int(round(float(rate_match.group(1)))) if rate_match else None
        if kind == "video":
            has_video = True
            if aspect is None:
                aspect = _aspect_from_video_line(line)
            if video_kbps is None:
                video_kbps = rate
        elif kind == "audio":
            has_audio = True
            if audio_kbps is None:
                audio_kbps = rate
    return SourceInfo(
        duration_from_ffmpeg_text(text),
        has_video,
        has_audio,
        aspect,
        video_kbps,
        audio_kbps,
        format_kbps,
    )


def retro_tv_command(
    ffmpeg: str,
    source: str,
    output: str,
    *,
    has_audio: bool,
    four_by_three: bool = True,  # Kept so older callers still run. The frame fit no longer uses it.
    quantizer: int = DEFAULT_QUANTIZER,
    qmin: int = DEFAULT_QMIN,
    max_rate: str = DEFAULT_MAX_RATE,
    audio_bitrate: str = DEFAULT_AUDIO_RATE,
    video_bitrate: str | None = None,
    preset: str = RETRO_TV,
    start: float = 0.0,
    stop: float | None = None,
) -> list[str]:
    """FFmpeg command for one Retro_TV program stream.

    A source with no audio gets silent stereo so the program stream still has one audio stream.
    Retro_TV and RetroTV_Small fit the picture into a 16:9 720×480 frame.
    RetroTV_2 scales the picture directly into 720×480 square pixels. A wider picture gets
    black bars above and below. A taller picture gets black bars on the sides.
    """

    square = preset == RETRO_TV_2
    video_filter = RETRO_TV_2_FILTER if square else RETRO_TV_FILTER
    aspect = "3:2" if square else "16:9"

    command = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
        "-y",
    ]
    if start > 0.0005:
        command.extend(["-ss", f"{start:.3f}"])
    if stop is not None and stop > start:
        command.extend(["-t", f"{stop - start:.3f}"])
    command.extend(["-i", source])
    if not has_audio:
        command.extend(["-f", "lavfi", "-i", _SILENT_AUDIO])
    if video_bitrate:
        peak = video_bitrate
        rate_args = [
            "-b:v",
            video_bitrate,
            "-minrate:v",
            video_bitrate,
            "-maxrate:v",
            video_bitrate,
            "-bufsize:v",
            "1835008",
        ]
    else:
        quantizer, qmin, qmax, max_rate, audio_bitrate = resolve_encode(
            quantizer, qmin, max_rate, audio_bitrate
        )
        peak = max_rate
        rate_args = [
            "-q:v",
            str(quantizer),
            "-qmin",
            str(qmin),
            "-qmax",
            str(qmax),
            "-maxrate:v",
            max_rate,
            "-bufsize:v",
            "1835008",
        ]
    mux_rate = program_mux_rate(peak)
    command.extend(
        [
            "-filter_complex",
            video_filter,
            "-map",
            "[v]",
            "-map",
            "0:a:0" if has_audio else "1:a:0",
            "-sn",
            "-dn",
            "-shortest",
            "-r:v",
            "30000/1001",
            "-fps_mode:v",
            "cfr",
            "-c:v",
            "mpeg2video",
            "-profile:v",
            "main",
            "-level:v",
            "main",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "30",
            "-bf",
            "2",
            "-b_strategy",
            "0",
            *rate_args,
            "-sc_threshold",
            "1000000000",
            "-mpv_flags",
            "+strict_gop",
            "-aspect",
            aspect,
            "-colorspace",
            "smpte170m",
            "-color_range",
            "tv",
            "-c:a",
            "mp2",
            "-b:a",
            DEFAULT_AUDIO_RATE,
            "-ar",
            "48000",
            "-ac",
            "2",
            "-muxrate",
            mux_rate,
            "-f",
            "vob",
            output,
        ]
    )
    return command


def probe_source(path: str, ffmpeg: str) -> SourceInfo:
    from smartdownloader.windows import console_popen_kwargs

    try:
        completed = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", path],
            capture_output=True,
            check=False,
            **console_popen_kwargs(),
        )
    except OSError as exc:
        raise ConvertError("FFmpeg could not read that video.") from exc
    return source_info_from_ffmpeg_text(completed.stderr.decode("utf-8", "replace"))


def convert_video(
    job: ConvertJob,
    ffmpeg: str,
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
) -> None:
    """Write ``job.output``. Raises ``UserCancelled`` or ``ConvertError``."""

    from smartdownloader.downloader import UserCancelled
    from smartdownloader.windows import console_popen_kwargs

    if cancelled():
        raise UserCancelled()
    if job.preset not in CONVERT_PRESETS:
        raise ConvertError("Choose Retro_TV, RetroTV_Small, or RetroTV_2.")
    if not os.path.isfile(job.source):
        raise ConvertError("The video file is no longer there.")
    if os.path.normcase(os.path.abspath(job.output)) == os.path.normcase(os.path.abspath(job.source)):
        raise ConvertError("That name would replace the video. Choose a different video.")
    info = probe_source(job.source, ffmpeg)
    if not info.has_video:
        raise ConvertError("That file has no video to convert.")
    folder = os.path.dirname(os.path.abspath(job.output))
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as exc:
        raise ConvertError(f"Could not create the folder for the converted video. {exc}") from exc
    video_bitrate = None
    if job.match_source_bitrate:
        video_bitrate = f"{matched_video_kbps(info, job.source)}k"
    start, stop = clip_bounds(job.start, job.stop, info.duration)
    command = retro_tv_command(
        ffmpeg,
        job.source,
        job.output,
        has_audio=info.has_audio,
        quantizer=job.quantizer,
        qmin=job.qmin,
        max_rate=job.max_rate,
        audio_bitrate=DEFAULT_AUDIO_RATE,
        video_bitrate=video_bitrate,
        preset=job.preset,
        start=start,
        stop=stop,
    )
    if stop is None:
        total = info.duration if info.duration and info.duration > 0 else 0.0
        if start > 0 and total:
            total = max(0.0, total - start)
    else:
        total = max(0.0, stop - start)
    _emit_convert(on_progress, job, 0.0, "Starting", 0.0, total)
    try:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **console_popen_kwargs(),
        )
    except OSError as exc:
        raise ConvertError("FFmpeg could not start.") from exc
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

    out_thread = threading.Thread(target=_pump_out, name="convert-out", daemon=True)
    err_thread = threading.Thread(target=_pump_err, name="convert-err", daemon=True)
    out_thread.start()
    err_thread.start()
    failed: ConvertError | None = None
    success = False
    code = 1
    seen = 0.0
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
            seen = done
            if total > 0:
                if done > total:
                    done = total
                percent = min(100.0, max(0.0, done / total * 100.0))
                detail = f"{format_time(done)} of {format_time(total)}"
            else:
                percent = None
                detail = format_time(done)
            _emit_convert(on_progress, job, percent, detail, done, total)
        code = proc.wait(timeout=30)
        success = code == 0
    except UserCancelled:
        _stop_process(proc)
        raise
    except Exception as exc:
        _stop_process(proc)
        failed = ConvertError("FFmpeg stopped before the video was finished.")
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
        raise ConvertError(detail or "FFmpeg could not write the converted video.")
    if not os.path.isfile(job.output) or os.path.getsize(job.output) <= 0:
        _remove_output(job.output)
        raise ConvertError("FFmpeg finished without a video file.")
    _emit_convert(on_progress, job, 100.0, "Saved", total or seen, total)


def run_convert_jobs(
    jobs: list[ConvertJob],
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
    on_result,
    on_log: LogCallback,
) -> None:
    """Convert each job in order. Cancel stops the current file and the rest of the list."""

    total = len(jobs)
    if total == 0 or cancelled():
        if cancelled() and total:
            on_log("Stopped the remaining videos.")
        return
    if total > 1:
        on_log(f"Converting {total} videos to {jobs[0].preset}.")

    def _forward(progress: Progress, index: int) -> None:
        detail = progress.detail
        if total > 1:
            detail = f"{index} of {total} · {detail}"
        on_progress(replace(progress, detail=detail, step=index, steps=total))

    for index, job in enumerate(jobs, start=1):
        if cancelled():
            on_log("Stopped the remaining videos.")
            return
        run_convert_job(
            job,
            cancelled=cancelled,
            on_progress=lambda progress, index=index: _forward(progress, index),
            on_result=on_result,
            on_log=on_log,
        )


def run_convert_job(
    job: ConvertJob,
    *,
    cancelled: CancelCallback,
    on_progress: ProgressCallback,
    on_result,
    on_log: LogCallback,
) -> None:
    """Run one conversion and report the outcome to the window."""

    from smartdownloader.downloader import UserCancelled, ffmpeg_path
    from smartdownloader.models import VideoResult

    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        message = "FFmpeg is required to convert the video."
        on_log(f"Failed: {job.title}: {message}")
        on_result(VideoResult("", job.title, "failed", message, job.source, None))
        on_progress(Progress(job.title, "Error", 0, message))
        return
    info = None
    if os.path.isfile(job.source):
        try:
            info = probe_source(job.source, ffmpeg)
        except ConvertError:
            info = None
    notes: list[str] = []
    if info is not None and info.has_video and not info.has_audio:
        notes.append("The source has no audio, so the file gets silent stereo.")
    if info is not None and info.has_video:
        note = _fit_note(job.preset, info.aspect)
        if note:
            notes.append(note)
    if job.start > 0 or job.stop is not None:
        end = format_time(job.stop) if job.stop is not None else "the end"
        notes.append(f"From {format_time(job.start)} to {end}.")
    if job.match_source_bitrate and info is not None:
        try:
            video_kbps = matched_video_kbps(info, job.source)
        except ConvertError as exc:
            on_log(f"Failed: {job.title}: {exc}")
            on_result(VideoResult("", job.title, "failed", str(exc), job.source, None))
            on_progress(Progress(job.title, "Error", 0, str(exc)))
            return
        notes.append(f"Keeping the source video bitrate, {video_kbps} kb/s. Audio is MP2 192 kb/s.")
    label = job.preset if job.preset in CONVERT_PRESETS else RETRO_TV
    if notes:
        on_log(f"Converting: {job.title} to {label}. " + " ".join(notes))
    else:
        on_log(f"Converting: {job.title} to {label}.")
    try:
        convert_video(job, ffmpeg, cancelled=cancelled, on_progress=on_progress)
    except UserCancelled:
        on_log(f"Stopped: {job.title}")
        on_result(VideoResult("", job.title, "cancelled", "Stopped", job.source, None))
        on_progress(Progress(job.title, "Cancelled", 0, "Cancelled"))
        return
    except ConvertError as exc:
        on_log(f"Failed: {job.title}: {exc}")
        on_result(VideoResult("", job.title, "failed", str(exc), job.source, None))
        on_progress(Progress(job.title, "Error", 0, str(exc)))
        return
    on_log(f"Converted: {job.output}")
    on_result(VideoResult("", job.title, "saved", "Saved", job.source, job.output))


def _emit_convert(
    on_progress: ProgressCallback,
    job: ConvertJob,
    percent: float | None,
    detail: str,
    done: float = 0.0,
    total: float = 0.0,
) -> None:
    pace = Pace(done, total, "media", "convert") if total > 0 else None
    on_progress(Progress(job.title, "Converting", percent, detail, pace=pace, step=1, steps=1))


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
