"""Transcribe a downloaded video on this computer.

YouTube captions are a separate path. This module runs only after a video
file has been saved, and it never imports the speech library until a job
asks for a local transcript.
"""

from __future__ import annotations

import os
import subprocess
import threading
from collections.abc import Callable, Iterable
from typing import Any

from smartdownloader.transcript import caption_language_label

ProgressFn = Callable[[float | None, str], None]
LogFn = Callable[[str], None]
CancelFn = Callable[[], bool]


class LocalTranscriptionError(RuntimeError):
    """The local speech tool could not produce a transcript."""


class TranscriptionCancelled(Exception):
    """The user cancelled while a local transcription was running."""


_model_lock = threading.Lock()
_models: dict[tuple[str, str, str], Any] = {}


def whisper_language(language: str) -> str | None:
    """Language code for the speech model. None means detect it."""

    if language in {"", "best", "auto"}:
        return None
    primary = language.split("-", 1)[0].lower()
    if len(primary) < 2 or len(primary) > 3 or not primary.isalpha():
        return None
    return primary


def local_transcription_status() -> tuple[str, bool]:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return "Local speech model is not installed", False
    return "Local speech model ready", True


def segments_to_cues(segments: Iterable[Any]) -> list[tuple[float, str]]:
    cues: list[tuple[float, str]] = []
    for segment in segments:
        text = str(getattr(segment, "text", "") or "").strip()
        if not text:
            continue
        try:
            start = float(getattr(segment, "start", 0) or 0)
        except (TypeError, ValueError):
            start = 0.0
        if start < 0:
            start = 0.0
        cues.append((start, text))
    return cues


def transcribe_media(
    media_path: str,
    *,
    language: str,
    model_name: str,
    cancelled: CancelFn,
    on_progress: ProgressFn,
    on_log: LogFn,
    detect_speakers: bool = False,
    speaker_count: int = 2,
    speaker_names: list[str] | None = None,
) -> tuple[list[tuple[float, str]], str]:
    """Return timed lines and a caption label such as ``English (local)``."""

    _raise_if_cancelled(cancelled)
    on_progress(None, "Reading audio")
    audio = _load_audio(media_path)
    _raise_if_cancelled(cancelled)
    if _speech_model_is_cached(model_name):
        on_log(f"Loading the {model_name} speech model already saved on this computer.")
    else:
        on_log(
            f"Loading the {model_name} speech model. "
            "The first run downloads it and can take several minutes."
        )
    on_progress(None, "Loading speech model")
    model = _load_model(model_name)
    _raise_if_cancelled(cancelled)
    spoken = whisper_language(language)
    try:
        cues, detected = _collect(
            model, audio, spoken, True, cancelled, on_progress
        )
    except TranscriptionCancelled:
        raise
    except Exception as exc:
        if not _is_vad_error(exc):
            raise LocalTranscriptionError(_clean_speech_error(exc)) from exc
        on_log("Speech activity detection is unavailable. Transcribing the whole file.")
        try:
            cues, detected = _collect(
                model, audio, spoken, False, cancelled, on_progress
            )
        except TranscriptionCancelled:
            raise
        except Exception as retry_exc:
            raise LocalTranscriptionError(_clean_speech_error(retry_exc)) from retry_exc
    lines = _with_speakers(
        cues,
        audio,
        detect_speakers,
        speaker_count,
        speaker_names or [],
        cancelled,
        on_progress,
        on_log,
    )
    label_code = detected or spoken or "en"
    label = caption_language_label(label_code, "local")
    if detect_speakers:
        label += ", speakers"
    return lines, label


def _collect(
    model: Any,
    audio: Any,
    language: str | None,
    vad: bool,
    cancelled: CancelFn,
    on_progress: ProgressFn,
) -> tuple[list[tuple[float, float, str]], str | None]:
    # A waveform skips faster-whisper's PyAV opener. That opener passes
    # metadata_errors, which PyAV 19 no longer accepts.
    segments, info = model.transcribe(
        audio,
        language=language,
        task="transcribe",
        beam_size=5,
        vad_filter=vad,
        condition_on_previous_text=False,
    )
    try:
        duration = float(getattr(info, "duration", 0) or 0)
    except (TypeError, ValueError):
        duration = 0.0
    detected = getattr(info, "language", None)
    detected_code = str(detected) if detected else None
    cues: list[tuple[float, float, str]] = []
    for segment in segments:
        _raise_if_cancelled(cancelled)
        text = str(getattr(segment, "text", "") or "").strip()
        try:
            start = float(getattr(segment, "start", 0) or 0)
        except (TypeError, ValueError):
            start = 0.0
        if start < 0:
            start = 0.0
        end = start
        if text:
            try:
                end = float(getattr(segment, "end", start) or start)
            except (TypeError, ValueError):
                end = start
            if end < start:
                end = start
            cues.append((start, end, text))
        position = end if text else start
        if duration > 0:
            percent = min(100.0, max(0.0, (position / duration) * 100.0))
            on_progress(percent, "Transcribing audio", position, duration)
        else:
            on_progress(None, "Transcribing audio")
    return cues, detected_code


def _with_speakers(
    cues: list[tuple[float, float, str]],
    audio: Any,
    detect_speakers: bool,
    speaker_count: int,
    speaker_names: list[str],
    cancelled: CancelFn,
    on_progress: ProgressFn,
    on_log: LogFn,
) -> list[tuple[float, str]]:
    plain = [(start, text) for start, _end, text in cues]
    if not detect_speakers or not cues:
        return plain
    from smartdownloader.diarize import (
        DiarizationCancelled,
        DiarizationError,
        assign_speakers,
        diarize,
        named_speakers,
    )

    download_note = ""
    if not _speaker_models_ready():
        download_note = " The first run downloads the speaker models."
    on_log(
        f"Detecting {speaker_count} speakers. A long video can take several minutes on the CPU, "
        f"and Cancel stops it.{download_note}"
    )
    on_progress(None, "Detecting speakers")
    try:
        turns = diarize(
            audio,
            cancelled=cancelled,
            on_progress=on_progress,
            on_log=on_log,
            speaker_count=speaker_count,
        )
    except DiarizationCancelled as exc:
        raise TranscriptionCancelled() from exc
    except DiarizationError as exc:
        raise LocalTranscriptionError(str(exc)) from exc
    if not turns:
        on_log("No speakers were detected. The transcript has no speaker labels.")
        return plain
    labeled = assign_speakers(cues, turns, speaker_names)
    found = named_speakers(labeled, speaker_names)
    if found:
        on_log("Speakers: " + ", ".join(found) + ".")
    else:
        on_log("No speakers were detected. The transcript has no speaker labels.")
    return labeled


def _load_audio(media_path: str) -> Any:
    """Read mono 16 kHz audio as a float32 waveform."""

    from smartdownloader.downloader import ffmpeg_path
    from smartdownloader.windows import console_popen_kwargs

    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        raise LocalTranscriptionError(
            "FFmpeg is required to read audio for local transcription."
        )
    try:
        import numpy as np
    except ImportError as exc:
        raise LocalTranscriptionError(
            "Local transcription needs the faster-whisper package. "
            "From the app folder run: "
            ".\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt"
        ) from exc
    completed = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            media_path,
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-",
        ],
        capture_output=True,
        check=False,
        **console_popen_kwargs(),
    )
    if completed.returncode != 0:
        detail = " ".join(completed.stderr.decode("utf-8", "replace").split())
        if len(detail) > 300:
            detail = detail[:297] + "..."
        raise LocalTranscriptionError(detail or "Could not read audio from the video.")
    if not completed.stdout:
        raise LocalTranscriptionError("The video has no audio to transcribe.")
    try:
        audio = np.frombuffer(completed.stdout, dtype=np.float32).copy()
    except ValueError as exc:
        raise LocalTranscriptionError("Could not read audio from the video.") from exc
    if audio.size == 0:
        raise LocalTranscriptionError("The video has no audio to transcribe.")
    return audio


def _speech_model_is_cached(model_name: str) -> bool:
    cache = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if not cache:
        home = os.environ.get("HF_HOME")
        cache = os.path.join(home, "hub") if home else os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface", "hub"
        )
    snapshots = os.path.join(cache, f"models--Systran--faster-whisper-{model_name}", "snapshots")
    if not os.path.isdir(snapshots):
        return False
    for _dirpath, _dirnames, filenames in os.walk(snapshots):
        if "model.bin" in filenames:
            return True
    return False


def _speaker_models_ready() -> bool:
    from smartdownloader.diarize import speaker_models_ready

    return speaker_models_ready()


def _load_model(model_name: str) -> Any:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    device, compute_type = _device()
    key = (model_name, device, compute_type)
    with _model_lock:
        cached = _models.get(key)
        if cached is not None:
            return cached
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise LocalTranscriptionError(
            "Local transcription needs the faster-whisper package. "
            "From the app folder run: "
            ".\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt"
        ) from exc
    try:
        model = WhisperModel(model_name, device=device, compute_type=compute_type)
    except Exception as exc:
        if device == "cpu":
            raise LocalTranscriptionError(_clean_speech_error(exc)) from exc
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        key = (model_name, "cpu", "int8")
    with _model_lock:
        _models[key] = model
    return model


def _device() -> tuple[str, str]:
    try:
        import ctranslate2

        count = int(ctranslate2.get_cuda_device_count() or 0)
    except Exception:
        count = 0
    if count > 0:
        return "cuda", "float16"
    return "cpu", "int8"


def _raise_if_cancelled(cancelled: CancelFn) -> None:
    if cancelled():
        raise TranscriptionCancelled()


def _is_vad_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(word in text for word in ("vad", "onnx", "silero"))


def _clean_speech_error(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    if not text:
        text = exc.__class__.__name__
    if len(text) > 300:
        text = text[:297] + "..."
    return text
