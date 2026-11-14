"""Label who is speaking in audio that is already on this computer.

The speech model still writes the words. This step only adds speaker
labels. Models download once into the Smart Downloader app folder.

The detector runs in a child process. Its first progress report can take
longer than a minute on a long file, and Cancel has to be able to stop
that wait immediately.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

from smartdownloader.config import SPEAKER_COUNT_MAX, SPEAKER_COUNT_MIN, _as_speaker_names, app_dir
from smartdownloader.windows import console_popen_kwargs, hide_console_windows

CancelFn = Callable[[], bool]
ProgressFn = Callable[[float | None, str], None]
LogFn = Callable[[str], None]

_SEGMENTATION_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
_EMBEDDING_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
)
_SEGMENTATION_DIR = "sherpa-onnx-pyannote-segmentation-3-0"
_EMBEDDING_NAME = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"

_diarizer = None
_diarizer_speakers: int | None = None


class DiarizationError(RuntimeError):
    """Speaker detection could not finish."""


class DiarizationCancelled(Exception):
    """The user cancelled while speakers were being detected."""


def assign_speakers(
    cues: list[tuple[float, float, str]],
    turns: list[tuple[float, float, int]],
    names: list[str] | None = None,
) -> list[tuple[float, str]]:
    """Attach a speaker name to each cue using the greatest time overlap.

    Names follow the order each voice is heard. The first new voice gets
    the first name. A blank name stays ``Speaker N``.
    """

    provided = _as_speaker_names(names or [], SPEAKER_COUNT_MAX)
    labels: dict[int, str] = {}
    next_number = 1

    def speaker_name(speaker: int) -> str:
        nonlocal next_number
        name = labels.get(speaker)
        if name is None:
            chosen = ""
            if next_number <= len(provided):
                chosen = provided[next_number - 1]
            name = chosen or f"Speaker {next_number}"
            labels[speaker] = name
            next_number += 1
        return name

    lines: list[tuple[float, str]] = []
    for start, end, text in cues:
        if end < start:
            end = start
        speaker = _best_speaker(start, end, turns)
        if speaker is None:
            lines.append((start, text))
        else:
            lines.append((start, f"{speaker_name(speaker)}: {text}"))
    return lines


def named_speakers(lines: list[tuple[float, str]], names: list[str] | None = None) -> list[str]:
    """Return speaker labels in the order they first appear on the lines."""

    provided = _as_speaker_names(names or [], SPEAKER_COUNT_MAX)
    prefixes = [(f"{name}: ", name) for name in provided if name]
    prefixes.extend(
        (f"Speaker {index}: ", f"Speaker {index}")
        for index in range(1, SPEAKER_COUNT_MAX + 1)
    )
    prefixes.sort(key=lambda item: len(item[0]), reverse=True)
    found: list[str] = []
    seen: set[str] = set()
    for _start, line in lines:
        for prefix, label in prefixes:
            if line.startswith(prefix):
                if label not in seen:
                    seen.add(label)
                    found.append(label)
                break
    return found


def diarize(
    audio,
    *,
    cancelled: CancelFn,
    on_progress: ProgressFn,
    on_log: LogFn,
    speaker_count: int = 2,
) -> list[tuple[float, float, int]]:
    """Return ``(start, end, speaker index)`` turns for 16 kHz mono audio."""

    speaker_count = _checked_speaker_count(speaker_count)

    _raise_if_cancelled(cancelled)
    samples = _as_float_mono(audio)
    if int(samples.shape[0]) == 0:
        return []
    on_progress(None, "Preparing speaker audio")
    descriptor, wav_path = tempfile.mkstemp(prefix="sd-speakers-", suffix=".wav")
    os.close(descriptor)
    proc: subprocess.Popen | None = None
    try:
        _write_wav(wav_path, samples)
        _raise_if_cancelled(cancelled)
        proc = _spawn_child(wav_path, speaker_count)
        return _collect_child(proc, cancelled, on_progress, on_log)
    finally:
        if proc is not None and proc.poll() is None:
            _stop_child(proc)
        if proc is not None:
            _close_job(proc)
        _remove(wav_path)


def _diarize_inprocess(
    audio,
    *,
    cancelled: CancelFn,
    on_progress: ProgressFn,
    on_log: LogFn,
    speaker_count: int,
) -> list[tuple[float, float, int]]:
    """Run sherpa in this process. The child entry point calls this."""

    _raise_if_cancelled(cancelled)
    on_progress(None, "Loading speaker models")
    engine = _engine(cancelled, on_log, speaker_count)
    _raise_if_cancelled(cancelled)
    sample_rate = int(getattr(engine, "sample_rate", 16000) or 16000)
    if sample_rate != 16000:
        raise DiarizationError(
            f"The speaker model expects {sample_rate} Hz audio, and this file was read at 16000 Hz."
        )

    def callback(processed: int, total: int) -> int:
        if cancelled():
            return 1
        if total:
            percent = min(100.0, max(0.0, (float(processed) / float(total)) * 100.0))
            on_progress(
                percent,
                "Detecting speakers",
                float(processed) / sample_rate,
                float(total) / sample_rate,
            )
        else:
            on_progress(None, "Detecting speakers")
        return 0

    try:
        result = engine.process(audio, callback=callback)
    except DiarizationCancelled:
        raise
    except Exception as exc:
        if cancelled():
            raise DiarizationCancelled() from exc
        raise DiarizationError(_clean(exc)) from exc
    if cancelled():
        raise DiarizationCancelled()
    if hasattr(result, "sort_by_start_time"):
        result = result.sort_by_start_time()
    turns: list[tuple[float, float, int]] = []
    for segment in result:
        start = float(getattr(segment, "start", 0) or 0)
        end = float(getattr(segment, "end", start) or start)
        speaker = int(getattr(segment, "speaker", 0) or 0)
        if end < start:
            end = start
        turns.append((start, end, speaker))
    return turns


def _spawn_child(wav_path: str, speaker_count: int) -> subprocess.Popen:
    root = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = root if not previous else root + os.pathsep + previous
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    command = [
        sys.executable,
        "-u",
        "-m",
        "smartdownloader.diarize",
        wav_path,
        str(speaker_count),
    ]
    kwargs: dict = {
        "cwd": root,
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "bufsize": 0,
    }
    kwargs.update(console_popen_kwargs())
    try:
        proc = subprocess.Popen(command, **kwargs)
    except OSError as exc:
        raise DiarizationError(_clean(exc)) from exc
    _bind_job(proc)
    return proc


def _collect_child(
    proc: subprocess.Popen,
    cancelled: CancelFn,
    on_progress: ProgressFn,
    on_log: LogFn,
) -> list[tuple[float, float, int]]:
    messages: queue.Queue = queue.Queue()
    stderr_parts: list[bytes] = []
    threads = [
        threading.Thread(target=_pump_stdout, args=(proc, messages), name="speaker-out", daemon=True),
        threading.Thread(target=_pump_stderr, args=(proc, stderr_parts), name="speaker-err", daemon=True),
    ]
    for thread in threads:
        thread.start()

    started = time.monotonic()
    percent: float | None = None
    phase = "Detecting speakers"
    media_done: float | None = None
    media_total: float | None = None
    last_sent = 0.0
    turns: list[tuple[float, float, int]] | None = None
    error_text = ""
    exit_code: int | None = None

    def publish(force: bool = False) -> None:
        nonlocal last_sent
        now = time.monotonic()
        if not force and now - last_sent < 0.25:
            return
        on_progress(
            percent,
            f"{phase} · {_format_elapsed(now - started)}",
            media_done,
            media_total,
        )
        last_sent = now

    def handle(item: object) -> None:
        nonlocal percent, phase, media_done, media_total, turns, error_text, exit_code
        if isinstance(item, tuple):
            if item and item[0] == "exit":
                code = item[1]
                exit_code = int(code) if code is not None else proc.returncode
            return
        parsed = _parse_child_line(str(item))
        if parsed is None:
            return
        kind, payload = parsed
        if kind == "log":
            on_log(str(payload))
        elif kind == "error":
            error_text = str(payload)
        elif kind == "progress":
            value, detail, done, total_seconds = _progress_fields(payload)
            if value is not None:
                percent = float(value)
            if detail:
                phase = str(detail)
            if done is not None and total_seconds is not None:
                media_done = float(done)
                media_total = float(total_seconds)
        elif kind == "turns":
            try:
                turns = _decode_turns(str(payload))
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                error_text = _clean(exc)

    publish(force=True)
    try:
        while exit_code is None:
            if cancelled():
                _stop_child(proc)
                raise DiarizationCancelled()
            try:
                item = messages.get(timeout=0.2)
            except queue.Empty:
                if proc.poll() is not None:
                    try:
                        item = messages.get(timeout=1)
                    except queue.Empty:
                        exit_code = proc.returncode
                        break
                else:
                    publish()
                    continue
            handle(item)
            while True:
                try:
                    handle(messages.get_nowait())
                except queue.Empty:
                    break
            publish()
    finally:
        if proc.poll() is None:
            _stop_child(proc)
        for thread in threads:
            thread.join(timeout=2)
        for stream in (proc.stdout, proc.stderr):
            if stream is None:
                continue
            try:
                stream.close()
            except Exception:
                pass

    if error_text:
        raise DiarizationError(error_text)
    if turns is None:
        tail = b"".join(stderr_parts).decode("utf-8", errors="replace")
        tail = " ".join(tail.split())
        if len(tail) > 300:
            tail = tail[:297] + "..."
        message = f"Speaker detection stopped ({exit_code})."
        if tail:
            message = f"{message} {tail}"
        raise DiarizationError(message)
    publish(force=True)
    return turns


def _progress_fields(payload: object) -> tuple[float | None, str, float | None, float | None]:
    if isinstance(payload, tuple) and len(payload) >= 4:
        percent, detail, done, total = payload[:4]
        return percent, str(detail), done, total  # type: ignore[return-value]
    if isinstance(payload, tuple) and len(payload) >= 2:
        percent, detail = payload[:2]
        return percent, str(detail), None, None  # type: ignore[return-value]
    return None, "", None, None


def _parse_child_line(line: str) -> tuple[str, object] | None:
    if line.startswith("LOG\t"):
        return ("log", line[4:])
    if line.startswith("ERROR\t"):
        return ("error", line[6:])
    if line.startswith("TURNS\t"):
        return ("turns", line[6:])
    if line.startswith("PROGRESS\t"):
        rest = line[len("PROGRESS\t"):]
        fields = rest.split("\t")
        if len(fields) < 2:
            return None
        percent: float | None
        if not fields[0]:
            percent = None
        else:
            try:
                percent = float(fields[0])
            except ValueError:
                return None
        detail = fields[1]
        if len(fields) >= 4 and fields[2] and fields[3]:
            try:
                return ("progress", (percent, detail, float(fields[2]), float(fields[3])))
            except ValueError:
                return ("progress", (percent, detail))
        return ("progress", (percent, detail))
    return None


def _decode_turns(payload: str) -> list[tuple[float, float, int]]:
    data = json.loads(payload)
    if not isinstance(data, list):
        raise DiarizationError("Speaker detection returned an unexpected result.")
    turns: list[tuple[float, float, int]] = []
    for item in data:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise DiarizationError("Speaker detection returned an unexpected result.")
        start = float(item[0])
        end = float(item[1])
        speaker = int(item[2])
        if end < start:
            end = start
        turns.append((start, end, speaker))
    return turns


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _pump_stdout(proc: subprocess.Popen, messages: queue.Queue) -> None:
    try:
        stream = proc.stdout
        if stream is not None:
            for raw in iter(stream.readline, b""):
                text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if text:
                    messages.put(text)
    except Exception as exc:
        messages.put(f"ERROR\t{_clean(exc)}")
    finally:
        try:
            code = proc.wait(timeout=5)
        except Exception:
            code = proc.poll()
        messages.put(("exit", code, ""))


def _pump_stderr(proc: subprocess.Popen, parts: list[bytes]) -> None:
    stream = proc.stderr
    if stream is None:
        return
    try:
        while True:
            block = stream.read(4096)
            if not block:
                break
            parts.append(block)
            if sum(len(part) for part in parts) > 65536:
                parts[:] = [b"".join(parts)[-4096:]]
    except Exception:
        return


def _stop_child(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            return


def _win_kernel32():
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    return kernel32


def _bind_job(proc: subprocess.Popen) -> None:
    """Kill the child if this app exits before Cancel can run."""

    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes
    except Exception:
        return

    class _BasicLimit(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _ExtendedLimit(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimit),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    if ctypes.sizeof(_ExtendedLimit) != 144:
        return
    try:
        kernel32 = _win_kernel32()
    except Exception:
        return
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return
    info = _ExtendedLimit()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        kernel32.CloseHandle(job)
        return
    handle = getattr(proc, "_handle", None)
    if not handle or not kernel32.AssignProcessToJobObject(job, handle):
        kernel32.CloseHandle(job)
        return
    proc._sd_job = job  # type: ignore[attr-defined]


def _close_job(proc: subprocess.Popen) -> None:
    job = getattr(proc, "_sd_job", None)
    if not job:
        return
    proc._sd_job = None  # type: ignore[attr-defined]
    try:
        _win_kernel32().CloseHandle(job)
    except Exception:
        return


def _child_progress(
    percent: float | None,
    detail: str,
    done: float | None = None,
    total: float | None = None,
) -> None:
    shown = "" if percent is None else f"{percent:.4f}"
    if done is None or total is None:
        print(f"PROGRESS\t{shown}\t{detail}", flush=True)
        return
    print(f"PROGRESS\t{shown}\t{detail}\t{done:.3f}\t{total:.3f}", flush=True)


def _checked_speaker_count(value: int) -> int:
    if value < SPEAKER_COUNT_MIN or value > SPEAKER_COUNT_MAX:
        raise DiarizationError(
            f"Speaker count must be from {SPEAKER_COUNT_MIN} to {SPEAKER_COUNT_MAX}."
        )
    return value


def _child_main(argv: list[str]) -> int:
    hide_console_windows()
    if len(argv) != 2:
        print("ERROR\tSpeaker detection expected an audio file and a speaker count.", flush=True)
        return 2
    try:
        speaker_count = int(argv[1])
    except ValueError:
        print("ERROR\tSpeaker count must be a whole number.", flush=True)
        return 2
    if speaker_count < SPEAKER_COUNT_MIN or speaker_count > SPEAKER_COUNT_MAX:
        print(
            f"ERROR\tSpeaker count must be from {SPEAKER_COUNT_MIN} to {SPEAKER_COUNT_MAX}.",
            flush=True,
        )
        return 2
    try:
        audio = _read_wav(argv[0])
        turns = _diarize_inprocess(
            audio,
            cancelled=lambda: False,
            on_progress=_child_progress,
            on_log=lambda message: print(f"LOG\t{message}", flush=True),
            speaker_count=speaker_count,
        )
        print("TURNS\t" + json.dumps(turns, separators=(",", ":")), flush=True)
        return 0
    except DiarizationCancelled:
        return 3
    except DiarizationError as exc:
        print(f"ERROR\t{exc}", flush=True)
        return 2
    except Exception as exc:
        print(f"ERROR\t{_clean(exc)}", flush=True)
        return 2


def _engine(cancelled: CancelFn, on_log: LogFn, speaker_count: int):
    global _diarizer, _diarizer_speakers
    if _diarizer is not None and _diarizer_speakers == speaker_count:
        return _diarizer
    _diarizer = None
    try:
        import sherpa_onnx
    except ImportError as exc:
        raise DiarizationError(
            "Speaker detection needs the sherpa-onnx package. "
            "From the app folder run: "
            ".\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt"
        ) from exc
    segmentation, embedding = _model_paths(cancelled, on_log)
    threads = _speaker_threads()
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=segmentation,
                window_shift_ratio=0.1,
            ),
            num_threads=threads,
            provider="cpu",
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=embedding,
            num_threads=threads,
            provider="cpu",
        ),
        # A positive count makes the model use that many voices.
        # Leaving it unset lets clustering invent extra speakers.
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=speaker_count,
            threshold=0.5,
        ),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if hasattr(config, "validate") and not config.validate():
        raise DiarizationError("The speaker models are incomplete. Delete them and try again.")
    try:
        _diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
    except Exception as exc:
        raise DiarizationError(_clean(exc)) from exc
    _diarizer_speakers = speaker_count
    return _diarizer


def _speaker_threads() -> int:
    return max(1, min(8, os.cpu_count() or 1))


def speaker_models_ready() -> bool:
    """True when both speaker models are already stored on this computer."""

    root = os.path.join(app_dir(), "models")
    segmentation = os.path.join(root, _SEGMENTATION_DIR, "model.onnx")
    embedding = os.path.join(root, _EMBEDDING_NAME)
    return os.path.isfile(segmentation) and os.path.isfile(embedding)


def _model_paths(cancelled: CancelFn, on_log: LogFn) -> tuple[str, str]:
    root = os.path.join(app_dir(), "models")
    os.makedirs(root, exist_ok=True)
    segmentation = os.path.join(root, _SEGMENTATION_DIR, "model.onnx")
    embedding = os.path.join(root, _EMBEDDING_NAME)
    if not os.path.isfile(segmentation):
        archive = os.path.join(root, _SEGMENTATION_DIR + ".tar.bz2")
        on_log("Downloading the speaker segmentation model. This happens once.")
        _download(_SEGMENTATION_URL, archive, cancelled)
        on_log("Unpacking the speaker segmentation model.")
        with tarfile.open(archive, "r:bz2") as package:
            package.extractall(root, filter="data")
        os.remove(archive)
    if not os.path.isfile(segmentation):
        raise DiarizationError("The speaker segmentation model did not unpack.")
    if not os.path.isfile(embedding):
        on_log("Downloading the speaker embedding model. This happens once.")
        _download(_EMBEDDING_URL, embedding, cancelled)
    return segmentation, embedding


def _download(url: str, dest: str, cancelled: CancelFn) -> None:
    temporary = dest + ".part"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "SmartDownloader"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(temporary, "wb") as handle:
            while True:
                _raise_if_cancelled(cancelled)
                chunk = response.read(256 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
        if not os.path.isfile(temporary) or os.path.getsize(temporary) < 1000:
            raise DiarizationError(f"The download was empty: {os.path.basename(dest)}")
        os.replace(temporary, dest)
    except DiarizationCancelled:
        _remove(temporary)
        raise
    except Exception as exc:
        _remove(temporary)
        if isinstance(exc, DiarizationError):
            raise
        raise DiarizationError(_clean(exc)) from exc


def _as_float_mono(audio):
    import numpy as np

    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    return np.ascontiguousarray(samples)


def _write_wav(path: str, samples) -> None:
    import wave

    import numpy as np

    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(pcm.tobytes())


def _read_wav(path: str):
    import wave

    import numpy as np

    with wave.open(path, "rb") as handle:
        channels = handle.getnchannels()
        rate = handle.getframerate()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if channels != 1 or rate != 16000 or width != 2:
        raise DiarizationError("Speaker audio must be mono 16 kHz.")
    pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32)
    if pcm.size:
        pcm *= 1.0 / 32768.0
    return np.ascontiguousarray(pcm)


def _best_speaker(
    start: float,
    end: float,
    turns: list[tuple[float, float, int]],
) -> int | None:
    best: int | None = None
    best_overlap = 0.0
    for turn_start, turn_end, speaker in turns:
        overlap = min(end, turn_end) - max(start, turn_start)
        if overlap > best_overlap:
            best_overlap = overlap
            best = speaker
    if best is not None:
        return best
    if not turns:
        return None
    middle = (start + end) / 2.0
    nearest = min(turns, key=lambda turn: abs(((turn[0] + turn[1]) / 2.0) - middle))
    return nearest[2]


def _raise_if_cancelled(cancelled: CancelFn) -> None:
    if cancelled():
        raise DiarizationCancelled()


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _clean(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    if not text:
        text = exc.__class__.__name__
    if len(text) > 300:
        text = text[:297] + "..."
    return text


if __name__ == "__main__":
    raise SystemExit(_child_main(sys.argv[1:]))
