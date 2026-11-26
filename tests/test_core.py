"""Unit tests for naming, transcripts, settings, and summaries."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest

from smartdownloader.config import Settings, select_format
from smartdownloader.diarize import (
    DiarizationCancelled,
    _bind_job,
    _close_job,
    _collect_child,
    _format_elapsed,
    _parse_child_line,
    _speaker_threads,
    assign_speakers,
    diarize,
)
from smartdownloader.downloader import clean_error
from smartdownloader.models import VideoResult, summarize
from smartdownloader.speech import segments_to_cues, whisper_language
from smartdownloader.naming import (
    classify_url,
    find_existing,
    fit_stem,
    is_youtube_url,
    transcript_target,
    make_stem,
    safe_filename,
    split_urls,
    to_collection_url,
    video_outtmpl,
)
from smartdownloader.transcript import (
    caption_language_label,
    choose_caption_track,
    cues_from_subtitle,
    parse_timed_text,
    render_transcript,
)


ROLLING_VTT = """WEBVTT

00:00:00.000 --> 00:00:01.000
Hello

00:00:00.500 --> 00:00:01.500
Hello everyone

00:00:01.000 --> 00:00:02.500
Hello everyone and welcome

00:00:02.600 --> 00:00:04.000
and welcome to the show

00:00:05.000 --> 00:00:07.000
Today we will learn
"""

MANUAL_VTT = """WEBVTT

00:00:01.000 --> 00:00:03.000
This is the first sentence.

00:00:03.200 --> 00:00:06.000
This is the second sentence.
"""

TAGGED_VTT = """WEBVTT

00:00:00.000 --> 00:00:02.000
<c>Hello</c> <00:00:00.480><c>there</c>
"""

JSON3 = """
{
  "events": [
    {"tStartMs": 0, "segs": [{"utf8": "Hello "}, {"utf8": "everyone"}]},
    {"tStartMs": 1500, "segs": [{"utf8": "\\n"}]},
    {"tStartMs": 4000, "segs": [{"utf8": "Welcome back"}]}
  ]
}
"""


class NamingTests(unittest.TestCase):
    def test_classify_video_channel_and_playlist(self) -> None:
        self.assertEqual(classify_url(""), "empty")
        self.assertEqual(classify_url("https://example.com/watch?v=abcdefghijk"), "unknown")
        self.assertEqual(
            classify_url("https://www.youtube.com/watch?v=abcdefghijk"), "video"
        )
        self.assertEqual(
            classify_url("https://www.youtube.com/watch?v=abcdefghijk&list=PL123"),
            "video",
        )
        self.assertEqual(classify_url("https://youtu.be/abcdefghijk"), "video")
        self.assertEqual(
            classify_url("https://www.youtube.com/shorts/abcdefghijk"), "video"
        )
        self.assertEqual(classify_url("https://www.youtube.com/@veritasium"), "collection")
        self.assertEqual(
            classify_url("https://www.youtube.com/playlist?list=PL123"), "collection"
        )
        self.assertEqual(classify_url("https://www.youtube.com/"), "unknown")

    def test_rejects_lookalike_hosts(self) -> None:
        self.assertFalse(is_youtube_url("https://youtube.com.evil.com/watch?v=abcdefghijk"))
        self.assertFalse(is_youtube_url("https://notyoutube.com/watch?v=abcdefghijk"))
        self.assertTrue(is_youtube_url("https://m.youtube.com/watch?v=abcdefghijk"))

    def test_collection_url_uses_videos_tab(self) -> None:
        self.assertEqual(
            to_collection_url("https://www.youtube.com/@veritasium"),
            "https://www.youtube.com/@veritasium/videos",
        )
        self.assertEqual(
            to_collection_url("https://www.youtube.com/@veritasium/about"),
            "https://www.youtube.com/@veritasium/videos",
        )
        self.assertEqual(
            to_collection_url("https://www.youtube.com/@veritasium/shorts"),
            "https://www.youtube.com/@veritasium/shorts",
        )
        playlist = "https://www.youtube.com/playlist?list=PL123"
        self.assertEqual(to_collection_url(playlist), playlist)

    def test_split_urls_normalizes_each_link(self) -> None:
        urls = split_urls("youtu.be/abcdefghijk\nhttps://www.youtube.com/@name")
        self.assertEqual(
            urls,
            [
                "https://youtu.be/abcdefghijk",
                "https://www.youtube.com/@name",
            ],
        )

    def test_safe_filename_strips_windows_reserved_characters(self) -> None:
        self.assertEqual(safe_filename('a<>:"/\\|?*b'), "a b")
        self.assertEqual(safe_filename("CON"), "_CON")
        self.assertEqual(safe_filename("hello."), "hello")
        self.assertEqual(safe_filename("   "), "untitled")

    def test_stem_keeps_video_id_and_fits_the_path(self) -> None:
        self.assertEqual(make_stem("Hello", "abcdefghijk"), "Hello - abcdefghijk")
        folder = "C:\\" + ("nested\\" * 30)
        stem = fit_stem(folder, "A" * 200, "abcdefghijk", max_path=240)
        self.assertTrue(stem.endswith(" - abcdefghijk"))
        self.assertLess(len(os.path.abspath(folder) + "\\" + stem + ".mp4"), 280)

    def test_outtmpl_uses_forward_slashes_and_escapes_percent(self) -> None:
        template = video_outtmpl(
            os.path.join("C:\\Users\\Bill\\100% Videos"),
            "Title 100% - abcdefghijk",
        )
        self.assertNotIn("\\", template)
        self.assertIn("%(ext)s", template)
        self.assertIn("100%%", template)

    def test_find_existing_ignores_partial_files(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            channel = os.path.join(root, "Channel")
            os.makedirs(channel)
            final = os.path.join(channel, "Hello - abcdefghijk.mp4")
            with open(final, "wb") as handle:
                handle.write(b"video")
            with open(os.path.join(channel, "Hello - abcdefghijk.f137.mp4"), "wb") as handle:
                handle.write(b"fragment")
            with open(os.path.join(root, "Other - zzzzzzzzzzz.mp4"), "wb") as handle:
                handle.write(b"other")
            self.assertEqual(
                find_existing(root, "abcdefghijk", (".mp4", ".mkv", ".webm")),
                final,
            )
            self.assertIsNone(find_existing(root, "missingmiss", (".mp4",)))


class TranscriptTests(unittest.TestCase):
    def test_rolling_captions_collapse_to_stable_lines(self) -> None:
        cues = cues_from_subtitle(ROLLING_VTT, "vtt")
        self.assertEqual(
            [text for _start, text in cues],
            [
                "Hello everyone and welcome to the show",
                "Today we will learn",
            ],
        )
        self.assertEqual(cues[0][0], 0)
        self.assertEqual(cues[1][0], 5)

    def test_manual_captions_stay_separate(self) -> None:
        cues = parse_timed_text(MANUAL_VTT)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0][1], "This is the first sentence.")
        self.assertAlmostEqual(cues[1][0], 3.2)

    def test_caption_tags_are_removed(self) -> None:
        cues = parse_timed_text(TAGGED_VTT)
        self.assertEqual(cues, [(0, "Hello there")])

    def test_json3_events(self) -> None:
        cues = cues_from_subtitle(JSON3, "json3")
        self.assertEqual(
            cues,
            [(0, "Hello everyone"), (4, "Welcome back")],
        )

    def test_timestamp_formats(self) -> None:
        content = """WEBVTT

01:02:03.500 --> 01:02:04.000
Hours

02:03.500 --> 02:04.000
Minutes
"""
        cues = parse_timed_text(content)
        self.assertAlmostEqual(cues[0][0], 3723.5)
        self.assertAlmostEqual(cues[1][0], 123.5)

    def test_choose_caption_track(self) -> None:
        info = {
            "subtitles": {"en-US": [], "es": [], "live_chat": []},
            "automatic_captions": {"en-orig": [], "fr": []},
        }
        self.assertEqual(
            choose_caption_track(info, "en", True, True),
            ("en-US", "manual"),
        )
        spanish_only = {"subtitles": {"es": []}, "automatic_captions": {"en-orig": []}}
        self.assertEqual(
            choose_caption_track(spanish_only, "en", True, True),
            ("en-orig", "automatic"),
        )
        self.assertEqual(
            choose_caption_track(
                {"subtitles": {"es": []}, "automatic_captions": {"en": [], "es-orig": []}},
                "best",
                True,
                True,
            ),
            ("es", "manual"),
        )
        self.assertEqual(
            choose_caption_track(
                {"subtitles": {}, "automatic_captions": {"en": [], "es-orig": []}},
                "best",
                True,
                True,
            ),
            ("es-orig", "automatic"),
        )
        self.assertIsNone(
            choose_caption_track(
                {"subtitles": {}, "automatic_captions": {"en": []}},
                "en",
                True,
                False,
            )
        )
        self.assertIsNone(choose_caption_track(info, "en", False, False))

    def test_render_transcript_header(self) -> None:
        text = render_transcript(
            title="My Video",
            channel="Channel",
            video_id="abcdefghijk",
            url="https://www.youtube.com/watch?v=abcdefghijk",
            uploaded="2024-01-15",
            duration="3:12",
            captions=caption_language_label("en", "manual"),
            cues=[(0, "Hello there")],
        )
        self.assertIn("Title: My Video", text)
        self.assertIn("Video ID: abcdefghijk", text)
        self.assertIn("Captions: English (manual)", text)
        self.assertIn("[00:00] Hello there", text)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(caption_language_label("en", "local"), "English (local)")


class SettingsTests(unittest.TestCase):
    def test_round_trip_and_invalid_file(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "settings.json")
            settings = Settings(
                video_dir=os.path.join(root, "videos"),
                transcript_dir=os.path.join(root, "transcripts"),
                quality="1080",
                language="es",
                channel_limit=5,
                appearance="light",
                convert_output_dir=os.path.join(root, "converted"),
            )
            settings.save(path)
            loaded = Settings.load(path)
            self.assertEqual(loaded.quality, "1080")
            self.assertEqual(loaded.convert_output_dir, os.path.join(root, "converted"))
            self.assertEqual(loaded.language, "es")
            self.assertEqual(loaded.channel_limit, 5)
            self.assertEqual(loaded.appearance, "light")
            self.assertEqual(loaded.theme, "standard")
            self.assertEqual(loaded.transcript_source, "captions")
            self.assertEqual(loaded.whisper_model, "base")
            self.assertFalse(loaded.detect_speakers)
            self.assertEqual(loaded.speaker_count, 2)
            self.assertEqual(loaded.speaker_names, [])
            self.assertTrue(loaded.prefer_manual)

            local = Settings(
                video_dir=os.path.join(root, "videos"),
                transcript_dir=os.path.join(root, "transcripts"),
                transcript_source="local",
                whisper_model="small",
                detect_speakers=True,
                speaker_count=3,
                speaker_names=["Host", "Guest: One", ""],
            )
            local.save(path)
            loaded_local = Settings.load(path)
            self.assertEqual(loaded_local.transcript_source, "local")
            self.assertEqual(loaded_local.whisper_model, "small")
            self.assertTrue(loaded_local.detect_speakers)
            self.assertEqual(loaded_local.speaker_count, 3)
            self.assertEqual(loaded_local.speaker_names, ["Host", "Guest One"])
            self.assertEqual(Settings(speaker_count=0).speaker_count, 2)
            self.assertEqual(Settings(speaker_count=12).speaker_count, 2)

            with open(path, "w", encoding="utf-8") as handle:
                handle.write("{")
            fallback = Settings.load(path)
            self.assertEqual(fallback.quality, "highest")

    def test_unknown_quality_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "settings.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"quality": "potato", "language": "nope"}, handle)
            loaded = Settings.load(path)
            self.assertEqual(loaded.quality, "highest")
            self.assertEqual(loaded.language, "en")
            self.assertEqual(loaded.transcript_source, "captions")
            self.assertEqual(loaded.whisper_model, "base")

            with open(path, "w", encoding="utf-8") as handle:
                json.dump(
                    {"transcript_source": "remote", "whisper_model": "huge"},
                    handle,
                )
            unknown = Settings.load(path)
            self.assertEqual(unknown.transcript_source, "captions")
            self.assertEqual(unknown.whisper_model, "base")

    def test_theme_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "settings.json")
            settings = Settings(
                video_dir=os.path.join(root, "videos"),
                transcript_dir=os.path.join(root, "transcripts"),
                appearance="light",
                theme="mainframe",
            )
            settings.save(path)
            loaded = Settings.load(path)
            self.assertEqual(loaded.theme, "mainframe")
            self.assertEqual(loaded.appearance, "light")

            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"theme": "neon", "appearance": "light"}, handle)
            fallback = Settings.load(path)
            self.assertEqual(fallback.theme, "standard")
            self.assertEqual(fallback.appearance, "light")

            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"appearance": "dark"}, handle)
            missing = Settings.load(path)
            self.assertEqual(missing.theme, "standard")

    def test_theme_documents(self) -> None:
        from smartdownloader.themes import appearance_for, theme_document, theme_for

        mainframe = theme_for("mainframe")
        document = theme_document(mainframe)
        self.assertEqual(document["CTkFrame"]["corner_radius"], 0)
        self.assertEqual(document["CTk"]["fg_color"], ["#000000", "#000000"])
        self.assertEqual(document["CTkProgressBar"]["progress_color"], ["#33ff66", "#33ff66"])
        self.assertEqual(document["CTkButton"]["text_color"][0], document["CTkButton"]["text_color"][1])
        self.assertEqual(document["CTkFont"]["Windows"]["family"], "Consolas")
        self.assertEqual(theme_document(theme_for("colorful"))["CTkFont"]["Windows"]["family"], "Segoe UI")

        colorful = theme_document(theme_for("colorful"))
        self.assertNotEqual(colorful["CTkButton"]["fg_color"][0], colorful["CTkButton"]["fg_color"][1])
        self.assertNotEqual(
            colorful["CTkProgressBar"]["progress_color"][0],
            colorful["CTkProgressBar"]["progress_color"][1],
        )
        self.assertIsNone(theme_for("standard").palette)
        self.assertEqual(theme_for("no-such-theme").key, "standard")
        with self.assertRaises(ValueError):
            theme_document(theme_for("standard"))
        self.assertEqual(appearance_for("mainframe", "light"), "dark")
        self.assertEqual(appearance_for("amber", "system"), "dark")
        self.assertEqual(appearance_for("colorful", "light"), "light")
        self.assertEqual(appearance_for("ocean", "system"), "system")
        self.assertEqual(appearance_for("standard", "nope"), "dark")

    def test_format_selector(self) -> None:
        highest = select_format("highest", True)
        self.assertIn("+", highest)
        self.assertIn("best", highest)
        limited = select_format("1080", True)
        self.assertIn("height<=1080", limited)
        single = select_format("highest", False)
        self.assertNotIn("+", single)
        self.assertIn("mp4", single)

    def test_summarize(self) -> None:
        saved = VideoResult("abcdefghijk", "Hello", "saved")
        self.assertEqual(summarize([saved], False), "Saved video and transcript")
        mixed = [
            saved,
            VideoResult("bbbbbbbbbbb", "Two", "no_captions"),
            VideoResult("ccccccccccc", "Three", "failed", "unavailable"),
        ]
        self.assertEqual(
            summarize(mixed, False),
            "Finished — 1 saved, 1 without captions, 1 failed",
        )
        self.assertEqual(summarize([], True), "Cancelled")
        quiet = VideoResult("ddddddddddd", "Quiet", "no_captions", "No speech recognized")
        self.assertEqual(summarize([quiet], False), "Saved video — No speech recognized")

    def test_clean_error_adds_cookies_hint(self) -> None:
        message = clean_error(RuntimeError("ERROR: Sign in to confirm you're not a bot"))
        self.assertIn("cookies.txt", message)
        self.assertNotIn("ERROR:", message)


class SpeakerAndReprocessTests(unittest.TestCase):
    def test_assign_speakers_by_overlap(self) -> None:
        cues = [
            (0.2, 1.5, "Hello"),
            (2.2, 4.0, "Goodbye"),
        ]
        turns = [
            (0.0, 2.0, 7),
            (2.0, 5.0, 3),
        ]
        labeled = assign_speakers(cues, turns)
        self.assertEqual(labeled, [(0.2, "Speaker 1: Hello"), (2.2, "Speaker 2: Goodbye")])

    def test_speaker_names_follow_first_appearance(self) -> None:
        from smartdownloader.diarize import named_speakers

        cues = [
            (0.2, 1.5, "Hello"),
            (2.2, 4.0, "Goodbye"),
        ]
        turns = [
            (0.0, 2.0, 7),
            (2.0, 5.0, 3),
        ]
        labeled = assign_speakers(cues, turns, ["Patrick Scott Patterson", "Tommy: Tallarico"])
        self.assertEqual(
            labeled,
            [
                (0.2, "Patrick Scott Patterson: Hello"),
                (2.2, "Tommy Tallarico: Goodbye"),
            ],
        )
        self.assertEqual(
            named_speakers(labeled, ["Patrick Scott Patterson", "Tommy Tallarico"]),
            ["Patrick Scott Patterson", "Tommy Tallarico"],
        )
        blank_first = assign_speakers(cues, turns, ["", "Tommy Tallarico"])
        self.assertEqual(blank_first[0][1], "Speaker 1: Hello")
        self.assertEqual(blank_first[1][1], "Tommy Tallarico: Goodbye")

    def test_speaker_progress_clock_and_child_lines(self) -> None:
        self.assertEqual(_format_elapsed(0), "0:00")
        self.assertEqual(_format_elapsed(65), "1:05")
        self.assertEqual(_format_elapsed(3661), "1:01:01")
        self.assertEqual(_parse_child_line("LOG\thello"), ("log", "hello"))
        self.assertEqual(
            _parse_child_line("PROGRESS\t12.5\tDetecting speakers"),
            ("progress", (12.5, "Detecting speakers")),
        )
        self.assertEqual(
            _parse_child_line("PROGRESS\t\tLoading speaker models"),
            ("progress", (None, "Loading speaker models")),
        )
        self.assertEqual(
            _parse_child_line("PROGRESS\t12.5\tDetecting speakers\t30.000\t600.000"),
            ("progress", (12.5, "Detecting speakers", 30.0, 600.0)),
        )
        self.assertIsNone(_parse_child_line("not a status line"))
        threads = _speaker_threads()
        self.assertGreaterEqual(threads, 1)
        self.assertLessEqual(threads, 8)

    def test_empty_audio_skips_speaker_detection(self) -> None:
        import numpy as np

        turns = diarize(
            np.zeros(0, dtype=np.float32),
            cancelled=lambda: False,
            on_progress=lambda *_args: None,
            on_log=lambda *_args: None,
        )
        self.assertEqual(turns, [])

    def test_speaker_child_reports_turns_and_elapsed(self) -> None:
        code = (
            "print('LOG\\thello', flush=True)\n"
            "print('PROGRESS\\t\\tLoading speaker models', flush=True)\n"
            "print('PROGRESS\\t50\\tDetecting speakers', flush=True)\n"
            "print('TURNS\\t[[0.0, 1.5, 2]]', flush=True)\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-u", "-c", code],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        seen: list[tuple[float | None, str]] = []
        try:
            turns = _collect_child(
                proc,
                lambda: False,
                lambda percent, detail, *_rest: seen.append((percent, detail)),
                lambda message: seen.append((None, message)),
            )
        finally:
            if proc.poll() is None:
                proc.kill()
        self.assertEqual(turns, [(0.0, 1.5, 2)])
        self.assertTrue(any(detail == "hello" for _percent, detail in seen))
        self.assertTrue(any(percent == 50 and "·" in detail for percent, detail in seen))

    def test_speaker_child_cancel_stops_the_process(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-c", "import time; time.sleep(30)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        started = time.monotonic()
        try:
            with self.assertRaises(DiarizationCancelled):
                _collect_child(
                    proc,
                    lambda: True,
                    lambda *_args: None,
                    lambda *_args: None,
                )
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        self.assertLess(time.monotonic() - started, 8)
        self.assertIsNotNone(proc.poll())

    def test_closing_the_job_stops_the_child(self) -> None:
        if sys.platform != "win32":
            return
        proc = subprocess.Popen(
            [sys.executable, "-u", "-c", "import time; time.sleep(30)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        try:
            _bind_job(proc)
            self.assertTrue(getattr(proc, "_sd_job", None))
            _close_job(proc)
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
        self.assertIsNotNone(proc.poll())

    def test_transcript_target_overwrites_existing(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            video_dir = os.path.join(root, "videos")
            transcript_dir = os.path.join(root, "transcripts")
            os.makedirs(os.path.join(video_dir, "Chan"))
            os.makedirs(os.path.join(transcript_dir, "Chan"))
            video = os.path.join(video_dir, "Chan", "Hello - abcdefghijk.mp4")
            existing = os.path.join(transcript_dir, "Chan", "Hello - abcdefghijk.txt")
            with open(video, "wb") as handle:
                handle.write(b"video")
            with open(existing, "w", encoding="utf-8") as handle:
                handle.write("old\n")
            path, title, video_id, channel = transcript_target(
                video,
                video_dir,
                transcript_dir,
                organize_by_channel=True,
            )
            self.assertEqual(path, existing)
            self.assertEqual(title, "Hello")
            self.assertEqual(video_id, "abcdefghijk")
            self.assertEqual(channel, "Chan")

            fresh = os.path.join(video_dir, "Chan", "Other - bbbbbbbbbbb.mp4")
            with open(fresh, "wb") as handle:
                handle.write(b"video")
            path, title, video_id, channel = transcript_target(
                fresh,
                video_dir,
                transcript_dir,
                organize_by_channel=True,
            )
            self.assertEqual(video_id, "bbbbbbbbbbb")
            self.assertEqual(os.path.basename(path), "Other - bbbbbbbbbbb.txt")
            self.assertEqual(os.path.basename(os.path.dirname(path)), "Chan")

    def test_reprocess_writes_transcript_without_downloading(self) -> None:
        from smartdownloader import downloader

        with tempfile.TemporaryDirectory() as root:
            video_dir = os.path.join(root, "videos")
            transcript_dir = os.path.join(root, "transcripts")
            os.makedirs(video_dir)
            video = os.path.join(video_dir, "Clip - abcdefghijk.mp4")
            with open(video, "wb") as handle:
                handle.write(b"not a real video")
            settings = Settings(
                video_dir=video_dir,
                transcript_dir=transcript_dir,
                transcript_source="captions",
                detect_speakers=True,
                speaker_count=2,
                speaker_names=["Patrick", "Tommy"],
                organize_by_channel=False,
            )

            def fake_transcribe(path: str, **kwargs: object) -> tuple[list[tuple[float, str]], str]:
                self.assertEqual(path, video)
                self.assertTrue(kwargs["detect_speakers"])
                self.assertEqual(kwargs["speaker_count"], 2)
                self.assertEqual(kwargs["speaker_names"], ["Patrick", "Tommy"])
                return [(0.0, "Patrick: Hello again")], "English (local), speakers"

            original = downloader.transcribe_media
            downloader.transcribe_media = fake_transcribe  # type: ignore[assignment]
            try:
                downloader.reprocess_files(
                    [video],
                    settings,
                    cancelled=lambda: False,
                    on_progress=lambda *_args: None,
                    on_result=lambda _result: None,
                    on_log=lambda _message: None,
                )
            finally:
                downloader.transcribe_media = original
            written = os.path.join(transcript_dir, "Clip - abcdefghijk.txt")
            with open(written, encoding="utf-8") as handle:
                text = handle.read()
            self.assertIn("Patrick: Hello again", text)
            self.assertIn("Captions: English (local), speakers", text)
            self.assertTrue(os.path.isfile(video))


class LocalTranscriptTests(unittest.TestCase):
    def test_language_and_empty_segments(self) -> None:
        self.assertIsNone(whisper_language("best"))
        self.assertEqual(whisper_language("en-US"), "en")
        self.assertIsNone(whisper_language("!!!!"))

        class Segment:
            def __init__(self, start: float, text: str) -> None:
                self.start = start
                self.text = text

        cues = segments_to_cues(
            [Segment(1.5, " Hello "), Segment(2, "   "), Segment(-1, "Back")]
        )
        self.assertEqual(cues, [(1.5, "Hello"), (0.0, "Back")])

    def test_local_transcription_writes_file_and_reports_failure(self) -> None:
        from smartdownloader import downloader

        with tempfile.TemporaryDirectory() as root:
            video = os.path.join(root, "clip.mp4")
            with open(video, "wb") as handle:
                handle.write(b"not a real video")
            transcript = os.path.join(root, "clip.txt")
            settings = Settings(
                video_dir=root,
                transcript_dir=root,
                transcript_source="local",
                language="en",
                whisper_model="tiny",
            )
            info = {
                "id": "abcdefghijk",
                "title": "Clip",
                "channel": "Chan",
                "webpage_url": "https://www.youtube.com/watch?v=abcdefghijk",
                "upload_date": "20240115",
                "duration": 3,
            }

            def fake_transcribe(path: str, **kwargs: object) -> tuple[list[tuple[float, str]], str]:
                self.assertEqual(path, video)
                self.assertEqual(kwargs["model_name"], "tiny")
                self.assertEqual(kwargs["language"], "en")
                return [(0.0, "Hello from the local model")], "English (local)"

            original = downloader.transcribe_media
            downloader.transcribe_media = fake_transcribe  # type: ignore[assignment]
            try:
                saved, note = downloader._transcribe_local(
                    video,
                    transcript,
                    info,
                    settings,
                    cancelled=lambda: False,
                    on_progress=lambda *_args: None,
                    on_log=lambda _message: None,
                    index=1,
                    total=1,
                    title="Clip",
                )
            finally:
                downloader.transcribe_media = original
            self.assertEqual(saved, transcript)
            self.assertIsNone(note)
            with open(transcript, encoding="utf-8") as handle:
                text = handle.read()
            self.assertIn("Hello from the local model", text)
            self.assertIn("Captions: English (local)", text)

            def fail_transcribe(_path: str, **_kwargs: object) -> tuple[list[tuple[float, str]], str]:
                raise downloader.LocalTranscriptionError("speech model missing")

            downloader.transcribe_media = fail_transcribe  # type: ignore[assignment]
            try:
                saved, note = downloader._transcribe_local(
                    video,
                    transcript,
                    info,
                    settings,
                    cancelled=lambda: False,
                    on_progress=lambda *_args: None,
                    on_log=lambda _message: None,
                    index=1,
                    total=1,
                    title="Clip",
                )
            finally:
                downloader.transcribe_media = original
            self.assertIsNone(saved)
            self.assertEqual(note, "speech model missing")


class ChannelBatchTests(unittest.TestCase):
    def _videos(self) -> list[dict]:
        return [
            {"id": "aaaaaaaaaaa", "title": "A", "timestamp": 100, "index": 0, "date": "1970-01-01"},
            {"id": "bbbbbbbbbbb", "title": "B", "timestamp": 300, "index": 1, "date": "1970-01-01"},
            {"id": "ccccccccccc", "title": "C", "timestamp": 200, "index": 2, "date": "1970-01-01"},
            {"id": "ddddddddddd", "title": "D", "timestamp": None, "index": 3, "date": ""},
        ]

    def test_sort_newest_and_oldest(self) -> None:
        from smartdownloader.channel import date_text, entry_timestamp, sort_videos

        videos = self._videos()
        newest = [video["id"] for video in sort_videos(videos, "desc")]
        oldest = [video["id"] for video in sort_videos(videos, "asc")]
        self.assertEqual(
            newest,
            ["bbbbbbbbbbb", "ccccccccccc", "aaaaaaaaaaa", "ddddddddddd"],
        )
        self.assertEqual(
            oldest,
            ["aaaaaaaaaaa", "ccccccccccc", "bbbbbbbbbbb", "ddddddddddd"],
        )
        undated = [
            {"id": "aaaaaaaaaaa", "index": 0},
            {"id": "bbbbbbbbbbb", "index": 1},
            {"id": "ccccccccccc", "index": 2},
        ]
        self.assertEqual(
            [video["id"] for video in sort_videos(undated, "desc")],
            ["aaaaaaaaaaa", "bbbbbbbbbbb", "ccccccccccc"],
        )
        self.assertEqual(
            [video["id"] for video in sort_videos(undated, "asc")],
            ["ccccccccccc", "bbbbbbbbbbb", "aaaaaaaaaaa"],
        )
        stamp = entry_timestamp({"upload_date": "20240315"})
        self.assertIsNotNone(stamp)
        self.assertEqual(date_text(stamp), "2024-03-15")
        self.assertIsNone(entry_timestamp({}))

    def test_batch_skips_saved_and_continues(self) -> None:
        from smartdownloader.channel import select_batch, sort_videos, videos_per_run

        ordered = sort_videos(self._videos(), "desc")
        saved = {"bbbbbbbbbbb", "ccccccccccc"}
        chosen, pending = select_batch(ordered, saved, videos_per_run(1, 25))
        self.assertEqual([video["id"] for video in chosen], ["aaaaaaaaaaa"])
        self.assertEqual(
            [video["id"] for video in pending],
            ["aaaaaaaaaaa", "ddddddddddd"],
        )
        saved.add("aaaaaaaaaaa")
        chosen, pending = select_batch(ordered, saved, 10)
        self.assertEqual([video["id"] for video in chosen], ["ddddddddddd"])
        self.assertEqual(videos_per_run(10, 25), 10)
        self.assertEqual(videos_per_run(0, 25), 25)
        self.assertEqual(videos_per_run(0, 0), 0)
        everyone, _pending = select_batch(ordered, set(), 0)
        self.assertEqual(len(everyone), 4)

    def test_progress_file_records_what_is_on_disk(self) -> None:
        from smartdownloader.channel import progress_path, save_progress
        from smartdownloader.naming import saved_video_ids

        with tempfile.TemporaryDirectory() as root:
            channel = os.path.join(root, "Channel")
            os.makedirs(channel)
            with open(os.path.join(channel, "Talk - aaaaaaaaaaa.mp4"), "wb") as handle:
                handle.write(b"video")
            with open(os.path.join(channel, "Talk - bbbbbbbbbbb.mp4.part"), "wb") as handle:
                handle.write(b"partial")
            nested = os.path.join(root, "Other")
            os.makedirs(nested)
            with open(os.path.join(nested, "Other - ccccccccccc.webm"), "wb") as handle:
                handle.write(b"video")
            found = saved_video_ids(root)
            self.assertEqual(found, {"aaaaaaaaaaa", "ccccccccccc"})

            path = progress_path(channel, organize_by_channel=True, channel_key="UCxxxx")
            self.assertTrue(path.endswith("smartdownloader-progress.json"))
            loose = progress_path(root, organize_by_channel=False, channel_key="UCxxxx")
            self.assertIn("UCxxxx", os.path.basename(loose))
            save_progress(
                path,
                channel="Channel",
                channel_id="UCxxxx",
                url="https://www.youtube.com/@channel/videos",
                sort="asc",
                batch=10,
                videos=self._videos(),
                saved_ids=found,
            )
            with open(path, encoding="utf-8") as handle:
                document = json.load(handle)
            self.assertEqual(document["sort"], "asc")
            self.assertEqual(document["batch"], 10)
            flags = {item["id"]: item["downloaded"] for item in document["videos"]}
            self.assertTrue(flags["aaaaaaaaaaa"])
            self.assertFalse(flags["bbbbbbbbbbb"])
            self.assertEqual(document["videos"][0]["title"], "A")
            self.assertEqual(document["videos"][0]["index"], 0)
            self.assertEqual(document["videos"][0]["timestamp"], 100)
            self.assertNotIn("timestamp", document["videos"][3])

    def test_saved_channel_list_is_reused(self) -> None:
        from smartdownloader.channel import (
            find_saved_list,
            listing_caught_up,
            merge_listing,
            playlist_head,
            save_progress,
            sort_videos,
            videos_from_document,
        )
        from smartdownloader.channel import select_batch

        channel_id = "UC" + "a" * 22
        self.assertEqual(playlist_head(30), "1:30")
        self.assertNotIn("end", playlist_head(30))

        with tempfile.TemporaryDirectory() as root:
            folder = os.path.join(root, "Channel")
            os.makedirs(folder)
            path = os.path.join(folder, "smartdownloader-progress.json")
            save_progress(
                path,
                channel="Channel",
                channel_id=channel_id,
                url="https://www.youtube.com/@Foo/videos",
                sort="desc",
                batch=10,
                videos=[
                    {"id": "bbbbbbbbbbb", "title": "B", "timestamp": 300, "index": 5, "date": "1970-01-01"},
                    {"id": "aaaaaaaaaaa", "title": "A", "timestamp": 100, "index": 2, "date": "1970-01-01"},
                ],
                saved_ids=set(),
            )
            found = find_saved_list(root, "https://youtube.com/@foo")
            self.assertIsNotNone(found)
            assert found is not None
            self.assertEqual(found.channel, "Channel")
            self.assertEqual([video["index"] for video in found.videos], [5, 2])
            self.assertEqual([video["timestamp"] for video in found.videos], [300, 100])
            self.assertEqual(found.videos[0]["url"], "https://www.youtube.com/watch?v=bbbbbbbbbbb")

            by_id = find_saved_list(
                root,
                "https://www.youtube.com/channel/" + channel_id + "/videos",
            )
            self.assertIsNotNone(by_id)
            assert by_id is not None
            self.assertEqual(by_id.path, path)

            other = find_saved_list(root, "https://www.youtube.com/@someone-else/videos")
            self.assertIsNone(other)

            playlist = os.path.join(root, "smartdownloader-progress-playlist.json")
            with open(playlist, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "channel": "Playlist",
                        "channel_id": channel_id,
                        "url": "https://www.youtube.com/playlist?list=PLabcdefghij0123456789",
                        "updated": "2099-01-01T00:00:00",
                        "videos": [
                            {"id": "ccccccccccc", "title": "C", "date": "2024-01-01"},
                        ],
                    },
                    handle,
                )
            still_channel = find_saved_list(root, "https://youtube.com/@foo")
            assert still_channel is not None
            self.assertEqual(still_channel.channel, "Channel")
            same_list = find_saved_list(
                root,
                "https://www.youtube.com/watch?v=ccccccccccc&list=PLabcdefghij0123456789",
            )
            assert same_list is not None
            self.assertEqual(same_list.channel, "Playlist")

            old = {
                "channel": "Old",
                "channel_id": channel_id,
                "url": "https://www.youtube.com/@Old/videos",
                "sort": "asc",
                "videos": [
                    {"id": "ccccccccccc", "title": "C", "date": "2020-01-01", "downloaded": True},
                    {"id": "bbbbbbbbbbb", "title": "B", "date": "2021-01-01", "downloaded": False},
                    {"id": "aaaaaaaaaaa", "title": "A", "date": "", "downloaded": True},
                ],
            }
            loaded = videos_from_document(old)
            self.assertEqual([video["id"] for video in loaded], ["ccccccccccc", "bbbbbbbbbbb", "aaaaaaaaaaa"])
            self.assertEqual([video["index"] for video in loaded], [2, 1, 0])
            self.assertEqual(loaded[0]["date"], "2020-01-01")
            self.assertIsNone(loaded[2]["timestamp"])
            chosen, _pending = select_batch(loaded, set(), 0)
            self.assertEqual(len(chosen), 3)
            newest = [video["id"] for video in sort_videos(loaded, "desc")]
            self.assertEqual(newest, ["bbbbbbbbbbb", "ccccccccccc", "aaaaaaaaaaa"])

        saved = [
            {"id": "aaaaaaaaaaa", "title": "A", "timestamp": 100, "index": 0, "date": "1970-01-01"},
            {"id": "bbbbbbbbbbb", "title": "Old title", "timestamp": 200, "index": 1, "date": "1970-01-01"},
        ]
        head = [
            {"id": "eeeeeeeeeee", "title": "E", "timestamp": 400, "index": 0, "date": "1970-01-01"},
            {"id": "bbbbbbbbbbb", "title": "New title", "timestamp": 250, "index": 1, "date": "1970-01-01"},
        ]
        merged = merge_listing(saved, head)
        self.assertEqual([video["id"] for video in merged], ["eeeeeeeeeee", "aaaaaaaaaaa", "bbbbbbbbbbb"])
        self.assertEqual(merged[0]["index"], -1)
        self.assertEqual(merged[2]["title"], "New title")
        self.assertEqual(merged[2]["timestamp"], 250)
        known = {"aaaaaaaaaaa", "bbbbbbbbbbb"}
        self.assertTrue(listing_caught_up(head, known, 30, 2))
        self.assertFalse(
            listing_caught_up(
                [{"id": "eeeeeeeeeee"}, {"id": "ffffffffffff"}],
                known,
                2,
                2,
            )
        )
        self.assertTrue(listing_caught_up(head, known, 2, 2))

    def test_channel_settings_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "settings.json")
            settings = Settings(
                video_dir=root,
                transcript_dir=root,
                channel_sort="asc",
                channel_batch=10,
            )
            settings.save(path)
            loaded = Settings.load(path)
            self.assertEqual(loaded.channel_sort, "asc")
            self.assertEqual(loaded.channel_batch, 10)
            self.assertEqual(Settings(channel_sort="sideways").channel_sort, "desc")
            self.assertEqual(Settings(channel_batch=-4).channel_batch, 0)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"quality": "highest"}, handle)
            missing = Settings.load(path)
            self.assertEqual(missing.channel_sort, "desc")
            self.assertEqual(missing.channel_batch, 0)


class UsageMeterTests(unittest.TestCase):
    def test_busy_percent(self) -> None:
        from smartdownloader.usage import busy_percent

        self.assertEqual(busy_percent((0, 0), (50, 100)), 50)
        self.assertEqual(busy_percent((0, 0), (0, 100)), 100)
        self.assertEqual(busy_percent((10, 40), (10, 40)), 0)
        self.assertEqual(busy_percent((0, 50), (40, 60)), 0)
        self.assertEqual(busy_percent((0, 0), (25, 200)), 88)

    def test_needle_angle(self) -> None:
        from smartdownloader.meters import needle_angle

        self.assertEqual(needle_angle(0), 180)
        self.assertEqual(needle_angle(50), 90)
        self.assertEqual(needle_angle(100), 0)
        self.assertEqual(needle_angle(140), 0)
        self.assertEqual(needle_angle(-5), 180)


class LastUrlTests(unittest.TestCase):
    def test_last_url_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "settings.json")
            url = "https://www.youtube.com/@channel/videos"
            settings = Settings(video_dir=root, transcript_dir=root, last_url=f"  {url}  ")
            self.assertEqual(settings.last_url, url)
            settings.save(path)
            loaded = Settings.load(path)
            self.assertEqual(loaded.last_url, url)
            self.assertEqual(Settings(last_url=12).last_url, "")  # type: ignore[arg-type]
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"quality": "highest"}, handle)
            missing = Settings.load(path)
            self.assertEqual(missing.last_url, "")

    def test_url_history_keeps_newest_first(self) -> None:
        from smartdownloader.config import remember_url_history

        first = "https://www.youtube.com/watch?v=aaaaaaaaaaa"
        second = "https://www.youtube.com/watch?v=bbbbbbbbbbb"
        third = "https://www.youtube.com/@channel/videos"
        self.assertEqual(
            remember_url_history([first], [second, third]),
            [third, second, first],
        )
        self.assertEqual(
            remember_url_history([third, second, first], [second]),
            [second, third, first],
        )
        many = [f"https://youtu.be/{index:011d}" for index in range(101)]
        capped = remember_url_history([], many)
        self.assertEqual(len(capped), 100)
        self.assertEqual(capped[0], many[-1])
        self.assertNotIn(many[0], capped)

        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "settings.json")
            settings = Settings(video_dir=root, transcript_dir=root, last_url=first)
            self.assertEqual(settings.url_history, [first])
            settings.url_history = [third, first]
            settings.last_url = third
            settings.save(path)
            loaded = Settings.load(path)
            self.assertEqual(loaded.url_history, [third, first])
            self.assertEqual(loaded.last_url, third)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"last_url": second}, handle)
            seeded = Settings.load(path)
            self.assertEqual(seeded.url_history, [second])

    def test_channel_list_pages_are_plain_language(self) -> None:
        from smartdownloader.downloader import _listing_note

        self.assertEqual(
            _listing_note("[youtube:tab] UCxxxx page 3: Downloading API JSON"),
            "Reading the channel list, page 3",
        )
        self.assertEqual(
            _listing_note("[youtube:tab] playlist page 12: Downloading API JSON"),
            "Reading the channel list, page 12",
        )
        self.assertEqual(_listing_note("Downloading page 2"), "Reading the channel list, page 2")
        self.assertEqual(
            _listing_note("[youtube:tab] UCxxxx: Downloading API parameters API JSON"),
            "Reading the channel list",
        )
        self.assertIsNone(_listing_note("[download] Destination: video.mp4"))
        self.assertIsNone(_listing_note("[youtube:tab] UCxxxx: Downloading webpage"))


class ParallelTranscriptTests(unittest.TestCase):
    def test_transcripts_overlap_the_next_download(self) -> None:
        import threading

        from smartdownloader.downloader import _TranscriptLane, _TranscriptWork
        from smartdownloader.models import VideoResult

        state = {"download": 0, "transcript": 0, "overlap": False, "transcript_peak": 0}
        lock = threading.Lock()

        def finish(work: _TranscriptWork) -> VideoResult:
            with lock:
                state["transcript"] += 1
                state["transcript_peak"] = max(state["transcript_peak"], state["transcript"])
                if state["download"]:
                    state["overlap"] = True
            time.sleep(0.15)
            with lock:
                state["transcript"] -= 1
            return VideoResult(work.video_id, work.title, "saved", "Saved", work.video_path)

        lane = _TranscriptLane(finish, lambda _result: None, lambda: False)
        lane.start()
        try:
            for index in range(3):
                with lock:
                    state["download"] += 1
                    if state["transcript"]:
                        state["overlap"] = True
                time.sleep(0.05)
                with lock:
                    state["download"] -= 1
                lane.submit(
                    _TranscriptWork(
                        video_path=None,
                        transcript_path="",
                        info={},
                        title=f"Video {index}",
                        video_id=f"video{index:07d}",
                        index=index,
                        total=3,
                        use_local=True,
                        temp_dir=None,
                        track=None,
                    )
                )
        finally:
            lane.close()
        self.assertTrue(state["overlap"])
        self.assertEqual(state["transcript_peak"], 1)
        self.assertEqual(len(lane.results), 3)
        self.assertEqual([item.status for item in lane.results], ["saved", "saved", "saved"])

    def test_cancel_drops_queued_transcripts_and_temp_files(self) -> None:
        from smartdownloader.downloader import _TranscriptLane, _TranscriptWork

        calls: list[str] = []

        def finish(work: _TranscriptWork):
            calls.append(work.video_id)
            raise AssertionError("cancelled work should not be transcribed")

        with tempfile.TemporaryDirectory() as root:
            temp_dir = tempfile.mkdtemp(dir=root)
            with open(os.path.join(temp_dir, "captions.vtt"), "w", encoding="utf-8") as handle:
                handle.write("WEBVTT\n")
            work = _TranscriptWork(
                video_path=None,
                transcript_path="",
                info={},
                title="Queued",
                video_id="abcdefghijk",
                index=1,
                total=1,
                use_local=False,
                temp_dir=temp_dir,
                track=("en", "manual"),
            )
            lane = _TranscriptLane(finish, lambda _result: None, lambda: True)
            lane.start()
            lane.submit(work)
            lane.close()
            self.assertEqual(calls, [])
            self.assertFalse(os.path.isdir(temp_dir))
            self.assertEqual(lane.results, [])

    def test_progress_bar_stays_on_the_download(self) -> None:
        from smartdownloader.downloader import _LaneProgress
        from smartdownloader.models import Pace, Progress

        seen: list[Progress] = []
        lanes = _LaneProgress(seen.append)
        lanes.set_download(
            Progress(
                "Clip",
                "Downloading",
                40,
                "1 of 2",
                pace=Pace(10, 100, "bytes", "download"),
                step=2,
                steps=4,
            )
        )
        lanes.set_transcript(
            Progress(
                "Earlier",
                "Transcribing",
                15,
                "Recognizing speech",
                pace=Pace(30, 600, "media", "transcript"),
            )
        )
        self.assertEqual(seen[-1].percent, 40)
        self.assertEqual(seen[-1].phase, "Downloading")
        self.assertIn("Earlier", seen[-1].detail)
        self.assertIn("Recognizing speech", seen[-1].detail)
        self.assertEqual(seen[-1].pace, Pace(10, 100, "bytes", "download"))
        self.assertEqual(seen[-1].side_pace, Pace(30, 600, "media", "transcript"))
        self.assertEqual(seen[-1].steps, 4)
        lanes.downloads_finished()
        self.assertEqual(seen[-1].phase, "Transcribing")
        self.assertEqual(seen[-1].percent, 15)

    def test_caption_file_is_written_from_the_transcript_work(self) -> None:
        from smartdownloader.downloader import _TranscriptWork, _finish_transcript

        with tempfile.TemporaryDirectory() as root:
            temp_dir = tempfile.mkdtemp(dir=root)
            with open(os.path.join(temp_dir, "clip.en.vtt"), "w", encoding="utf-8") as handle:
                handle.write(
                    "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHello from captions\n"
                )
            transcript = os.path.join(root, "Clip - abcdefghijk.txt")
            work = _TranscriptWork(
                video_path=os.path.join(root, "Clip - abcdefghijk.mp4"),
                transcript_path=transcript,
                info={
                    "id": "abcdefghijk",
                    "title": "Clip",
                    "channel": "Chan",
                    "webpage_url": "https://www.youtube.com/watch?v=abcdefghijk",
                },
                title="Clip",
                video_id="abcdefghijk",
                index=1,
                total=2,
                use_local=False,
                temp_dir=temp_dir,
                track=("en", "manual"),
            )
            result = _finish_transcript(
                work,
                Settings(video_dir=root, transcript_dir=root),
                cancelled=lambda: False,
                on_progress=lambda _progress: None,
                on_log=lambda _message: None,
            )
            self.assertEqual(result.status, "saved")
            self.assertEqual(result.transcript_path, transcript)
            with open(transcript, encoding="utf-8") as handle:
                self.assertIn("Hello from captions", handle.read())
            self.assertFalse(os.path.isdir(temp_dir))


class PaceTests(unittest.TestCase):
    def test_media_speed_and_finish_estimate(self) -> None:
        from smartdownloader.models import Pace
        from smartdownloader.pace import (
            PaceTracker,
            RunEstimate,
            format_byte_speed,
            format_media_speed,
            status_text,
        )

        self.assertEqual(format_media_speed(12), "12× realtime\n0.20 min of video / s")
        self.assertEqual(format_byte_speed(18.4 * 1024 * 1024), "18.4 MB/s")

        tracker = PaceTracker()
        total = 600.0
        self.assertFalse(
            tracker.push(Pace(0, total, "media", "transcript"), phase="Transcribing", now=0).ready
        )
        readout = tracker.push(
            Pace(120, total, "media", "transcript"), phase="Transcribing", now=10
        )
        self.assertTrue(readout is not None and readout.ready)
        self.assertAlmostEqual(readout.speed or 0, 12.0)
        self.assertAlmostEqual(readout.seconds_left or 0, 40.0)

        short = PaceTracker()
        short.push(Pace(0, total, "media", "transcript"), phase="Transcribing", now=0)
        held = short.push(Pace(10, total, "media", "transcript"), phase="Transcribing", now=0.4)
        self.assertTrue(held is not None and not held.ready)

        reset = tracker.push(Pace(10, total, "media", "transcript"), phase="Transcribing", now=12)
        self.assertTrue(reset is not None and not reset.ready)

        download = PaceTracker()
        file_bytes = 920 * 1024 * 1024
        done_bytes = 184 * 1024 * 1024
        download.push(Pace(0, file_bytes, "bytes", "download"), phase="Downloading", now=0)
        byte_readout = download.push(
            Pace(done_bytes, file_bytes, "bytes", "download"), phase="Downloading", now=10
        )
        self.assertTrue(byte_readout is not None and byte_readout.ready)
        self.assertAlmostEqual(byte_readout.speed or 0, 18.4 * 1024 * 1024)
        self.assertAlmostEqual(byte_readout.seconds_left or 0, 40.0)

        run = RunEstimate()
        run.start(0)
        run.note_steps(1)
        run.note_finished(60)
        self.assertIsNone(run.seconds_left(60))
        run.note_steps(4)
        self.assertAlmostEqual(run.seconds_left(60) or 0, 180.0)
        self.assertEqual(run.seconds_left(240), 0.0)

        text = status_text(readout, byte_readout, None, 1_700_000_000)
        self.assertIn("Transcript 12× realtime", text)
        self.assertIn("0.20 min of video / s", text)
        self.assertIn("About 40 s left", text)
        self.assertIn("Download 18.4 MB/s", text)
        self.assertEqual(text.count("Done about "), 1)
        self.assertEqual(status_text(None, None, None, 0), "Estimating the finish time")
        batch = status_text(readout, None, 180, 1_700_000_000)
        self.assertIn("The run has about 3 min left", batch)
        self.assertIn("The run finishes about ", batch)
        self.assertNotIn("Done about ", batch)

    def test_download_and_transcript_pace_are_labeled(self) -> None:
        from smartdownloader import downloader
        from smartdownloader.downloader import _download_pace
        from smartdownloader.models import Pace
        from smartdownloader.speech import _collect

        self.assertEqual(
            _download_pace({"downloaded_bytes": 100, "total_bytes": 400}, 25),
            Pace(100, 400, "bytes", "download"),
        )
        self.assertEqual(_download_pace({}, 40), Pace(40, 100, "percent", "download"))
        self.assertIsNone(_download_pace({}, None))

        class Info:
            duration = 600
            language = "en"

        class Segment:
            def __init__(self, start: float, end: float, text: str) -> None:
                self.start = start
                self.end = end
                self.text = text

        class Model:
            def transcribe(self, _audio: object, **_kwargs: object):
                return [Segment(0, 120, "Hello"), Segment(120, 120, "")], Info()

        seen: list[tuple] = []
        cues, detected = _collect(
            Model(),
            object(),
            None,
            False,
            lambda: False,
            lambda *args: seen.append(args),
        )
        self.assertEqual(cues, [(0.0, 120.0, "Hello")])
        self.assertEqual(detected, "en")
        self.assertEqual(seen[0], (20.0, "Transcribing audio", 120.0, 600))
        self.assertEqual(seen[1][0], 20.0)
        self.assertEqual(seen[1][2], 120.0)

        with tempfile.TemporaryDirectory() as root:
            video = os.path.join(root, "clip.mp4")
            with open(video, "wb") as handle:
                handle.write(b"not a real video")
            captured: list = []

            def fake_transcribe(_path: str, **kwargs: object):
                report = kwargs["on_progress"]
                report(20, "Transcribing audio", 120, 600)
                report(5, "Detecting speakers", 30, 600)
                return [(0.0, "Hello")], "English (local)"

            original = downloader.transcribe_media
            downloader.transcribe_media = fake_transcribe  # type: ignore[assignment]
            try:
                downloader._transcribe_local(
                    video,
                    os.path.join(root, "clip.txt"),
                    {
                        "id": "abcdefghijk",
                        "title": "Clip",
                        "channel": "Chan",
                        "webpage_url": "https://www.youtube.com/watch?v=abcdefghijk",
                    },
                    Settings(video_dir=root, transcript_dir=root, transcript_source="local"),
                    cancelled=lambda: False,
                    on_progress=captured.append,
                    on_log=lambda _message: None,
                    index=2,
                    total=4,
                    title="Clip",
                )
            finally:
                downloader.transcribe_media = original
        paced = [item for item in captured if item.pace is not None]
        self.assertEqual([item.pace.kind for item in paced], ["transcript", "speakers"])
        self.assertEqual(paced[-1].steps, 4)
        self.assertEqual(paced[-1].pace.done, 30)
        self.assertEqual(paced[-1].pace.total, 600)

    def test_speaker_child_forwards_media_position(self) -> None:
        code = (
            "print('PROGRESS\\t12.5\\tDetecting speakers\\t30.000\\t600.000', flush=True)\n"
            "print('TURNS\\t[[0.0, 1.0, 1]]', flush=True)\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-u", "-c", code],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        seen: list[tuple] = []
        try:
            turns = _collect_child(
                proc,
                lambda: False,
                lambda *args: seen.append(args),
                lambda *_args: None,
            )
        finally:
            if proc.poll() is None:
                proc.kill()
        self.assertEqual(turns, [(0.0, 1.0, 1)])
        paced = [item for item in seen if len(item) >= 4 and item[2] == 30.0]
        self.assertTrue(paced)
        self.assertEqual(paced[-1][3], 600.0)


class DownloadPerformanceTests(unittest.TestCase):
    def test_log_line_reports_download_and_transcode_speed(self) -> None:
        from smartdownloader.downloader import (
            _DownloadPerformance,
            format_download_performance,
        )

        mebibyte = 1024 * 1024
        self.assertEqual(
            format_download_performance("Clip", 184 * mebibyte, 10, 184 * mebibyte, 0),
            "Clip: Downloaded 184.0 MB at 18.4 MB/s.",
        )
        self.assertEqual(
            format_download_performance("Clip", 184 * mebibyte, 10, 184 * mebibyte, 2),
            "Clip: Downloaded 184.0 MB at 18.4 MB/s. Transcoded at 92.0 MB/s.",
        )
        self.assertEqual(
            format_download_performance("Clip", 200 * mebibyte, 10, 150 * mebibyte, 2),
            "Clip: Downloaded 200.0 MB at 20.0 MB/s. Transcoded 150.0 MB at 75.0 MB/s.",
        )
        self.assertIsNone(format_download_performance("Clip", 0, 10, 0, 0))

        stats = _DownloadPerformance()
        stats.note_progress({"status": "downloading", "filename": "video.mp4"}, 0)
        stats.note_progress(
            {
                "status": "finished",
                "filename": "video.f1.mp4",
                "downloaded_bytes": 100 * mebibyte,
                "elapsed": 4,
            },
            4,
        )
        stats.note_progress(
            {
                "status": "finished",
                "filename": "audio.f2.m4a",
                "downloaded_bytes": 84 * mebibyte,
                "elapsed": 6,
            },
            100,
        )
        stats.note_progress(
            {
                "status": "finished",
                "filename": "clip.en.vtt",
                "downloaded_bytes": 4000,
                "elapsed": 1,
            },
            101,
        )
        stats.note_postprocessor({"status": "started", "postprocessor": "Merger"}, 101)
        stats.note_postprocessor({"status": "finished", "postprocessor": "Merger"}, 102)
        stats.note_postprocessor({"status": "started", "postprocessor": "VideoRemuxer"}, 102)
        stats.note_postprocessor({"status": "finished", "postprocessor": "VideoRemuxer"}, 103)
        stats.note_postprocessor({"status": "started", "postprocessor": "MoveFiles"}, 103)
        stats.note_postprocessor({"status": "finished", "postprocessor": "MoveFiles"}, 110)
        self.assertEqual(stats.download_seconds(), 10)
        self.assertEqual(stats.transcode_seconds, 2)
        self.assertEqual(
            stats.line("Clip", 184 * mebibyte),
            "Clip: Downloaded 184.0 MB at 18.4 MB/s. Transcoded at 92.0 MB/s.",
        )

        resumed = _DownloadPerformance()
        resumed.note_progress({"status": "downloading", "filename": "video.mp4"}, 2)
        resumed.note_progress(
            {"status": "finished", "filename": "video.mp4", "total_bytes": 10 * mebibyte},
            7,
        )
        self.assertEqual(
            resumed.line("Clip"),
            "Clip: Downloaded 10.0 MB at 2.0 MB/s.",
        )


class AudioExtractTests(unittest.TestCase):
    def test_times_and_output_choices(self) -> None:
        from smartdownloader.audio import (
            audio_output_path,
            duration_from_ffmpeg_text,
            encode_args,
            folder_choice_label,
            format_time,
            list_downloaded_videos,
            list_video_folders,
            parse_time,
            progress_seconds,
            validate_clip,
            videos_in_folder,
        )

        self.assertEqual(parse_time("90"), 90)
        self.assertEqual(parse_time("1:30"), 90)
        self.assertEqual(parse_time("1:02:03"), 3723)
        self.assertEqual(parse_time("1:02:03.5"), 3723.5)
        self.assertIsNone(parse_time(""))
        self.assertIsNone(parse_time("1:60"))
        self.assertEqual(format_time(0), "0:00")
        self.assertEqual(format_time(90), "1:30")
        self.assertEqual(format_time(3723), "1:02:03")
        self.assertIsNone(validate_clip(0, 90, 120))
        self.assertIn("after the start", validate_clip(10, 10, 120) or "")
        self.assertIn("past the end", validate_clip(0, 130, 120) or "")
        self.assertEqual(
            duration_from_ffmpeg_text("Duration: 00:12:04.32, start: 0.000000"),
            724.32,
        )
        self.assertEqual(progress_seconds("out_time=00:00:01.50"), 1.5)
        self.assertEqual(encode_args("MP3", "192 kbps"), ["-c:a", "libmp3lame", "-b:a", "192k"])
        self.assertEqual(encode_args("WAV", "16-bit 48 kHz"), ["-c:a", "pcm_s16le", "-ar", "48000"])

        with tempfile.TemporaryDirectory() as root:
            channel = os.path.join(root, "Channel")
            os.makedirs(channel)
            kept = os.path.join(channel, "Talk - abcdefghijk.mp4")
            partial = os.path.join(root, "Talk - abcdefghijk.mp4.part")
            loose = os.path.join(root, "notes.mp3")
            with open(kept, "wb") as handle:
                handle.write(b"video")
            with open(partial, "wb") as handle:
                handle.write(b"part")
            with open(loose, "wb") as handle:
                handle.write(b"song")
            found = list_downloaded_videos(root)
            self.assertEqual(found, [os.path.abspath(kept)])
            self.assertEqual(list_video_folders(root), [os.path.abspath(channel)])
            self.assertEqual(folder_choice_label(channel, root), "Channel")
            self.assertEqual(videos_in_folder(channel), [os.path.abspath(kept)])

            root_video = os.path.join(root, "Intro - zzzzzzzzzzz.mp4")
            with open(root_video, "wb") as handle:
                handle.write(b"root")
            os.makedirs(os.path.join(root, "Empty"))
            partial_dir = os.path.join(root, "Partial")
            os.makedirs(partial_dir)
            with open(os.path.join(partial_dir, "clip.mp4.part"), "wb") as handle:
                handle.write(b"part")
            self.assertEqual(
                list_video_folders(root),
                [os.path.abspath(root), os.path.abspath(channel)],
            )
            self.assertEqual(folder_choice_label(root, root), "Video folder")
            self.assertEqual(videos_in_folder(root), [os.path.abspath(root_video)])
            self.assertEqual(videos_in_folder(os.path.join(root, "Empty")), [])
            self.assertTrue(
                audio_output_path(root, "Talk - abcdefghijk.mp3", ".mp3").endswith("Talk - abcdefghijk.mp3")
            )

    def test_extract_writes_a_wav_clip(self) -> None:
        import wave

        from smartdownloader.audio import AudioJob, extract_audio
        from smartdownloader.downloader import ffmpeg_path

        ffmpeg = ffmpeg_path()
        if not ffmpeg:
            self.skipTest("ffmpeg is not installed")
        with tempfile.TemporaryDirectory() as root:
            source = os.path.join(root, "tone.wav")
            with wave.open(source, "w") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                handle.writeframes(b"\x00\x10" * 16000)
            output = os.path.join(root, "clip.wav")
            job = AudioJob(source, 0.25, 0.75, output, "WAV", "16-bit 48 kHz", "clip")
            extract_audio(job, ffmpeg, cancelled=lambda: False, on_progress=lambda _progress: None)
            with wave.open(output, "r") as handle:
                self.assertEqual(handle.getframerate(), 48000)
                self.assertGreater(handle.getnframes(), 20000)
                self.assertLess(handle.getnframes(), 28000)


class ConvertRetroTvTests(unittest.TestCase):
    def test_command_and_output_name(self) -> None:
        from smartdownloader.convert import (
            RETRO_TV_FILTER,
            RETRO_TV_PAD_FILTER,
            is_four_by_three,
            retro_tv_command,
            retro_tv_output_path,
            source_info_from_ffmpeg_text,
        )

        report = """
Input #0, mov, from 'clip.mp4':
  Duration: 00:00:12.00, start: 0.000000, bitrate: 100 kb/s
  Stream #0:0[0x1](und): Video: h264, yuv420p, 640x480 [SAR 1:1 DAR 4:3], 30 fps
  Stream #0:1[0x2](und): Video: mjpeg, yuvj420p, 100x100 (attached pic)
  Stream #0:2[0x3](und): Audio: aac, 48000 Hz, stereo, fltp, 128 kb/s
"""
        info = source_info_from_ffmpeg_text(report)
        self.assertTrue(info.has_video)
        self.assertTrue(info.has_audio)
        self.assertEqual(info.duration, 12.0)
        self.assertAlmostEqual(info.aspect or 0, 4 / 3)
        self.assertTrue(is_four_by_three(info.aspect))
        self.assertIsNone(info.video_kbps)
        self.assertEqual(info.audio_kbps, 128)
        self.assertEqual(info.format_kbps, 100)
        rated = source_info_from_ffmpeg_text(
            "Duration: 00:01:00.20, start: 0.000000, bitrate: 310 kb/s\n"
            "Stream #0:0(eng): Video: vp9, yuv420p, 480x360, 143 kb/s, SAR 1:1 DAR 4:3, 29.94 fps\n"
            "Stream #0:1(eng): Audio: opus, 48000 Hz, stereo, fltp, 159 kb/s\n"
        )
        self.assertEqual(rated.video_kbps, 143)
        self.assertEqual(rated.audio_kbps, 159)
        from smartdownloader.convert import matched_video_kbps

        self.assertEqual(matched_video_kbps(rated), 143)
        missing_video = source_info_from_ffmpeg_text(
            "Duration: 00:01:00.00, bitrate: 310 kb/s\n"
            "Stream #0:0: Video: h264, yuv420p, 480x360, 29.97 fps\n"
            "Stream #0:1: Audio: opus, 48000 Hz, stereo, 159 kb/s\n"
        )
        self.assertEqual(matched_video_kbps(missing_video), 151)
        silent = source_info_from_ffmpeg_text(
            "Duration: 00:00:01.00, start: 0.000000\n"
            "Stream #0:0: Video: mpeg2video, yuv420p, 720x480, 29.97 fps\n"
        )
        self.assertTrue(silent.has_video)
        self.assertFalse(silent.has_audio)
        self.assertAlmostEqual(silent.aspect or 0, 720 / 480)
        self.assertFalse(is_four_by_three(silent.aspect))
        wide = source_info_from_ffmpeg_text(
            "Stream #0:0: Video: h264, yuv420p, 1920x1080 [SAR 1:1 DAR 16:9], 30 fps\n"
        )
        self.assertAlmostEqual(wide.aspect or 0, 16 / 9)
        self.assertFalse(is_four_by_three(wide.aspect))
        portrait = source_info_from_ffmpeg_text(
            "Stream #0:0: Video: h264, yuv420p, 1080x1440, 30 fps\n"
        )
        self.assertAlmostEqual(portrait.aspect or 0, 3 / 4)
        anamorphic = source_info_from_ffmpeg_text(
            "Stream #0:0: Video: mpeg2video, yuv420p, 720x480 [SAR 8:9 DAR 4:3], 29.97 fps\n"
        )
        self.assertTrue(is_four_by_three(anamorphic.aspect))

        with_audio = retro_tv_command("ffmpeg", "in.mp4", "out.mpg", has_audio=True)
        self.assertEqual(
            with_audio[with_audio.index("-filter_complex") :],
            [
                "-filter_complex",
                RETRO_TV_FILTER,
                "-map",
                "[v]",
                "-map",
                "0:a:0",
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
                "-q:v",
                "3",
                "-qmin",
                "2",
                "-qmax",
                "12",
                "-maxrate:v",
                "8000k",
                "-bufsize:v",
                "1835008",
                "-sc_threshold",
                "1000000000",
                "-mpv_flags",
                "+strict_gop",
                "-aspect",
                "16:9",
                "-colorspace",
                "smpte170m",
                "-color_range",
                "tv",
                "-c:a",
                "mp2",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-muxrate",
                "10000k",
                "-f",
                "vob",
                "out.mpg",
            ],
        )
        self.assertNotIn("anullsrc=channel_layout=stereo:sample_rate=48000", with_audio)
        padded = retro_tv_command("ffmpeg", "in.mp4", "out.mpg", has_audio=True, four_by_three=False)
        pad_filter = padded[padded.index("-filter_complex") + 1]
        self.assertEqual(pad_filter, RETRO_TV_FILTER)
        self.assertEqual(pad_filter, RETRO_TV_PAD_FILTER)
        self.assertIn("scale=1920:1080:force_original_aspect_ratio=decrease", pad_filter)
        self.assertIn("pad=1920:1080:(ow-iw)/2:(oh-ih)/2:black", pad_filter)
        self.assertIn("scale=720:480", pad_filter)
        from smartdownloader.convert import ConvertError, encode_from_labels

        smaller = retro_tv_command(
            "ffmpeg",
            "in.mp4",
            "out.mpg",
            has_audio=True,
            quantizer=8,
            qmin=6,
            max_rate="5000k",
            audio_bitrate="128k",
        )
        self.assertEqual(smaller[smaller.index("-q:v") + 1], "8")
        self.assertEqual(smaller[smaller.index("-qmin") + 1], "6")
        self.assertEqual(smaller[smaller.index("-qmax") + 1], "12")
        self.assertEqual(smaller[smaller.index("-maxrate:v") + 1], "5000k")
        self.assertEqual(smaller[smaller.index("-b:a") + 1], "192k")
        self.assertEqual(smaller[smaller.index("-muxrate") + 1], "7000k")
        self.assertEqual(smaller[smaller.index("-f") + 1], "vob")
        self.assertEqual(smaller[smaller.index("-ar") + 1], "48000")
        self.assertEqual(smaller[smaller.index("-ac") + 1], "2")
        self.assertEqual(encode_from_labels("8", "6", "5000 kb/s", "128 kb/s"), (8, 6, "5000k", "128k"))
        from smartdownloader.convert import CONVERT_PRESETS

        self.assertEqual(CONVERT_PRESETS["Retro_TV"], "3")
        self.assertEqual(CONVERT_PRESETS["RetroTV_Small"], "5")
        self.assertEqual(CONVERT_PRESETS["RetroTV_2"], "3")
        square = retro_tv_command(
            "ffmpeg",
            "in.mp4",
            "out.mpg",
            has_audio=True,
            preset="RetroTV_2",
        )
        from smartdownloader.convert import RETRO_TV_2_FILTER

        self.assertEqual(square[square.index("-filter_complex") + 1], RETRO_TV_2_FILTER)
        self.assertEqual(square[square.index("-aspect") + 1], "3:2")
        self.assertIn("setsar=1", RETRO_TV_2_FILTER)
        self.assertNotIn("setsar=32/27", RETRO_TV_2_FILTER)
        self.assertIn("scale=720:480:force_original_aspect_ratio=decrease", RETRO_TV_2_FILTER)
        self.assertEqual(encode_from_labels("5", "2", "8000 kb/s", "160 kb/s"), (5, 2, "8000k", "160k"))
        kept = retro_tv_command(
            "ffmpeg",
            "in.mp4",
            "out.mpg",
            has_audio=True,
            video_bitrate="143k",
            audio_bitrate="160k",
        )
        self.assertEqual(kept[kept.index("-b:v") + 1], "143k")
        self.assertEqual(kept[kept.index("-minrate:v") + 1], "143k")
        self.assertEqual(kept[kept.index("-maxrate:v") + 1], "143k")
        self.assertEqual(kept[kept.index("-b:a") + 1], "192k")
        self.assertEqual(kept[kept.index("-muxrate") + 1], "2143k")
        self.assertEqual(kept[kept.index("-f") + 1], "vob")
        self.assertNotIn("-q:v", kept)
        with self.assertRaises(ConvertError):
            encode_from_labels("3", "8", "8000 kb/s", "192 kb/s")
        silent_command = retro_tv_command("ffmpeg", "in.mp4", "out.mpg", has_audio=False)
        self.assertEqual(
            silent_command[silent_command.index("-i") + 1 : silent_command.index("-filter_complex")],
            ["in.mp4", "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"],
        )
        self.assertEqual(
            [silent_command[index + 1] for index, item in enumerate(silent_command) if item == "-map"],
            ["[v]", "1:a:0"],
        )
        self.assertNotIn("-ss", with_audio)
        self.assertNotIn("-t", with_audio)
        clip = retro_tv_command(
            "ffmpeg",
            "in.mp4",
            "out.mpg",
            has_audio=True,
            start=60,
            stop=120,
        )
        self.assertEqual(clip[clip.index("-ss") + 1], "60.000")
        self.assertEqual(clip[clip.index("-t") + 1], "60.000")
        self.assertLess(clip.index("-ss"), clip.index("-i"))
        self.assertLess(clip.index("-t"), clip.index("-i"))
        from smartdownloader.convert import clip_bounds

        self.assertEqual(clip_bounds(0, None, 90), (0.0, None))
        self.assertEqual(clip_bounds(0, 90, 90), (0.0, None))
        self.assertEqual(clip_bounds(60, 120, 180), (60.0, 120.0))
        self.assertEqual(clip_bounds(60, None, 90), (60.0, 90.0))
        self.assertEqual(clip_bounds(60, 120, None), (60.0, 120.0))
        with self.assertRaises(ConvertError):
            clip_bounds(120, 130, 90)
        with self.assertRaises(ConvertError):
            clip_bounds(80, 60, 90)

        with tempfile.TemporaryDirectory() as root:
            source = os.path.join(root, "NES-Super_Mario_Bros._3.mp4")
            self.assertEqual(
                retro_tv_output_path(source),
                os.path.join(root, "NES-Super_Mario_Bros._3 - Retro_TV.mpg"),
            )
            self.assertEqual(
                retro_tv_output_path(source, "RetroTV_Small"),
                os.path.join(root, "NES-Super_Mario_Bros._3 - RetroTV_Small.mpg"),
            )
            already = os.path.join(root, "Clip - Retro_TV.mpg")
            self.assertNotEqual(os.path.normcase(retro_tv_output_path(already)), os.path.normcase(already))
            output_dir = os.path.join(root, "converted")
            self.assertEqual(
                retro_tv_output_path(source, "Retro_TV", output_dir),
                os.path.join(output_dir, "NES-Super_Mario_Bros._3 - Retro_TV.mpg"),
            )

    def test_folder_lists_videos_and_keeps_retro_tv_files(self) -> None:
        from smartdownloader.convert import convert_sources, is_retro_tv_output

        self.assertTrue(is_retro_tv_output(r"C:\Shows\Done - Retro_TV.mpg"))
        self.assertTrue(is_retro_tv_output(r"C:\Shows\Done - Retro_TV copy.mpg"))
        self.assertTrue(is_retro_tv_output(r"C:\Shows\Done - RetroTV_Small.mpg"))
        self.assertTrue(is_retro_tv_output(r"C:\Shows\Done - RetroTV_Small copy.mpg"))
        self.assertFalse(is_retro_tv_output(r"C:\Shows\Done - Retro_TV.mp4"))
        self.assertFalse(is_retro_tv_output(r"C:\Shows\Source.mpg"))

        with tempfile.TemporaryDirectory() as root:
            nested = os.path.join(root, "Nested")
            os.makedirs(nested)
            names = [
                "Talk.mp4",
                "Other.MKV",
                "notes.txt",
                "Talk.mp4.part",
                "Clip.f248.mp4",
                "Done - Retro_TV.mpg",
                "Clip - RetroTV_Small.mpg",
                "Source.mpg",
            ]
            for name in names:
                with open(os.path.join(root, name), "wb") as handle:
                    handle.write(b"v")
            with open(os.path.join(nested, "Deep.mp4"), "wb") as handle:
                handle.write(b"v")
            found, kept = convert_sources(root)
            self.assertEqual(kept, 2)
            self.assertEqual(
                [os.path.basename(path) for path in found],
                ["Other.MKV", "Source.mpg", "Talk.mp4"],
            )
            self.assertEqual(convert_sources(os.path.join(root, "missing")), ([], 0))

        from smartdownloader.convert import ConvertJob, run_convert_jobs

        logs: list[str] = []
        run_convert_jobs(
            [ConvertJob("in.mp4", "out.mpg", "Retro_TV", "out.mpg")],
            cancelled=lambda: True,
            on_progress=lambda _progress: None,
            on_result=lambda _result: None,
            on_log=logs.append,
        )
        self.assertEqual(logs, ["Stopped the remaining videos."])

    def test_retro_tv_writes_the_television_window(self) -> None:
        from smartdownloader.convert import ConvertJob, RETRO_TV, convert_video
        from smartdownloader.downloader import ffmpeg_path
        from smartdownloader.windows import console_popen_kwargs

        ffmpeg = ffmpeg_path()
        if not ffmpeg:
            self.skipTest("ffmpeg is not installed")
        with tempfile.TemporaryDirectory() as root:
            source = os.path.join(root, "white.mpg")
            made = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-nostdin",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=white:s=640x480:r=30:d=0.4",
                    "-t",
                    "0.4",
                    "-c:v",
                    "mpeg2video",
                    "-pix_fmt",
                    "yuv420p",
                    "-f",
                    "mpeg",
                    source,
                ],
                capture_output=True,
                check=False,
                **console_popen_kwargs(),
            )
            if made.returncode != 0 or not os.path.isfile(source):
                self.skipTest("ffmpeg could not make a sample video")
            output = os.path.join(root, "white - Retro_TV.mpg")
            convert_video(
                ConvertJob(source, output, RETRO_TV, "white - Retro_TV.mpg"),
                ffmpeg,
                cancelled=lambda: False,
                on_progress=lambda _progress: None,
            )
            described = subprocess.run(
                [ffmpeg, "-hide_banner", "-i", output],
                capture_output=True,
                check=False,
                **console_popen_kwargs(),
            )
            text = described.stderr.decode("utf-8", "replace")
            self.assertIn("mpeg2video (Main)", text)
            self.assertIn("yuv420p(tv, smpte170m", text)
            self.assertIn("720x480", text)
            self.assertIn("SAR 32:27", text)
            self.assertIn("DAR 16:9", text)
            self.assertIn("29.97 fps", text)
            self.assertIn("mp2", text)
            self.assertIn("48000 Hz", text)
            self.assertIn("stereo", text)
            self.assertIn("192 kb/s", text)
            center = _luma_average(ffmpeg, output, "80:80:320:200")
            top = _luma_average(ffmpeg, output, "40:8:320:16")
            side = _luma_average(ffmpeg, output, "8:8:16:200")
            self.assertGreater(center, 180, f"center YAVG {center}")
            self.assertGreater(top, 180, f"top YAVG {top}")
            self.assertLess(side, 30, f"side bar YAVG {side}")

    def test_wide_picture_fills_the_frame(self) -> None:
        from smartdownloader.convert import RETRO_TV, ConvertJob, convert_video
        from smartdownloader.downloader import ffmpeg_path
        from smartdownloader.windows import console_popen_kwargs

        ffmpeg = ffmpeg_path()
        if not ffmpeg:
            self.skipTest("ffmpeg is not installed")
        with tempfile.TemporaryDirectory() as root:
            source = os.path.join(root, "wide.mpg")
            made = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-nostdin",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=white:s=640x360:r=30:d=0.4",
                    "-t",
                    "0.4",
                    "-c:v",
                    "mpeg2video",
                    "-pix_fmt",
                    "yuv420p",
                    "-f",
                    "mpeg",
                    source,
                ],
                capture_output=True,
                check=False,
                **console_popen_kwargs(),
            )
            if made.returncode != 0 or not os.path.isfile(source):
                self.skipTest("ffmpeg could not make a sample video")
            output = os.path.join(root, "wide - Retro_TV.mpg")
            convert_video(
                ConvertJob(source, output, RETRO_TV, "wide - Retro_TV.mpg"),
                ffmpeg,
                cancelled=lambda: False,
                on_progress=lambda _progress: None,
            )
            center = _luma_average(ffmpeg, output, "80:80:320:200")
            top = _luma_average(ffmpeg, output, "8:8:40:16")
            corner = _luma_average(ffmpeg, output, "8:8:700:16")
            self.assertGreater(center, 180, f"center YAVG {center}")
            self.assertGreater(top, 180, f"top YAVG {top}")
            self.assertGreater(corner, 180, f"corner YAVG {corner}")

    def test_retrotv2_uses_square_pixels_and_bars(self) -> None:
        from smartdownloader.convert import RETRO_TV_2, ConvertJob, convert_video
        from smartdownloader.downloader import ffmpeg_path
        from smartdownloader.windows import console_popen_kwargs

        ffmpeg = ffmpeg_path()
        if not ffmpeg:
            self.skipTest("ffmpeg is not installed")
        with tempfile.TemporaryDirectory() as root:
            wide = os.path.join(root, "wide.mpg")
            tall = os.path.join(root, "tall.mpg")
            for path, size in ((wide, "640x360"), (tall, "640x480")):
                made = subprocess.run(
                    [
                        ffmpeg, "-hide_banner", "-nostdin", "-y",
                        "-f", "lavfi", "-i", f"color=c=white:s={size}:r=30:d=0.4",
                        "-t", "0.4", "-c:v", "mpeg2video", "-pix_fmt", "yuv420p",
                        "-f", "mpeg", path,
                    ],
                    capture_output=True,
                    check=False,
                    **console_popen_kwargs(),
                )
                if made.returncode != 0 or not os.path.isfile(path):
                    self.skipTest("ffmpeg could not make a sample video")
            wide_out = os.path.join(root, "wide - RetroTV_2.mpg")
            convert_video(
                ConvertJob(wide, wide_out, RETRO_TV_2, "wide - RetroTV_2.mpg"),
                ffmpeg,
                cancelled=lambda: False,
                on_progress=lambda _progress: None,
            )
            described = subprocess.run(
                [ffmpeg, "-hide_banner", "-i", wide_out],
                capture_output=True,
                check=False,
                **console_popen_kwargs(),
            )
            text = described.stderr.decode("utf-8", "replace")
            self.assertIn("720x480", text)
            self.assertIn("SAR 1:1", text)
            self.assertIn("DAR 3:2", text)
            self.assertGreater(_luma_average(ffmpeg, wide_out, "80:80:320:200"), 180)
            self.assertLess(_luma_average(ffmpeg, wide_out, "40:8:320:12"), 40)
            self.assertGreater(_luma_average(ffmpeg, wide_out, "16:40:200:80"), 180)
            tall_out = os.path.join(root, "tall - RetroTV_2.mpg")
            convert_video(
                ConvertJob(tall, tall_out, RETRO_TV_2, "tall - RetroTV_2.mpg"),
                ffmpeg,
                cancelled=lambda: False,
                on_progress=lambda _progress: None,
            )
            self.assertGreater(_luma_average(ffmpeg, tall_out, "40:8:320:16"), 180)
            self.assertLess(_luma_average(ffmpeg, tall_out, "8:8:16:200"), 40)


def _luma_average(ffmpeg: str, path: str, crop: str) -> float:
    from smartdownloader.windows import console_popen_kwargs

    completed = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-i",
            path,
            "-vf",
            f"crop={crop}:exact=1,format=yuv444p,signalstats,metadata=print:file=-",
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        check=False,
        **console_popen_kwargs(),
    )
    text = completed.stdout.decode("utf-8", "replace") + completed.stderr.decode("utf-8", "replace")
    match = re.search(r"lavfi\.signalstats\.YAVG=([0-9.]+)", text)
    if match is None:
        raise AssertionError(f"no YAVG for crop {crop}\n{text[-500:]}")
    return float(match.group(1))


class ConsoleWindowTests(unittest.TestCase):
    def test_helper_processes_have_no_console(self) -> None:
        from smartdownloader.windows import console_popen_kwargs, hide_console_windows

        hide_console_windows()
        kwargs = console_popen_kwargs()
        if sys.platform != "win32":
            self.assertEqual(kwargs, {})
            return
        self.assertTrue(kwargs["creationflags"] & subprocess.CREATE_NO_WINDOW)
        info = kwargs["startupinfo"]
        self.assertTrue(info.dwFlags & subprocess.STARTF_USESHOWWINDOW)
        self.assertEqual(info.wShowWindow, subprocess.SW_HIDE)
        self.assertTrue(getattr(subprocess.Popen, "_hides_console", False))
        completed = subprocess.run(
            [sys.executable, "-c", "print(1)"],
            capture_output=True,
            check=True,
            **kwargs,
        )
        self.assertEqual(completed.stdout.strip(), b"1")
        hide_console_windows()
        self.assertTrue(getattr(subprocess.Popen, "_hides_console", False))

        already = "yt_dlp.utils" in sys.modules
        import yt_dlp.utils as yt_utils

        if not already:
            hidden = any(getattr(cls, "_hides_console", False) for cls in yt_utils.Popen.__mro__)
            self.assertTrue(hidden)


if __name__ == "__main__":
    unittest.main()
