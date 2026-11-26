"""Desktop window for Smart Downloader."""

from __future__ import annotations

import ctypes
import os
import queue
import sys
import threading
import time
import tkinter as tk
from collections.abc import Callable
from dataclasses import replace
from tkinter import filedialog, messagebox

import customtkinter as ctk

from smartdownloader import __version__
from smartdownloader.config import (
    APPEARANCE_OPTIONS,
    LANGUAGE_OPTIONS,
    QUALITY_OPTIONS,
    TRANSCRIPT_SOURCE_OPTIONS,
    WHISPER_MODEL_OPTIONS,
    SPEAKER_COUNT_MAX,
    SPEAKER_COUNT_MIN,
    Settings,
    _as_speaker_count,
    _as_speaker_names,
    remember_url_history,
    appearance_label,
    language_label,
    quality_label,
    theme_label,
    transcript_source_label,
    whisper_model_label,
)
from smartdownloader.meters import MeterColors, Speedometer
from smartdownloader.pace import PaceTracker, RunEstimate, status_text
from smartdownloader.themes import THEMES, apply_library_theme, theme_for
from smartdownloader.usage import read_usage
from smartdownloader.speech import local_transcription_status
from smartdownloader.audio import (
    AUDIO_FORMATS,
    AudioJob,
    audio_extension,
    audio_output_path,
    audio_qualities,
    default_audio_quality,
    format_time,
    folder_choice_label,
    list_video_folders,
    videos_in_folder,
    parse_time,
    probe_duration,
    run_audio_job,
    validate_clip,
)
from smartdownloader.convert import (
    MAX_RATE_CHOICES,
    CONVERT_PRESETS,
    KEEP_SOURCE_BITRATE,
    RETRO_TV,
    RETRO_TV_2,
    VIDEO_QUALITY_CHOICES,
    ConvertError,
    ConvertJob,
    clip_bounds,
    convert_sources,
    encode_from_labels,
    qmin_choices,
    retro_tv_output_path,
    run_convert_jobs,
)
from smartdownloader.downloader import download_job, ffmpeg_path, reprocess_files, tools_status
from smartdownloader.models import Progress, VideoResult
from smartdownloader.naming import (
    classify_url,
    is_youtube_url,
    safe_filename,
    shorten_path,
    split_urls,
)

DEFAULT_HINT = (
    "Download one video, or every video on a channel or playlist. "
    "Each video is saved with a plain-text transcript."
)


def _enable_dpi() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("smartdownloader.app")
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _style_titlebar(window: ctk.CTk, dark: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
        value = ctypes.c_int(1 if dark else 0)
        handles = [window.winfo_id()]
        parent = ctypes.windll.user32.GetParent(window.winfo_id())
        if parent:
            handles.append(parent)
        for handle in handles:
            for attribute in (20, 19):
                ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    handle,
                    attribute,
                    ctypes.byref(value),
                    ctypes.sizeof(value),
                )
    except Exception:
        pass


def _center(window: ctk.CTk | ctk.CTkToplevel, width: int, height: int) -> None:
    window.update_idletasks()
    screen_w = window.winfo_screenwidth()
    screen_h = window.winfo_screenheight()
    x = max(0, (screen_w - width) // 2)
    y = max(0, (screen_h - height) // 2)
    window.geometry(f"{width}x{height}+{x}+{y}")


class App(ctk.CTk):
    def __init__(self) -> None:
        _enable_dpi()
        settings = Settings.load()
        apply_library_theme(settings.theme, settings.appearance)
        super().__init__()
        self.settings = settings
        self._closing = False
        self._generation = 0
        self._generation_lock = threading.Lock()
        self._settings_dialog: SettingsDialog | None = None
        self.pending = 0
        self.active = False
        self._pulsing = False
        self._pulse_pos = 0.0
        self._pulse_token = 0
        self._meters_on = False
        self._meter_token = 0
        self._pace = PaceTracker()
        self._side_pace = PaceTracker()
        self._run_pace = RunEstimate()
        self._audio_probe_token = 0
        self._audio_source = ""
        self._audio_folder = ""
        self._audio_duration: float | None = None
        self._audio_times_touched = False
        self._audio_folder_custom = False
        self._convert_source = ""
        self._convert_probe_token = 0
        self._convert_duration: float | None = None
        self._convert_times_touched = False
        self._last_progress: Progress | None = None
        self._ffmpeg_status: tuple[str, bool] | None = None
        self._history_placeholder = True
        self._icon_image = None
        self.events: queue.Queue = queue.Queue()
        self.work_queue: queue.Queue = queue.Queue()

        self.title("Smart Downloader")
        self.minsize(1100, 720)
        _center(self, 1360, 860)
        self._apply_icon()
        self._build()
        self._prefill_url()
        self._prepare_folders()
        self._refresh_status()
        self._show_progress(
            Progress("Ready", "Idle", 0, "Paste a YouTube URL to begin.")
        )
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.after(200, self._poll)
        self.after(100, lambda: _style_titlebar(self, ctk.get_appearance_mode() == "Dark"))
        threading.Thread(target=self._worker, name="downloader", daemon=True).start()
        threading.Thread(target=self._load_ffmpeg, name="ffmpeg-check", daemon=True).start()
        self._focus_url()

    def destroy(self) -> None:
        if self._closing:
            return
        self._remember_url()
        self._closing = True
        self._bump()
        try:
            self.work_queue.put_nowait(None)
        except Exception:
            pass
        super().destroy()

    def _apply_icon(self) -> None:
        try:
            from PIL import Image, ImageDraw, ImageTk

            image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((2, 2, 62, 62), radius=14, fill=(31, 106, 165, 255))
            draw.rounded_rectangle((16, 18, 48, 46), radius=6, fill=(255, 255, 255, 255))
            draw.polygon([(27, 24), (27, 40), (44, 32)], fill=(31, 106, 165, 255))
            self._icon_image = ImageTk.PhotoImage(image)
            self.iconphoto(True, self._icon_image)
        except Exception:
            self._icon_image = None

    def _build(self) -> None:
        self._ui = theme_for(self.settings.theme)
        self.font_title = ctk.CTkFont(family=self._ui.font, size=22, weight="bold")
        self.font_heading = ctk.CTkFont(family=self._ui.font, size=16, weight="bold")
        self.font_body = ctk.CTkFont(family=self._ui.font, size=13)
        self.font_small = ctk.CTkFont(family=self._ui.font, size=12)
        self.font_mono = ctk.CTkFont(family="Consolas", size=12)

        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0, minsize=340)
        self.grid_rowconfigure(3, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=(16, 4))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(header, text="Smart Downloader", font=self.font_title, anchor="w").grid(
            row=0, column=0, sticky="w"
        )
        ctk.CTkLabel(
            header,
            text=f"YouTube videos and transcripts  ·  v{__version__}",
            font=self.font_small,
            text_color=self._ui.muted,
            anchor="w",
        ).grid(row=1, column=0, sticky="w")
        ctk.CTkButton(
            header, text="Settings", width=110, command=self._open_settings
        ).grid(row=0, column=1, rowspan=2, sticky="e")

        self.tabs = ctk.CTkTabview(self)
        self.tabs.grid(row=1, column=0, sticky="ew", padx=20, pady=(8, 0))
        download_tab = self.tabs.add("Download")
        reprocess_tab = self.tabs.add("Reprocess")
        audio_tab = self.tabs.add("Extract Audio")
        convert_tab = self.tabs.add("Convert")
        download_tab.grid_columnconfigure(0, weight=1)
        reprocess_tab.grid_columnconfigure(0, weight=1)
        audio_tab.grid_columnconfigure(0, weight=1)
        convert_tab.grid_columnconfigure(0, weight=1)

        url_card = ctk.CTkFrame(download_tab, corner_radius=self._ui.card_radius)
        url_card.grid(row=0, column=0, sticky="ew", padx=4, pady=(0, 4))
        url_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(url_card, text="YouTube URL", font=self.font_body, anchor="w").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(14, 4)
        )
        history = list(self.settings.url_history)
        self.url_entry = ctk.CTkComboBox(
            url_card,
            height=40,
            font=self.font_body,
            dropdown_font=self.font_small,
            values=history or [" "],
            command=self._on_url_picked,
        )
        self.url_entry.set(self.settings.last_url if history else "")
        if not history:
            self.url_entry.configure(values=[])
        self.url_entry.grid(row=1, column=0, sticky="ew", padx=(16, 8), pady=4)
        self.download_button = ctk.CTkButton(
            url_card,
            text="Download",
            width=130,
            height=40,
            font=ctk.CTkFont(family=self._ui.font, size=14, weight="bold"),
            command=self._on_download,
        )
        self.download_button.grid(row=1, column=1, sticky="e", padx=(0, 16), pady=4)

        controls = ctk.CTkFrame(url_card, fg_color="transparent")
        controls.grid(row=2, column=0, columnspan=2, sticky="ew", padx=16, pady=(8, 4))
        self.mode_button = ctk.CTkSegmentedButton(
            controls,
            values=["Single video", "Entire channel"],
            font=self.font_body,
            command=self._on_mode,
        )
        self.mode_button.set("Single video")
        self.mode_button.pack(side="left")
        self.queue_label = ctk.CTkLabel(
            controls, text="", font=self.font_small, text_color=self._ui.muted
        )
        self.queue_label.pack(side="left", padx=16)
        self.cancel_button = ctk.CTkButton(
            controls,
            text="Cancel",
            width=100,
            fg_color=self._ui.cancel,
            hover_color=self._ui.cancel_hover,
            command=self._on_cancel,
            state="disabled",
        )
        self.cancel_button.pack(side="right")

        self._channel_ready = False
        self.channel_options = ctk.CTkFrame(url_card, fg_color="transparent")
        self.channel_options.grid(row=3, column=0, columnspan=2, sticky="ew", padx=16, pady=(4, 0))
        order_row = ctk.CTkFrame(self.channel_options, fg_color="transparent")
        order_row.pack(fill="x")
        ctk.CTkLabel(order_row, text="Date", font=self.font_body).pack(side="left")
        self.channel_sort_button = ctk.CTkSegmentedButton(
            order_row,
            values=["Newest first", "Oldest first"],
            font=self.font_body,
            command=self._on_channel_sort,
        )
        self.channel_sort_button.set(
            "Oldest first" if self.settings.channel_sort == "asc" else "Newest first"
        )
        self.channel_sort_button.pack(side="left", padx=(8, 16))
        ctk.CTkLabel(order_row, text="At a time", font=self.font_body).pack(side="left")
        self.channel_batch_var = tk.StringVar(value=str(self.settings.channel_batch))
        batch_entry = ctk.CTkEntry(
            order_row,
            textvariable=self.channel_batch_var,
            width=70,
            font=self.font_body,
        )
        batch_entry.pack(side="left", padx=(8, 8))
        batch_entry.bind("<FocusOut>", lambda _event: self._remember_channel_run())
        batch_entry.bind("<Return>", lambda _event: self._remember_channel_run())
        ctk.CTkLabel(
            order_row,
            text="0 = all remaining",
            font=self.font_small,
            text_color=self._ui.muted,
        ).pack(side="left")
        ctk.CTkLabel(
            self.channel_options,
            text="Each run downloads this many videos that are not already in the video folder. "
            "The next run uses the saved list and continues with the next ones.",
            font=self.font_small,
            text_color=self._ui.muted,
            anchor="w",
            justify="left",
            wraplength=740,
        ).pack(fill="x", pady=(4, 0))
        self._sync_channel_options()
        self._channel_ready = True

        self.hint = ctk.CTkLabel(
            url_card,
            text=DEFAULT_HINT,
            font=self.font_small,
            text_color=self._ui.muted,
            anchor="w",
            justify="left",
            wraplength=740,
        )
        self.hint.grid(row=4, column=0, columnspan=2, sticky="ew", padx=16, pady=(4, 0))
        self.url_error = ctk.CTkLabel(
            url_card,
            text="",
            font=self.font_small,
            text_color=self._ui.error,
            anchor="w",
            height=18,
        )
        self.url_error.grid(row=5, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 10))
        self.url_entry.bind("<Return>", lambda _event: self._on_download())
        self.url_entry.bind("<KeyRelease>", self._on_url_changed)
        self.url_entry.bind("<<Paste>>", lambda _event: self.after(20, self._on_url_changed))
        self._build_reprocess(reprocess_tab)
        self._build_audio(audio_tab)
        self._build_convert(convert_tab)
        self._build_speakers()

        body = ctk.CTkFrame(self, corner_radius=self._ui.card_radius)
        body.grid(row=3, column=0, sticky="nsew", padx=20, pady=8)
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(2, weight=1)

        current = ctk.CTkFrame(body, fg_color="transparent")
        current.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 6))
        current.grid_columnconfigure(0, weight=1)
        self.current_title = ctk.CTkLabel(
            current,
            text="Ready",
            font=self.font_heading,
            anchor="w",
            justify="left",
            wraplength=760,
        )
        self.current_title.grid(row=0, column=0, sticky="w")
        self.phase_label = ctk.CTkLabel(
            current, text="Idle", font=self.font_body, anchor="e"
        )
        self.phase_label.grid(row=0, column=1, sticky="e", padx=(12, 0))
        self.progress = ctk.CTkProgressBar(current, height=14)
        self.progress.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(10, 4))
        self.progress.set(0)
        self.detail_label = ctk.CTkLabel(
            current,
            text="",
            font=self.font_small,
            text_color=self._ui.muted,
            anchor="w",
        )
        self.detail_label.grid(row=2, column=0, columnspan=2, sticky="w")
        self.meters = ctk.CTkFrame(current, fg_color="transparent")
        self.meters.grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
        meter_colors = self._meter_colors()
        self.cpu_meter = Speedometer(self.meters, "CPU", meter_colors, self.font_small)
        self.gpu_meter = Speedometer(self.meters, "GPU", meter_colors, self.font_small)
        self.cpu_meter.pack(side="left", padx=(0, 12))
        self.gpu_meter.pack(side="left")
        self.pace_label = ctk.CTkLabel(
            self.meters,
            text="Estimating the finish time",
            font=self.font_small,
            text_color=self._ui.muted,
            anchor="w",
            justify="left",
            wraplength=460,
        )
        self.pace_label.pack(side="left", padx=(18, 0), anchor="n")
        self.meters.grid_remove()

        history_head = ctk.CTkFrame(body, fg_color="transparent")
        history_head.grid(row=1, column=0, sticky="ew", padx=16, pady=(8, 0))
        ctk.CTkLabel(history_head, text="Results", font=self.font_body, anchor="w").pack(
            side="left"
        )
        ctk.CTkButton(
            history_head,
            text="Clear",
            width=70,
            height=26,
            fg_color="transparent",
            border_width=1,
            command=self._clear_history,
        ).pack(side="right")

        self.history = ctk.CTkTextbox(body, font=self.font_mono, wrap="word", activate_scrollbars=True)
        self.history.grid(row=2, column=0, sticky="nsew", padx=16, pady=(4, 14))
        self._prepare_textbox(self.history)
        self._append_text(self.history, "Finished videos will be listed here.", "muted")

        status = ctk.CTkFrame(self, fg_color="transparent")
        status.grid(row=4, column=0, sticky="ew", padx=20, pady=(0, 14))
        status.grid_columnconfigure(0, weight=1)
        self.dest_label = ctk.CTkLabel(
            status, text="", font=self.font_small, anchor="w", text_color=self._ui.muted
        )
        self.dest_label.grid(row=0, column=0, sticky="w")
        self.ffmpeg_label = ctk.CTkLabel(
            status, text="Checking tools…", font=self.font_small, anchor="e"
        )
        self.ffmpeg_label.grid(row=0, column=1, sticky="e", padx=(12, 0))
        buttons = ctk.CTkFrame(status, fg_color="transparent")
        buttons.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ctk.CTkButton(
            buttons, text="Open video folder", width=150, command=self._open_video_dir
        ).pack(side="left")
        ctk.CTkButton(
            buttons,
            text="Open transcript folder",
            width=170,
            command=self._open_transcript_dir,
        ).pack(side="left", padx=8)

        log_card = ctk.CTkFrame(self, corner_radius=self._ui.card_radius)
        log_card.grid(row=0, column=1, rowspan=5, sticky="nsew", padx=(0, 20), pady=(16, 14))
        log_card.grid_columnconfigure(0, weight=1)
        log_card.grid_rowconfigure(1, weight=1)
        log_head = ctk.CTkFrame(log_card, fg_color="transparent")
        log_head.grid(row=0, column=0, sticky="ew", padx=16, pady=(10, 0))
        ctk.CTkLabel(log_head, text="Log", font=self.font_body, anchor="w").pack(side="left")
        ctk.CTkButton(
            log_head,
            text="Clear",
            width=70,
            height=26,
            fg_color="transparent",
            border_width=1,
            command=self._clear_log,
        ).pack(side="right")
        self.log = ctk.CTkTextbox(log_card, height=100, font=self.font_mono, wrap="word")
        self.log.grid(row=1, column=0, sticky="nsew", padx=16, pady=(4, 12))
        self._prepare_textbox(self.log)
        self._append_text(self.log, "Ready.", "muted")

    def _build_speakers(self) -> None:
        self._speaker_ready = False
        self._rebuilding_speakers = False
        self._speaker_name_vars = []
        self.speaker_bar = ctk.CTkFrame(self, corner_radius=self._ui.card_radius)
        self.speaker_bar.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 0))
        self.speaker_bar.grid_columnconfigure(0, weight=1)

        top = ctk.CTkFrame(self.speaker_bar, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=16, pady=(10, 4))
        self.speakers_var = tk.IntVar(value=1 if self.settings.detect_speakers else 0)
        ctk.CTkSwitch(
            top,
            text="Detect multiple speakers",
            variable=self.speakers_var,
            font=self.font_body,
            command=self._on_speakers_toggle,
        ).pack(side="left")
        ctk.CTkLabel(top, text="Number", font=self.font_body).pack(side="left", padx=(16, 0))
        self.speaker_count_var = tk.StringVar(value=str(self.settings.speaker_count))
        ctk.CTkOptionMenu(
            top,
            values=[str(number) for number in range(SPEAKER_COUNT_MIN, SPEAKER_COUNT_MAX + 1)],
            variable=self.speaker_count_var,
            width=70,
            font=self.font_body,
            command=self._on_speaker_count,
        ).pack(side="left", padx=(8, 0))

        self.speaker_names_frame = ctk.CTkFrame(self.speaker_bar, fg_color="transparent")
        self.speaker_names_frame.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 2))
        self.speaker_names_frame.grid_columnconfigure(1, weight=1)
        self.speaker_names_frame.grid_columnconfigure(3, weight=1)
        ctk.CTkLabel(
            self.speaker_bar,
            text="Type a name for each speaker. Speaker 1 is the first person who talks, "
            "and Speaker 2 is the next new voice. A blank name stays Speaker 1, Speaker 2, and so on.",
            font=self.font_small,
            text_color=self._ui.muted,
            wraplength=740,
            justify="left",
            anchor="w",
        ).grid(row=2, column=0, sticky="ew", padx=16, pady=(2, 10))
        self._rebuild_speaker_rows(list(self.settings.speaker_names))
        self._speaker_ready = True

    def _build_reprocess(self, parent: ctk.CTkFrame) -> None:
        card = ctk.CTkFrame(parent, corner_radius=self._ui.card_radius)
        card.grid(row=0, column=0, sticky="ew", padx=4, pady=(0, 4))
        card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            card,
            text="Already downloaded videos",
            font=self.font_body,
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=16, pady=(14, 2))
        ctk.CTkLabel(
            card,
            text="Rewrite the transcript from a video that is already saved. "
            "The video is not downloaded again. An existing transcript is replaced "
            "only after the new one is ready.",
            font=self.font_small,
            text_color=self._ui.muted,
            wraplength=740,
            justify="left",
            anchor="w",
        ).grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 6))

        actions = ctk.CTkFrame(card, fg_color="transparent")
        actions.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 6))
        ctk.CTkButton(
            actions, text="Add videos", width=120, command=self._add_reprocess_files
        ).pack(side="left")
        ctk.CTkButton(
            actions,
            text="Clear",
            width=80,
            fg_color="transparent",
            border_width=1,
            command=self._clear_reprocess_files,
        ).pack(side="left", padx=8)
        self.reprocess_button = ctk.CTkButton(
            actions,
            text="Reprocess",
            width=130,
            font=ctk.CTkFont(family=self._ui.font, size=14, weight="bold"),
            command=self._on_reprocess,
        )
        self.reprocess_button.pack(side="right")

        if not hasattr(self, "_reprocess_paths"):
            self._reprocess_paths = []
        self.reprocess_list = ctk.CTkTextbox(card, height=88, font=self.font_mono, wrap="none")
        self.reprocess_list.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 6))
        self._prepare_textbox(self.reprocess_list)
        self._refresh_reprocess_list()

        ctk.CTkLabel(
            card,
            text="Speaker names are in the Speakers section under the tabs. "
            "They are used here and when a new download is transcribed on this computer.",
            font=self.font_small,
            text_color=self._ui.muted,
            wraplength=740,
            justify="left",
            anchor="w",
        ).grid(row=4, column=0, sticky="ew", padx=16, pady=(0, 4))
        self.reprocess_error = ctk.CTkLabel(
            card,
            text="",
            font=self.font_small,
            text_color=self._ui.error,
            anchor="w",
            height=18,
        )
        self.reprocess_error.grid(row=5, column=0, sticky="ew", padx=16, pady=(0, 10))

    def _build_audio(self, parent: ctk.CTkFrame) -> None:
        self._audio_ready = False
        self._audio_by_label: dict[str, str] = {}
        self._audio_folders: dict[str, str] = {}
        card = ctk.CTkFrame(parent, corner_radius=self._ui.card_radius)
        card.grid(row=0, column=0, sticky="ew", padx=4, pady=(0, 4))
        card.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(card, text="Downloaded video", font=self.font_body, anchor="w").grid(
            row=0, column=0, columnspan=4, sticky="w", padx=16, pady=(14, 2)
        )
        ctk.CTkLabel(
            card,
            text="Choose a folder, then a video in that folder. "
            "Start and stop begin as the whole video. "
            "Set the name, file type, and quality for the audio file.",
            font=self.font_small,
            text_color=self._ui.muted,
            wraplength=740,
            justify="left",
            anchor="w",
        ).grid(row=1, column=0, columnspan=4, sticky="ew", padx=16, pady=(0, 6))

        ctk.CTkLabel(card, text="Folder", font=self.font_body).grid(
            row=2, column=0, sticky="w", padx=(16, 0), pady=4
        )
        self.audio_source_folder = ctk.CTkComboBox(
            card,
            height=36,
            font=self.font_body,
            dropdown_font=self.font_small,
            values=[" "],
            command=self._on_audio_folder_picked,
        )
        self.audio_source_folder.set("")
        self.audio_source_folder.grid(row=2, column=1, columnspan=2, sticky="ew", padx=(8, 8), pady=4)
        ctk.CTkButton(card, text="Refresh", width=90, command=self._refresh_audio_choices).grid(
            row=2, column=3, sticky="e", padx=(0, 16), pady=4
        )

        ctk.CTkLabel(card, text="File", font=self.font_body).grid(
            row=3, column=0, sticky="w", padx=(16, 0), pady=4
        )
        self.audio_file = ctk.CTkComboBox(
            card,
            height=36,
            font=self.font_body,
            dropdown_font=self.font_small,
            values=[" "],
            command=self._on_audio_picked,
        )
        self.audio_file.set("")
        self.audio_file.grid(row=3, column=1, columnspan=3, sticky="ew", padx=(8, 16), pady=4)

        ctk.CTkLabel(card, text="Start", font=self.font_body).grid(
            row=4, column=0, sticky="w", padx=(16, 0), pady=4
        )
        self.audio_start_var = tk.StringVar(value="0:00")
        start_entry = ctk.CTkEntry(
            card, textvariable=self.audio_start_var, width=110, font=self.font_body, placeholder_text="0:00"
        )
        start_entry.grid(row=4, column=1, sticky="w", padx=(8, 12), pady=4)
        start_entry.bind("<KeyRelease>", self._on_audio_time_edited)
        ctk.CTkLabel(card, text="Stop", font=self.font_body).grid(row=4, column=2, sticky="e", padx=(0, 8))
        stop_row = ctk.CTkFrame(card, fg_color="transparent")
        stop_row.grid(row=4, column=3, sticky="ew", padx=(0, 16), pady=4)
        self.audio_stop_var = tk.StringVar(value="")
        stop_entry = ctk.CTkEntry(
            stop_row, textvariable=self.audio_stop_var, width=110, font=self.font_body, placeholder_text="end"
        )
        stop_entry.pack(side="left")
        stop_entry.bind("<KeyRelease>", self._on_audio_time_edited)
        self.audio_length = ctk.CTkLabel(
            stop_row, text="", font=self.font_small, text_color=self._ui.muted, anchor="w"
        )
        self.audio_length.pack(side="left", padx=(12, 0))

        ctk.CTkLabel(card, text="Name", font=self.font_body).grid(
            row=5, column=0, sticky="w", padx=(16, 0), pady=4
        )
        self.audio_name_var = tk.StringVar(value="")
        ctk.CTkEntry(card, textvariable=self.audio_name_var, font=self.font_body).grid(
            row=5, column=1, columnspan=3, sticky="ew", padx=(8, 16), pady=4
        )

        ctk.CTkLabel(card, text="Type", font=self.font_body).grid(
            row=6, column=0, sticky="w", padx=(16, 0), pady=4
        )
        self.audio_type_var = tk.StringVar(value="MP3")
        ctk.CTkOptionMenu(
            card,
            values=list(AUDIO_FORMATS),
            variable=self.audio_type_var,
            width=110,
            font=self.font_body,
            command=self._on_audio_type,
        ).grid(row=6, column=1, sticky="w", padx=(8, 12), pady=4)
        ctk.CTkLabel(card, text="Quality", font=self.font_body).grid(row=6, column=2, sticky="e", padx=(0, 8))
        self.audio_quality_var = tk.StringVar(value=default_audio_quality("MP3"))
        self.audio_quality = ctk.CTkOptionMenu(
            card,
            values=list(audio_qualities("MP3")),
            variable=self.audio_quality_var,
            width=150,
            font=self.font_body,
        )
        self.audio_quality.grid(row=6, column=3, sticky="w", padx=(0, 16), pady=4)

        ctk.CTkLabel(card, text="Save in", font=self.font_body).grid(
            row=7, column=0, sticky="w", padx=(16, 0), pady=4
        )
        self.audio_folder_var = tk.StringVar(value="")
        folder_entry = ctk.CTkEntry(card, textvariable=self.audio_folder_var, font=self.font_body)
        folder_entry.grid(row=7, column=1, columnspan=2, sticky="ew", padx=(8, 8), pady=4)
        folder_entry.bind("<KeyRelease>", self._on_audio_folder_edited)
        folder_entry.bind("<FocusOut>", self._on_audio_folder_edited)
        ctk.CTkButton(card, text="Browse", width=90, command=self._browse_audio_folder).grid(
            row=7, column=3, sticky="e", padx=(0, 16), pady=4
        )

        actions = ctk.CTkFrame(card, fg_color="transparent")
        actions.grid(row=8, column=0, columnspan=4, sticky="ew", padx=16, pady=(4, 4))
        self.audio_extract_button = ctk.CTkButton(
            actions,
            text="Extract",
            width=130,
            font=ctk.CTkFont(family=self._ui.font, size=14, weight="bold"),
            command=self._on_extract,
        )
        self.audio_extract_button.pack(side="right")
        self.audio_error = ctk.CTkLabel(
            card,
            text="",
            font=self.font_small,
            text_color=self._ui.error,
            anchor="w",
            height=18,
        )
        self.audio_error.grid(row=9, column=0, columnspan=4, sticky="ew", padx=16, pady=(0, 10))
        self._refresh_audio_choices()
        self._audio_ready = True

    def _refresh_audio_choices(self) -> None:
        if not hasattr(self, "audio_source_folder"):
            return
        keep_file = self._audio_source
        keep_folder = os.path.dirname(keep_file) if keep_file else self._audio_folder
        root = self.settings.video_dir
        labels, ordered = self._unique_choice_labels(
            (folder_choice_label(folder, root), folder) for folder in list_video_folders(root)
        )
        self._audio_folders = labels
        self._set_combo_values(self.audio_source_folder, ordered)
        chosen = ""
        for label, folder in labels.items():
            if keep_folder and os.path.normcase(folder) == os.path.normcase(keep_folder):
                chosen = label
                break
        if chosen:
            self.audio_source_folder.set(chosen)
            self._audio_folder = labels[chosen]
            self._fill_audio_files(labels[chosen], keep_file)
        else:
            self._audio_folder = ""
            if ordered:
                self.audio_source_folder.set("")
            self._fill_audio_files("", "")

    def _fill_audio_files(self, folder: str, keep_file: str) -> None:
        paths = videos_in_folder(folder) if folder else []
        labels, ordered = self._unique_choice_labels(
            (os.path.basename(path), path) for path in paths
        )
        self._audio_by_label = labels
        self._set_combo_values(self.audio_file, ordered)
        if not keep_file:
            if ordered:
                self.audio_file.set("")
            return
        self._select_audio_label(keep_file)
        if not any(
            os.path.normcase(candidate) == os.path.normcase(keep_file) for candidate in labels.values()
        ):
            self._audio_source = ""

    def _on_audio_folder_picked(self, label: str) -> None:
        folder = self._audio_folders.get(label, "")
        if not folder:
            return
        if os.path.normcase(folder) == os.path.normcase(self._audio_folder) and self._audio_by_label:
            return
        self._audio_folder = folder
        self._audio_source = ""
        self._audio_duration = None
        self._audio_times_touched = False
        self.audio_start_var.set("0:00")
        self.audio_stop_var.set("")
        self.audio_name_var.set("")
        self.audio_length.configure(text="")
        self.audio_error.configure(text="")
        self._fill_audio_files(folder, "")

    def _unique_choice_labels(self, pairs) -> tuple[dict[str, str], list[str]]:
        labels: dict[str, str] = {}
        ordered: list[str] = []
        for label, value in pairs:
            unique = label
            number = 2
            while unique in labels:
                unique = f"{label} ({number})"
                number += 1
            labels[unique] = value
            ordered.append(unique)
        return labels, ordered

    def _set_combo_values(self, combo: ctk.CTkComboBox, ordered: list[str]) -> None:
        if ordered:
            combo.configure(values=ordered)
            return
        combo.configure(values=[" "])
        combo.set("")
        combo.configure(values=[])

    def _select_audio_label(self, path: str) -> None:
        for label, candidate in self._audio_by_label.items():
            if os.path.normcase(candidate) == os.path.normcase(path):
                self.audio_file.set(label)
                return
        self.audio_file.set("")

    def _on_audio_picked(self, label: str) -> None:
        path = self._audio_by_label.get(label, "")
        if not path:
            return
        previous_folder = os.path.dirname(self._audio_source) if self._audio_source else ""
        self._audio_source = path
        self._audio_duration = None
        self._audio_times_touched = False
        self.audio_start_var.set("0:00")
        self.audio_stop_var.set("")
        self.audio_name_var.set(os.path.splitext(os.path.basename(path))[0])
        if not self._audio_folder_custom or os.path.normcase(self.audio_folder_var.get()) == os.path.normcase(previous_folder):
            self._audio_folder_custom = False
            self.audio_folder_var.set(os.path.dirname(path))
        self.audio_length.configure(text="Reading the length…")
        self.audio_error.configure(text="")
        self._audio_probe_token += 1
        self._probe_audio_length(path, self._audio_probe_token)

    def _on_audio_time_edited(self, _event: object = None) -> None:
        self._audio_times_touched = True

    def _on_audio_type(self, _value: str | None = None) -> None:
        if not getattr(self, "_audio_ready", False) or not hasattr(self, "audio_quality"):
            return
        choices = list(audio_qualities(self.audio_type_var.get()))
        self.audio_quality.configure(values=choices)
        if self.audio_quality_var.get() not in choices:
            self.audio_quality_var.set(default_audio_quality(self.audio_type_var.get()))

    def _on_audio_folder_edited(self, _event: object = None) -> None:
        source_dir = os.path.dirname(self._audio_source) if self._audio_source else ""
        typed = self.audio_folder_var.get().strip()
        self._audio_folder_custom = os.path.normcase(typed) != os.path.normcase(source_dir)

    def _browse_audio_folder(self) -> None:
        initial = self.audio_folder_var.get().strip() or self.settings.video_dir
        if not os.path.isdir(initial):
            initial = os.path.expanduser("~")
        chosen = filedialog.askdirectory(parent=self, initialdir=initial, title="Audio folder")
        if not chosen:
            return
        self.audio_folder_var.set(chosen)
        self._audio_folder_custom = True

    def _probe_audio_length(self, path: str, token: int) -> None:
        ffmpeg = ffmpeg_path()

        def run() -> None:
            seconds: float | None = None
            error = ""
            if not ffmpeg:
                error = "FFmpeg is required to read the length of the video."
            else:
                try:
                    seconds = probe_duration(path, ffmpeg)
                except Exception as exc:
                    error = str(exc)
            if not self._closing:
                self.events.put(("audio_info", (token, path, seconds, error)))

        threading.Thread(target=run, name="audio-probe", daemon=True).start()

    def _apply_audio_info(self, payload: object) -> None:
        if not isinstance(payload, tuple) or len(payload) != 4 or not hasattr(self, "audio_length"):
            return
        token, path, seconds, error = payload
        if token != self._audio_probe_token or os.path.normcase(str(path)) != os.path.normcase(self._audio_source):
            return
        if not isinstance(seconds, (int, float)) or seconds <= 0:
            self._audio_duration = None
            self.audio_length.configure(text="Length unavailable")
            if error:
                self.audio_error.configure(text=str(error))
            return
        self._audio_duration = float(seconds)
        self.audio_length.configure(text=f"Length {format_time(float(seconds))}")
        if not self._audio_times_touched:
            self.audio_start_var.set("0:00")
            self.audio_stop_var.set(format_time(float(seconds)))

    def _restore_audio(self, snapshot: dict[str, object]) -> None:
        if not hasattr(self, "audio_file"):
            return
        self._audio_ready = False
        file_type = str(snapshot.get("audio_type") or "MP3")
        if file_type not in AUDIO_FORMATS:
            file_type = "MP3"
        self.audio_type_var.set(file_type)
        choices = list(audio_qualities(file_type))
        self.audio_quality.configure(values=choices)
        quality = str(snapshot.get("audio_quality") or "")
        self.audio_quality_var.set(quality if quality in choices else default_audio_quality(file_type))
        self._audio_folder_custom = bool(snapshot.get("audio_folder_custom"))
        folder = snapshot.get("audio_folder")
        if isinstance(folder, str):
            self.audio_folder_var.set(folder)
        name = snapshot.get("audio_name")
        if isinstance(name, str):
            self.audio_name_var.set(name)
        self._audio_times_touched = bool(snapshot.get("audio_times_touched"))
        start = snapshot.get("audio_start")
        stop = snapshot.get("audio_stop")
        if isinstance(start, str):
            self.audio_start_var.set(start)
        if isinstance(stop, str):
            self.audio_stop_var.set(stop)
        duration = snapshot.get("audio_duration")
        self._audio_duration = float(duration) if isinstance(duration, (int, float)) and duration > 0 else None
        if self._audio_duration:
            self.audio_length.configure(text=f"Length {format_time(self._audio_duration)}")
        path = str(snapshot.get("audio_path") or "")
        self._audio_source = path
        self._refresh_audio_choices()
        if self._audio_source and os.path.isfile(self._audio_source):
            self._audio_probe_token += 1
            self._probe_audio_length(self._audio_source, self._audio_probe_token)
        self._audio_ready = True

    def _build_convert(self, parent: ctk.CTkFrame) -> None:
        card = ctk.CTkFrame(parent, corner_radius=self._ui.card_radius)
        card.grid(row=0, column=0, sticky="ew", padx=4, pady=(0, 4))
        card.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(card, text="Video", font=self.font_body, anchor="w").grid(
            row=0, column=0, columnspan=4, sticky="w", padx=16, pady=(14, 2)
        )
        ctk.CTkLabel(
            card,
            text="Choose a video, or a folder of videos, and a folder for the MPEG-2 files. "
            "Set a start and end to convert one part of each video, such as a one-minute segment. "
            "A blank end uses the end of the video. "
            "The preset writes a 720×480 program stream there, with the preset name in the file. "
            "Videos saved directly in the source folder are converted, and converted files already "
            "there are kept. "
            "Retro_TV keeps a 16:9 picture in the frame. RetroTV_2 writes 720×480 "
            "square pixels, with black bars above and below a wider picture and on the "
            "sides of a taller picture. The image is not stretched.",
            font=self.font_small,
            text_color=self._ui.muted,
            wraplength=740,
            justify="left",
            anchor="w",
        ).grid(row=1, column=0, columnspan=4, sticky="ew", padx=16, pady=(0, 6))

        ctk.CTkLabel(card, text="Source", font=self.font_body).grid(
            row=2, column=0, sticky="w", padx=(16, 0), pady=4
        )
        self.convert_video_var = tk.StringVar(value=self._convert_source)
        video_entry = ctk.CTkEntry(card, textvariable=self.convert_video_var, font=self.font_body)
        video_entry.grid(row=2, column=1, columnspan=2, sticky="ew", padx=(8, 8), pady=4)
        video_entry.bind("<FocusOut>", self._on_convert_video_edited)
        video_entry.bind("<Return>", self._on_convert_video_edited)
        picks = ctk.CTkFrame(card, fg_color="transparent")
        picks.grid(row=2, column=3, sticky="e", padx=(0, 16), pady=4)
        ctk.CTkButton(picks, text="Video", width=80, command=self._browse_convert_video).pack(side="left")
        ctk.CTkButton(picks, text="Folder", width=80, command=self._browse_convert_folder).pack(
            side="left", padx=(8, 0)
        )

        ctk.CTkLabel(card, text="Start", font=self.font_body).grid(
            row=3, column=0, sticky="w", padx=(16, 0), pady=4
        )
        self.convert_start_var = tk.StringVar(value="0:00")
        start_entry = ctk.CTkEntry(
            card, textvariable=self.convert_start_var, width=110, font=self.font_body, placeholder_text="0:00"
        )
        start_entry.grid(row=3, column=1, sticky="w", padx=(8, 12), pady=4)
        start_entry.bind("<KeyRelease>", self._on_convert_time_edited)
        ctk.CTkLabel(card, text="End", font=self.font_body).grid(row=3, column=2, sticky="e", padx=(0, 8))
        end_row = ctk.CTkFrame(card, fg_color="transparent")
        end_row.grid(row=3, column=3, sticky="ew", padx=(0, 16), pady=4)
        self.convert_end_var = tk.StringVar(value="")
        end_entry = ctk.CTkEntry(
            end_row, textvariable=self.convert_end_var, width=110, font=self.font_body, placeholder_text="end"
        )
        end_entry.pack(side="left")
        end_entry.bind("<KeyRelease>", self._on_convert_time_edited)
        self.convert_length = ctk.CTkLabel(
            end_row,
            text="",
            font=self.font_small,
            text_color=self._ui.muted,
            anchor="w",
        )
        self.convert_length.pack(side="left", padx=(12, 0))

        ctk.CTkLabel(card, text="Preset", font=self.font_body).grid(
            row=4, column=0, sticky="w", padx=(16, 0), pady=4
        )
        self.convert_preset_var = tk.StringVar(value=RETRO_TV)
        ctk.CTkOptionMenu(
            card,
            values=list(CONVERT_PRESETS),
            variable=self.convert_preset_var,
            width=180,
            font=self.font_body,
            command=self._on_convert_preset,
        ).grid(row=4, column=1, sticky="w", padx=(8, 12), pady=4)
        self.convert_preset_hint = ctk.CTkLabel(
            card,
            text=self._preset_blurb(RETRO_TV),
            font=self.font_small,
            text_color=self._ui.muted,
            anchor="w",
            justify="left",
            wraplength=460,
        )
        self.convert_preset_hint.grid(row=4, column=2, columnspan=2, sticky="w", padx=(0, 16), pady=4)

        ctk.CTkLabel(card, text="Quality", font=self.font_body).grid(
            row=5, column=0, sticky="w", padx=(16, 0), pady=4
        )
        self.convert_quality_var = tk.StringVar(value=KEEP_SOURCE_BITRATE)
        self.convert_quality = ctk.CTkOptionMenu(
            card,
            values=[KEEP_SOURCE_BITRATE, *[str(value) for value in VIDEO_QUALITY_CHOICES]],
            variable=self.convert_quality_var,
            width=320,
            font=self.font_body,
            command=self._on_convert_quality,
        )
        self.convert_quality.grid(row=5, column=1, sticky="w", padx=(8, 12), pady=4)
        ctk.CTkLabel(card, text="Smallest q", font=self.font_body).grid(
            row=5, column=2, sticky="w", padx=(8, 0), pady=4
        )
        self.convert_qmin_var = tk.StringVar(value="2")
        self.convert_qmin = ctk.CTkOptionMenu(
            card,
            values=[str(value) for value in qmin_choices(VIDEO_QUALITY_CHOICES[0])],
            variable=self.convert_qmin_var,
            width=120,
            font=self.font_body,
        )
        self.convert_qmin.grid(row=5, column=3, sticky="w", padx=(8, 16), pady=4)

        ctk.CTkLabel(card, text="Max rate", font=self.font_body).grid(
            row=6, column=0, sticky="w", padx=(16, 0), pady=4
        )
        self.convert_max_rate_var = tk.StringVar(value=MAX_RATE_CHOICES[0][0])
        self.convert_max_rate = ctk.CTkOptionMenu(
            card,
            values=[label for label, _value in MAX_RATE_CHOICES],
            variable=self.convert_max_rate_var,
            width=140,
            font=self.font_body,
        )
        self.convert_max_rate.grid(row=6, column=1, sticky="w", padx=(8, 12), pady=4)
        ctk.CTkLabel(card, text="Audio", font=self.font_body).grid(
            row=6, column=2, sticky="w", padx=(8, 0), pady=4
        )
        ctk.CTkLabel(
            card,
            text="MP2, 48 kHz, stereo, 192 kb/s",
            font=self.font_body,
            anchor="w",
        ).grid(row=6, column=3, sticky="w", padx=(8, 16), pady=4)
        ctk.CTkLabel(
            card,
            text="Keep the same quality / bitrate matches the source video rate. "
            "Audio is always MP2, 48 kHz, stereo, 192 kb/s. "
            "A higher quality number, a higher smallest q, and a lower max rate make a smaller file.",
            font=self.font_small,
            text_color=self._ui.muted,
            anchor="w",
            justify="left",
            wraplength=740,
        ).grid(row=7, column=0, columnspan=4, sticky="ew", padx=16, pady=(0, 2))

        ctk.CTkLabel(card, text="Output folder", font=self.font_body).grid(
            row=8, column=0, sticky="w", padx=(16, 0), pady=4
        )
        self.convert_output_dir_var = tk.StringVar(value=self.settings.convert_output_dir)
        output_entry = ctk.CTkEntry(card, textvariable=self.convert_output_dir_var, font=self.font_body)
        output_entry.grid(row=8, column=1, columnspan=2, sticky="ew", padx=(8, 8), pady=4)
        output_entry.bind("<FocusOut>", self._on_convert_output_dir_edited)
        output_entry.bind("<Return>", self._on_convert_output_dir_edited)
        ctk.CTkButton(card, text="Browse", width=90, command=self._browse_convert_output).grid(
            row=8, column=3, sticky="w", padx=(0, 16), pady=4
        )

        ctk.CTkLabel(card, text="Output", font=self.font_body).grid(
            row=9, column=0, sticky="nw", padx=(16, 0), pady=4
        )
        self.convert_output = ctk.CTkLabel(
            card,
            text="",
            font=self.font_small,
            text_color=self._ui.muted,
            anchor="w",
            justify="left",
            wraplength=620,
        )
        self.convert_output.grid(row=9, column=1, columnspan=3, sticky="ew", padx=(8, 16), pady=4)

        actions = ctk.CTkFrame(card, fg_color="transparent")
        actions.grid(row=10, column=0, columnspan=4, sticky="ew", padx=16, pady=(4, 4))
        self.convert_button = ctk.CTkButton(
            actions,
            text="Convert",
            width=130,
            font=ctk.CTkFont(family=self._ui.font, size=14, weight="bold"),
            command=self._on_convert,
        )
        self.convert_button.pack(side="right")
        self.convert_error = ctk.CTkLabel(
            card,
            text="",
            font=self.font_small,
            text_color=self._ui.error,
            anchor="w",
            height=18,
        )
        self.convert_error.grid(row=11, column=0, columnspan=4, sticky="ew", padx=16, pady=(0, 10))
        self._apply_quality_mode(KEEP_SOURCE_BITRATE)
        self._show_convert_output(self._convert_source)

    def _convert_output_folder(self) -> str:
        if not hasattr(self, "convert_output_dir_var"):
            return ""
        raw = self.convert_output_dir_var.get().strip()
        if not raw:
            return ""
        return os.path.abspath(os.path.expanduser(raw))

    def _commit_convert_output_dir(self) -> str:
        folder = self._convert_output_folder()
        if folder != self.settings.convert_output_dir:
            self.settings.convert_output_dir = folder
            try:
                self.settings.save()
            except OSError as exc:
                if hasattr(self, "convert_error"):
                    self.convert_error.configure(text=f"Could not remember that folder: {exc}")
        return folder

    def _on_convert_output_dir_edited(self, _event: object = None) -> None:
        self._commit_convert_output_dir()
        if hasattr(self, "convert_video_var"):
            self._show_convert_output(self.convert_video_var.get().strip())

    def _browse_convert_output(self) -> None:
        current = self._convert_output_folder()
        source = self.convert_video_var.get().strip() if hasattr(self, "convert_video_var") else ""
        if current and os.path.isdir(current):
            initial = current
        elif os.path.isdir(source):
            initial = source
        elif source:
            initial = os.path.dirname(source)
        else:
            initial = self.settings.video_dir
        if not os.path.isdir(initial):
            initial = os.path.expanduser("~")
        chosen = filedialog.askdirectory(parent=self, initialdir=initial, title="Folder for converted videos")
        if not chosen:
            return
        self.convert_output_dir_var.set(os.path.abspath(chosen))
        self._commit_convert_output_dir()
        if hasattr(self, "convert_video_var"):
            self._show_convert_output(self.convert_video_var.get().strip())

    def _require_convert_output_folder(self) -> str | None:
        folder = self._convert_output_folder()
        if not folder or os.path.isfile(folder):
            self.convert_error.configure(text="Choose a folder for the converted videos.")
            return None
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as exc:
            self.convert_error.configure(text=f"Could not use that folder: {exc}")
            return None
        if not os.path.isdir(folder):
            self.convert_error.configure(text="Choose a folder for the converted videos.")
            return None
        self._commit_convert_output_dir()
        return folder

    def _show_convert_output(self, path: str) -> None:
        if not hasattr(self, "convert_output"):
            return
        folder = self._convert_output_folder()
        if path and os.path.isdir(path):
            sources, kept = convert_sources(path)
            count = len(sources)
            if count == 0 and kept:
                text = "The videos in this folder are already converted."
            elif count == 0:
                text = "That folder has no videos to convert."
            else:
                noun = "video" if count == 1 else "videos"
                if folder:
                    place = (
                        f"The MPEG-2 file is saved in {folder}."
                        if count == 1
                        else f"Each MPEG-2 file is saved in {folder}."
                    )
                else:
                    place = "Choose a folder for the converted videos."
                text = f"{count} {noun}. {place}"
                if kept == 1:
                    text += " 1 converted file is kept."
                elif kept:
                    text += f" {kept} converted files are kept."
            self.convert_output.configure(text=text)
            return
        if path and os.path.isfile(path):
            preset = self.convert_preset_var.get() if hasattr(self, "convert_preset_var") else RETRO_TV
            if not folder:
                self.convert_output.configure(text="Choose a folder for the converted video.")
                return
            self.convert_output.configure(text=retro_tv_output_path(path, preset, folder))
            return
        if folder:
            self.convert_output.configure(text=f"Converted videos are saved in {folder}.")
            return
        self.convert_output.configure(text="Choose a folder for the converted videos.")

    def _apply_convert_source(self, path: str) -> None:
        changed = os.path.normcase(path) != os.path.normcase(self._convert_source)
        self._convert_source = path
        if hasattr(self, "convert_video_var"):
            self.convert_video_var.set(path)
        self._show_convert_output(path)
        if hasattr(self, "convert_error"):
            self.convert_error.configure(text="")
        if not changed or not hasattr(self, "convert_start_var"):
            return
        self._convert_times_touched = False
        self._convert_duration = None
        self.convert_start_var.set("0:00")
        self.convert_end_var.set("")
        if path and os.path.isdir(path):
            self.convert_length.configure(text="These times apply to each video.")
            return
        if path and os.path.isfile(path):
            self.convert_length.configure(text="Reading the length…")
            self._convert_probe_token += 1
            self._probe_convert_length(path, self._convert_probe_token)
            return
        self.convert_length.configure(text="")

    def _on_convert_time_edited(self, _event: object = None) -> None:
        self._convert_times_touched = True

    def _probe_convert_length(self, path: str, token: int) -> None:
        ffmpeg = ffmpeg_path()

        def run() -> None:
            seconds: float | None = None
            error = ""
            if not ffmpeg:
                error = "FFmpeg is required to read the length of the video."
            else:
                try:
                    seconds = probe_duration(path, ffmpeg)
                except Exception as exc:
                    error = str(exc)
            if not self._closing:
                self.events.put(("convert_info", (token, path, seconds, error)))

        threading.Thread(target=run, name="convert-probe", daemon=True).start()

    def _apply_convert_info(self, payload: object) -> None:
        if not isinstance(payload, tuple) or len(payload) != 4 or not hasattr(self, "convert_length"):
            return
        token, path, seconds, error = payload
        if token != self._convert_probe_token or os.path.normcase(str(path)) != os.path.normcase(self._convert_source):
            return
        if not os.path.isfile(self._convert_source):
            return
        if not isinstance(seconds, (int, float)) or seconds <= 0:
            self._convert_duration = None
            self.convert_length.configure(text="Length unavailable")
            if error and hasattr(self, "convert_error"):
                self.convert_error.configure(text=str(error))
            return
        self._convert_duration = float(seconds)
        self.convert_length.configure(text=f"Length {format_time(float(seconds))}")
        if not self._convert_times_touched:
            self.convert_start_var.set("0:00")
            self.convert_end_var.set(format_time(float(seconds)))

    def _on_convert_video_edited(self, _event: object = None) -> None:
        if not hasattr(self, "convert_video_var"):
            return
        path = self.convert_video_var.get().strip()
        if path and (os.path.isfile(path) or os.path.isdir(path)):
            path = os.path.abspath(path)
        self._apply_convert_source(path)

    def _browse_convert_video(self) -> None:
        current = self.convert_video_var.get().strip() if hasattr(self, "convert_video_var") else ""
        initial = os.path.dirname(current) if current else self.settings.video_dir
        if not os.path.isdir(initial):
            initial = self.settings.video_dir if os.path.isdir(self.settings.video_dir) else os.path.expanduser("~")
        chosen = filedialog.askopenfilename(
            parent=self,
            title="Video to convert",
            initialdir=initial,
            filetypes=[
                ("Video", "*.mp4 *.mkv *.webm *.mov *.m4v *.avi *.mpg *.mpeg *.ts *.wmv *.m2v"),
                ("All files", "*.*"),
            ],
        )
        if not chosen:
            return
        self._apply_convert_source(os.path.abspath(chosen))

    def _browse_convert_folder(self) -> None:
        current = self.convert_video_var.get().strip() if hasattr(self, "convert_video_var") else ""
        if os.path.isdir(current):
            initial = current
        elif current:
            initial = os.path.dirname(current)
        else:
            initial = self.settings.video_dir
        if not os.path.isdir(initial):
            initial = os.path.expanduser("~")
        chosen = filedialog.askdirectory(parent=self, initialdir=initial, title="Folder to convert")
        if not chosen:
            return
        self._apply_convert_source(os.path.abspath(chosen))

    def _preset_blurb(self, label: str) -> str:
        if label == RETRO_TV_2:
            return "720×480 square pixels. Bars go above and below a wider picture, and on the sides of a taller one."
        return "MPEG-2 Main, 720×480, 29.97 fps. A 16:9 picture fills the frame."

    def _on_convert_preset(self, label: str) -> None:
        if hasattr(self, "convert_preset_hint"):
            self.convert_preset_hint.configure(text=self._preset_blurb(label))
        settings = CONVERT_PRESETS.get(label)
        if settings is None:
            return
        self.convert_quality_var.set(settings)
        self._apply_quality_mode(settings)
        if hasattr(self, "convert_video_var"):
            self._show_convert_output(self.convert_video_var.get().strip())

    def _on_convert_quality(self, label: str) -> None:
        self._apply_quality_mode(label)

    def _apply_quality_mode(self, quality: str, keep_qmin: str | None = None) -> None:
        match = quality == KEEP_SOURCE_BITRATE
        state = "disabled" if match else "normal"
        for name in ("convert_qmin", "convert_max_rate"):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.configure(state=state)
        if match:
            if keep_qmin:
                self.convert_qmin_var.set(keep_qmin)
            return
        self._sync_convert_qmin(quality, keep=keep_qmin)

    def _sync_convert_qmin(self, quality: str, keep: str | None = None) -> None:
        if not hasattr(self, "convert_qmin"):
            return
        number = int(quality) if quality.isdigit() else VIDEO_QUALITY_CHOICES[0]
        allowed = [str(value) for value in qmin_choices(number)] or ["2"]
        self.convert_qmin.configure(values=allowed)
        chosen = keep if keep in allowed else self.convert_qmin_var.get()
        if chosen not in allowed:
            chosen = allowed[-1]
        self.convert_qmin_var.set(chosen)

    def _read_convert_encode(self) -> tuple[int, int, str, str] | None:
        if self.convert_quality_var.get() == KEEP_SOURCE_BITRATE:
            return (3, 2, "8000k", "192k")
        try:
            return encode_from_labels(
                self.convert_quality_var.get(),
                self.convert_qmin_var.get(),
                self.convert_max_rate_var.get(),
                "192 kb/s",
            )
        except ConvertError as exc:
            self.convert_error.configure(text=str(exc))
            return None

    def _read_convert_range(self) -> tuple[float, float | None] | None:
        start = parse_time(self.convert_start_var.get().strip() or "0")
        if start is None:
            self.convert_error.configure(text="Start must be a time such as 0:00 or 1:30.")
            return None
        end_text = self.convert_end_var.get().strip()
        stop: float | None
        if not end_text:
            stop = None
        else:
            stop = parse_time(end_text)
            if stop is None:
                self.convert_error.configure(text="End must be a time such as 1:30 or 1:02:03.")
                return None
        path = self.convert_video_var.get().strip()
        duration = self._convert_duration if path and os.path.isfile(path) else None
        if duration is not None and stop is not None and stop > duration + 0.05:
            self.convert_error.configure(
                text=f"End is past the end of the video ({format_time(duration)})."
            )
            return None
        try:
            return clip_bounds(start, stop, duration)
        except ConvertError as exc:
            self.convert_error.configure(text=str(exc))
            return None

    def _convert_job(
        self,
        source: str,
        output: str,
        encode: tuple[int, int, str, str],
        clip: tuple[float, float | None],
    ) -> ConvertJob:
        quantizer, qmin, max_rate, audio_bitrate = encode
        preset = self.convert_preset_var.get()
        if preset not in CONVERT_PRESETS:
            preset = RETRO_TV
        start, stop = clip
        return ConvertJob(
            source,
            output,
            preset,
            os.path.basename(output),
            quantizer,
            qmin,
            max_rate,
            audio_bitrate,
            self.convert_quality_var.get() == KEEP_SOURCE_BITRATE,
            start,
            stop,
        )

    def _restore_convert(self, snapshot: dict[str, object]) -> None:
        if not hasattr(self, "convert_video_var"):
            return
        path = str(snapshot.get("convert_path") or "")
        self._apply_convert_source(path)
        preset = str(snapshot.get("convert_preset") or RETRO_TV)
        if preset not in CONVERT_PRESETS:
            preset = RETRO_TV
        self.convert_preset_var.set(preset)
        quality = str(snapshot.get("convert_quality") or KEEP_SOURCE_BITRATE)
        allowed_quality = {str(value) for value in VIDEO_QUALITY_CHOICES}
        allowed_quality.add(KEEP_SOURCE_BITRATE)
        if quality not in allowed_quality:
            quality = KEEP_SOURCE_BITRATE
        self.convert_quality_var.set(quality)
        self._apply_quality_mode(quality, keep_qmin=str(snapshot.get("convert_qmin") or ""))
        max_rate = str(snapshot.get("convert_max_rate") or MAX_RATE_CHOICES[0][0])
        if max_rate not in {label for label, _value in MAX_RATE_CHOICES}:
            max_rate = MAX_RATE_CHOICES[0][0]
        self.convert_max_rate_var.set(max_rate)
        if hasattr(self, "convert_output_dir_var"):
            saved_dir = snapshot.get("convert_output_dir")
            if isinstance(saved_dir, str):
                self.convert_output_dir_var.set(saved_dir)
            else:
                self.convert_output_dir_var.set(self.settings.convert_output_dir)
            self._commit_convert_output_dir()
        if hasattr(self, "convert_start_var"):
            self._convert_times_touched = bool(snapshot.get("convert_times_touched"))
            start = snapshot.get("convert_start")
            end = snapshot.get("convert_end")
            if isinstance(start, str):
                self.convert_start_var.set(start)
            if isinstance(end, str):
                self.convert_end_var.set(end)
            duration = snapshot.get("convert_duration")
            self._convert_duration = float(duration) if isinstance(duration, (int, float)) and duration > 0 else None
            if self._convert_duration and os.path.isfile(self.convert_video_var.get().strip()):
                self.convert_length.configure(text=f"Length {format_time(self._convert_duration)}")
        self._show_convert_output(self.convert_video_var.get().strip())

    def _on_convert(self) -> None:
        path = self.convert_video_var.get().strip()
        if not path:
            self.convert_error.configure(text="Choose a video or a folder.")
            return
        path = os.path.abspath(path)
        if os.path.isdir(path):
            self._queue_convert_folder(path)
            return
        if not os.path.isfile(path):
            self.convert_error.configure(text="Choose a video or a folder.")
            return
        preset = self.convert_preset_var.get()
        if preset not in CONVERT_PRESETS:
            self.convert_error.configure(text="Choose Retro_TV, RetroTV_Small, or RetroTV_2.")
            return
        encode = self._read_convert_encode()
        if encode is None:
            return
        clip = self._read_convert_range()
        if clip is None:
            return
        if not ffmpeg_path():
            self.convert_error.configure(text="FFmpeg is required to convert the video.")
            return
        folder = self._require_convert_output_folder()
        if folder is None:
            return
        output = retro_tv_output_path(path, preset, folder)
        if os.path.normcase(output) == os.path.normcase(path):
            self.convert_error.configure(text="That name would replace the video. Choose a different video.")
            return
        if os.path.exists(output):
            replace_ok = messagebox.askyesno(
                "Replace video",
                f"Replace this file?\n\n{output}",
                parent=self,
            )
            if not replace_ok:
                return
        self._apply_convert_source(path)
        self._enqueue_convert([self._convert_job(path, output, encode, clip)])

    def _queue_convert_folder(self, folder: str) -> None:
        preset = self.convert_preset_var.get()
        if preset not in CONVERT_PRESETS:
            self.convert_error.configure(text="Choose Retro_TV, RetroTV_Small, or RetroTV_2.")
            return
        encode = self._read_convert_encode()
        if encode is None:
            return
        clip = self._read_convert_range()
        if clip is None:
            return
        if not ffmpeg_path():
            self.convert_error.configure(text="FFmpeg is required to convert the video.")
            return
        output_folder = self._require_convert_output_folder()
        if output_folder is None:
            return
        sources, kept = convert_sources(folder)
        if not sources:
            if kept:
                self.convert_error.configure(text="The videos in this folder are already converted.")
            else:
                self.convert_error.configure(text="That folder has no videos to convert.")
            return
        jobs: list[ConvertJob] = []
        existing: list[ConvertJob] = []
        used: set[str] = set()
        for source in sources:
            output = retro_tv_output_path(source, preset, output_folder)
            number = 2
            while os.path.normcase(output) in used or os.path.normcase(output) == os.path.normcase(source):
                stem = os.path.splitext(os.path.basename(retro_tv_output_path(source, preset, output_folder)))[0]
                output = os.path.join(output_folder, f"{stem} {number}.mpg")
                number += 1
            used.add(os.path.normcase(output))
            job = self._convert_job(source, output, encode, clip)
            jobs.append(job)
            if os.path.exists(output):
                existing.append(job)
        if existing:
            shown = "\n".join(job.title for job in existing[:8])
            extra = len(existing) - 8
            if extra > 0:
                shown += f"\n… and {extra} more."
            replace_ok = messagebox.askyesno(
                "Replace videos",
                f"{len(existing)} {preset} files are already in the output folder. Replace them?\n\n{shown}",
                parent=self,
            )
            if not replace_ok:
                jobs = [job for job in jobs if job not in existing]
                if jobs:
                    self._log(f"Keeping {len(existing)} existing {preset} files.")
        if not jobs:
            self.convert_error.configure(text=f"Those videos already have {preset} files.")
            return
        self._apply_convert_source(folder)
        self._enqueue_convert(jobs)

    def _enqueue_convert(self, jobs: list[ConvertJob]) -> None:
        if not jobs:
            return
        self.convert_error.configure(text="")
        generation = self._generation_now()
        self.work_queue.put((generation, "convert", tuple(jobs), ""))
        self.pending += 1
        job = jobs[0]
        if job.match_source_bitrate:
            detail = KEEP_SOURCE_BITRATE
        else:
            detail = f"q {job.quantizer}, smallest q {job.qmin}, max {job.max_rate}, audio {job.audio_bitrate}"
        if job.start > 0 or job.stop is not None:
            end = format_time(job.stop) if job.stop is not None else "the end"
            detail = f"{detail}, {format_time(job.start)} to {end}"
        if len(jobs) == 1:
            self._log(f"Queued convert: {job.title} ({detail})")
        else:
            self._log(f"Queued convert: {len(jobs)} videos to {job.preset} ({detail}).")
        self._refresh_queue_label()
        self.cancel_button.configure(state="normal")

    def _on_extract(self) -> None:
        path = self._audio_source
        if not path or not os.path.isfile(path):
            self.audio_error.configure(text="Choose a downloaded video.")
            return
        start = parse_time(self.audio_start_var.get())
        stop = parse_time(self.audio_stop_var.get())
        message = validate_clip(start, stop, self._audio_duration)
        if message or start is None or stop is None:
            self.audio_error.configure(text=message or "Start and stop need a time.")
            return
        if self._audio_duration is not None and stop > self._audio_duration:
            stop = self._audio_duration
        folder = self.audio_folder_var.get().strip()
        if not folder:
            self.audio_error.configure(text="Choose a folder for the audio file.")
            return
        raw_name = self.audio_name_var.get().strip()
        if not raw_name:
            self.audio_error.configure(text="Type a name for the audio file.")
            return
        file_type = self.audio_type_var.get()
        quality = self.audio_quality_var.get()
        if quality not in audio_qualities(file_type):
            self.audio_error.configure(text="Choose a quality for that file type.")
            return
        if not ffmpeg_path():
            self.audio_error.configure(text="FFmpeg is required to extract audio.")
            return
        extension = audio_extension(file_type)
        output = audio_output_path(folder, raw_name, extension)
        if os.path.normcase(os.path.abspath(output)) == os.path.normcase(os.path.abspath(path)):
            self.audio_error.configure(text="That name would replace the video. Choose a different name.")
            return
        if os.path.exists(output):
            replace_ok = messagebox.askyesno(
                "Replace audio",
                f"Replace this file?\n\n{output}",
                parent=self,
            )
            if not replace_ok:
                return
        title = safe_filename(os.path.splitext(os.path.basename(output))[0]) or "audio"
        self.audio_error.configure(text="")
        job = AudioJob(path, start, stop, output, file_type, quality, title)
        generation = self._generation_now()
        self.work_queue.put((generation, "extract", job, ""))
        self.pending += 1
        self._log(f"Queued audio: {os.path.basename(output)} from {format_time(start)} to {format_time(stop)}.")
        self._refresh_queue_label()
        self.cancel_button.configure(state="normal")

    def _refresh_reprocess_list(self) -> None:
        inner = getattr(self.reprocess_list, "_textbox", self.reprocess_list)
        inner.delete("1.0", "end")
        if not self._reprocess_paths:
            self._append_text(self.reprocess_list, "No videos selected.", "muted")
            return
        for path in self._reprocess_paths:
            self._append_text(self.reprocess_list, path, None)

    def _add_reprocess_files(self) -> None:
        initial = self.settings.video_dir
        if not os.path.isdir(initial):
            initial = os.path.expanduser("~")
        chosen = filedialog.askopenfilenames(
            parent=self,
            title="Videos to reprocess",
            initialdir=initial,
            filetypes=[
                ("Video and audio", "*.mp4 *.mkv *.webm *.mov *.m4a *.mp3 *.wav *.flac"),
                ("All files", "*.*"),
            ],
        )
        known = {os.path.normcase(os.path.abspath(path)) for path in self._reprocess_paths}
        added = False
        for path in chosen:
            full = os.path.abspath(path)
            key = os.path.normcase(full)
            if key in known or not os.path.isfile(full):
                continue
            self._reprocess_paths.append(full)
            known.add(key)
            added = True
        if added:
            self.reprocess_error.configure(text="")
        self._refresh_reprocess_list()

    def _clear_reprocess_files(self) -> None:
        self._reprocess_paths.clear()
        self.reprocess_error.configure(text="")
        self._refresh_reprocess_list()

    def _on_speakers_toggle(self) -> None:
        self.settings.detect_speakers = bool(self.speakers_var.get())
        self._remember_speakers()

    def _on_speaker_count(self, _value: str | None = None) -> None:
        if self._rebuilding_speakers or not hasattr(self, "speaker_names_frame"):
            return
        self._rebuild_speaker_rows(self.speaker_name_values())
        self._remember_speakers(force=True)

    def speaker_name_values(self) -> list[str]:
        return [variable.get() for variable in self._speaker_name_vars]

    def _rebuild_speaker_rows(self, existing: list[str]) -> None:
        self._rebuilding_speakers = True
        try:
            for child in self.speaker_names_frame.winfo_children():
                child.destroy()
            count = _as_speaker_count(self.speaker_count_var.get())
            self.speaker_count_var.set(str(count))
            self._speaker_name_vars = []
            for index in range(count):
                value = existing[index] if index < len(existing) else ""
                variable = tk.StringVar(value=value)
                self._speaker_name_vars.append(variable)
                row = index // 2
                column = (index % 2) * 2
                ctk.CTkLabel(
                    self.speaker_names_frame,
                    text=f"Speaker {index + 1}",
                    font=self.font_body,
                    anchor="w",
                ).grid(row=row, column=column, sticky="w", padx=(0, 8), pady=3)
                entry = ctk.CTkEntry(
                    self.speaker_names_frame,
                    textvariable=variable,
                    font=self.font_body,
                    placeholder_text="Name",
                )
                entry.grid(row=row, column=column + 1, sticky="ew", padx=(0, 16), pady=3)
                entry.bind("<FocusOut>", lambda _event: self._remember_speakers())
        finally:
            self.after(50, self._end_speaker_rebuild)

    def _end_speaker_rebuild(self) -> None:
        self._rebuilding_speakers = False

    def _remember_speakers(self, force: bool = False) -> None:
        if self._closing or not self._speaker_ready:
            return
        if self._rebuilding_speakers and not force:
            return
        count = _as_speaker_count(self.speaker_count_var.get())
        names = _as_speaker_names(self.speaker_name_values(), count)
        self.settings.detect_speakers = bool(self.speakers_var.get())
        self.settings.speaker_count = count
        self.settings.speaker_names = names
        self.settings.save()
        self._refresh_status()

    def _load_speaker_form(self, settings: Settings) -> None:
        self._speaker_ready = False
        self.speakers_var.set(1 if settings.detect_speakers else 0)
        self.speaker_count_var.set(str(settings.speaker_count))
        self._rebuild_speaker_rows(list(settings.speaker_names))
        self._speaker_ready = True

    def _on_reprocess(self) -> None:
        paths = [path for path in self._reprocess_paths if os.path.isfile(path)]
        missing = len(self._reprocess_paths) - len(paths)
        self._reprocess_paths[:] = paths
        self._refresh_reprocess_list()
        if not paths:
            self.reprocess_error.configure(text="Add at least one downloaded video.")
            return
        if missing:
            self.reprocess_error.configure(text="A selected file is no longer there, so it was removed.")
        else:
            self.reprocess_error.configure(text="")
        self.settings.detect_speakers = bool(self.speakers_var.get())
        count = _as_speaker_count(self.speaker_count_var.get())
        names = _as_speaker_names(self.speaker_name_values(), count)
        self.settings.speaker_count = count
        self.settings.speaker_names = names
        self.settings.save()
        self._refresh_status()
        generation = self._generation_now()
        self.work_queue.put(
            (generation, "reprocess", (tuple(paths), count, tuple(names), bool(self.speakers_var.get())), "")
        )
        self.pending += 1
        noun = "file" if len(paths) == 1 else "files"
        who = ", ".join(name for name in names if name)
        detail = ""
        if self.speakers_var.get():
            detail = f" {count} speakers"
            if who:
                detail += f": {who}"
            detail += "."
        self._log(f"Queued reprocess for {len(paths)} {noun}.{detail}")
        self._refresh_queue_label()
        self.cancel_button.configure(state="normal")

    def _prepare_textbox(self, widget: ctk.CTkTextbox) -> None:
        inner = getattr(widget, "_textbox", None)
        if inner is None:
            return
        inner.tag_config("ok", foreground=self._ui.ok)
        inner.tag_config("warn", foreground=self._ui.warn)
        inner.tag_config("err", foreground=self._ui.error)
        inner.tag_config("skip", foreground=self._ui.skip)
        inner.tag_config("muted", foreground=self._ui.muted_tag)
        inner.bind("<Key>", self._block_textbox_edit)
        inner.bind("<<Paste>>", lambda _event: "break")
        inner.bind("<<Cut>>", lambda _event: "break")

    def _block_textbox_edit(self, event: tk.Event) -> str | None:
        if event.keysym in {
            "Left",
            "Right",
            "Up",
            "Down",
            "Home",
            "End",
            "Prior",
            "Next",
            "Shift_L",
            "Shift_R",
            "Control_L",
            "Control_R",
        }:
            return None
        if event.state & 0x4 and event.keysym.lower() in {"c", "a"}:
            return None
        return "break"

    def _append_text(self, widget: ctk.CTkTextbox, text: str, tag: str | None) -> None:
        inner = getattr(widget, "_textbox", widget)
        if tag:
            inner.insert("end", text + "\n", tag)
        else:
            inner.insert("end", text + "\n")
        inner.see("end")

    def _prepare_folders(self) -> None:
        for path in (self.settings.video_dir, self.settings.transcript_dir):
            try:
                os.makedirs(path, exist_ok=True)
            except OSError:
                pass

    def _generation_now(self) -> int:
        with self._generation_lock:
            return self._generation

    def _bump(self) -> int:
        with self._generation_lock:
            self._generation += 1
            return self._generation

    def _mode(self) -> str:
        return "channel" if self.mode_button.get().startswith("Entire") else "video"

    def _on_mode(self, _value: str) -> None:
        self._sync_channel_options()
        self._on_url_changed()

    def _sync_channel_options(self) -> None:
        if not hasattr(self, "channel_options"):
            return
        if self._mode() == "channel":
            self.channel_options.grid()
        else:
            self.channel_options.grid_remove()

    def channel_sort_value(self) -> str:
        if not hasattr(self, "channel_sort_button"):
            return self.settings.channel_sort if self.settings.channel_sort in {"asc", "desc"} else "desc"
        return "asc" if self.channel_sort_button.get().startswith("Oldest") else "desc"

    def channel_batch_value(self) -> int:
        if not hasattr(self, "channel_batch_var"):
            return self.settings.channel_batch
        raw = self.channel_batch_var.get().strip()
        if not raw:
            return 0
        try:
            number = int(raw)
        except ValueError:
            return -1
        if number < 0 or number > 5000:
            return -1
        return number

    def _on_channel_sort(self, _value: str | None = None) -> None:
        self._remember_channel_run()

    def _remember_channel_run(self) -> None:
        if self._closing or not getattr(self, "_channel_ready", False):
            return
        batch = self.channel_batch_value()
        if batch < 0:
            batch = self.settings.channel_batch
        sort = self.channel_sort_value()
        if self.settings.channel_sort == sort and self.settings.channel_batch == batch:
            return
        self.settings.channel_sort = sort
        self.settings.channel_batch = batch
        self.settings.save()

    def _focus_url(self) -> None:
        entry = getattr(self.url_entry, "_entry", self.url_entry)
        try:
            entry.focus_set()
            if entry.get().strip():
                entry.select_range(0, "end")
                entry.icursor("end")
        except tk.TclError:
            pass

    def _prefill_url(self) -> None:
        if self.url_entry.get().strip():
            self._on_url_changed()

    def _on_url_picked(self, _value: str) -> None:
        self._on_url_changed()

    def _refresh_url_history(self) -> None:
        if not hasattr(self, "url_entry"):
            return
        current = self.url_entry.get()
        self.url_entry.configure(values=list(self.settings.url_history))
        if self.url_entry.get() != current:
            self.url_entry.set(current)

    def _remember_urls(self, urls: list[str]) -> None:
        updated = remember_url_history(self.settings.url_history, urls)
        if updated == list(self.settings.url_history):
            return
        self.settings.url_history = updated
        if updated:
            self.settings.last_url = updated[0]
        self._refresh_url_history()
        try:
            self.settings.save()
        except OSError as exc:
            self._log(f"Could not remember the URL: {exc}")

    def _remember_url(self) -> None:
        if not hasattr(self, "url_entry"):
            return
        urls = [url for url in split_urls(self.url_entry.get()) if is_youtube_url(url)]
        if urls:
            self._remember_urls(urls)

    def _on_url_changed(self, _event: object = None) -> None:
        text = self.url_entry.get().strip()
        self.url_error.configure(text="")
        if not text:
            self.hint.configure(text=DEFAULT_HINT)
            return
        first = text.split()[0]
        kind = classify_url(first)
        mode = self._mode()
        has_list = "list=" in text.lower()
        if kind == "unknown":
            hint = "That does not look like a YouTube link."
        elif kind == "collection" and mode == "video":
            hint = (
                "This looks like a channel or playlist. "
                "Choose Entire channel to download all of its videos."
            )
        elif kind == "video" and mode == "channel" and has_list:
            hint = (
                "This is a video inside a playlist. Entire channel downloads that "
                "uploader's channel. Paste a playlist link to download the playlist."
            )
        elif kind == "video" and mode == "channel":
            hint = "This is a video link. Entire channel will download the channel that posted it."
        else:
            hint = DEFAULT_HINT
        self.hint.configure(text=hint)

    def _on_download(self) -> None:
        urls = split_urls(self.url_entry.get())
        if not urls:
            self.url_error.configure(text="Enter a YouTube video, channel, or playlist URL.")
            return
        if any(not is_youtube_url(url) for url in urls):
            self.url_error.configure(text="Only YouTube links are supported.")
            return
        mode = self._mode()
        if mode == "channel" and self.channel_batch_value() < 0:
            self.url_error.configure(
                text="At a time must be a whole number from 0 to 5000. Use 0 for every remaining video."
            )
            return
        if mode == "channel":
            self._remember_channel_run()
        self._remember_speakers(force=True)
        self._remember_urls(urls)
        self.url_error.configure(text="")
        self.url_entry.set("")
        self._on_url_changed()
        generation = self._generation_now()
        label = "channel" if mode == "channel" else "video"
        job_settings = replace(
            self.settings,
            channel_sort=self.channel_sort_value(),
            channel_batch=self.channel_batch_value() if mode == "channel" else self.settings.channel_batch,
        )
        for url in urls:
            self.work_queue.put((generation, "download", (url, job_settings), mode))
            self.pending += 1
            self._log(f"Queued {label}: {url}")
        self._refresh_queue_label()
        self.cancel_button.configure(state="normal")

    def _on_cancel(self) -> None:
        self._bump()
        removed = 0
        while True:
            try:
                item = self.work_queue.get_nowait()
            except queue.Empty:
                break
            self.work_queue.task_done()
            if item is not None:
                removed += 1
        self.pending = 0
        self._refresh_queue_label()
        if removed:
            self._log(f"Cancel requested. Removed {removed} queued job(s).")
        else:
            self._log("Cancel requested.")

    def _refresh_queue_label(self) -> None:
        self.queue_label.configure(
            text=f"{self.pending} queued" if self.pending else ""
        )

    def _worker(self) -> None:
        while not self._closing:
            item = self.work_queue.get()
            try:
                if item is None or self._closing:
                    return
                generation, kind, payload, mode = item
                if generation != self._generation_now():
                    self.events.put(("log", "Skipped a queued job because it was cancelled."))
                    continue
                self.events.put(("job_started", None))
                settings = self.settings
                active = settings

                def cancelled(expected: int = generation) -> bool:
                    return self._closing or self._generation_now() != expected

                def confirm(
                    name: str,
                    count: int,
                    total: int | None,
                    note: str = "",
                    snapshot: Settings | None = None,
                    expected: int = generation,
                ) -> bool:
                    return self._ask_confirm(name, count, total, snapshot or active, expected, note)

                try:
                    if kind == "convert":
                        if isinstance(payload, ConvertJob):
                            convert_jobs = [payload]
                        elif isinstance(payload, tuple):
                            convert_jobs = [job for job in payload if isinstance(job, ConvertJob)]
                        else:
                            convert_jobs = []
                        run_convert_jobs(
                            convert_jobs,
                            cancelled=cancelled,
                            on_progress=lambda progress: self.events.put(("progress", progress)),
                            on_result=lambda result: self.events.put(("result", result)),
                            on_log=lambda message: self.events.put(("log", message)),
                        )
                    elif kind == "extract":
                        run_audio_job(
                            payload,  # type: ignore[arg-type]
                            cancelled=cancelled,
                            on_progress=lambda progress: self.events.put(("progress", progress)),
                            on_result=lambda result: self.events.put(("result", result)),
                            on_log=lambda message: self.events.put(("log", message)),
                        )
                    elif kind == "reprocess":
                        paths, speaker_count, speaker_names, detect = payload  # type: ignore[misc]
                        job_settings = replace(
                            settings,
                            detect_speakers=bool(detect),
                            speaker_count=int(speaker_count),
                            speaker_names=list(speaker_names),
                        )
                        reprocess_files(
                            list(paths),
                            job_settings,
                            cancelled=cancelled,
                            on_progress=lambda progress: self.events.put(("progress", progress)),
                            on_result=lambda result: self.events.put(("result", result)),
                            on_log=lambda message: self.events.put(("log", message)),
                        )
                    else:
                        if isinstance(payload, tuple):
                            url, active = payload
                        else:
                            url = payload
                        download_job(
                            str(url),
                            mode,
                            active,
                            cancelled=cancelled,
                            on_progress=lambda progress: self.events.put(("progress", progress)),
                            on_result=lambda result: self.events.put(("result", result)),
                            on_log=lambda message: self.events.put(("log", message)),
                            confirm=confirm,
                        )
                except Exception as exc:
                    self.events.put(("log", f"Unexpected error: {exc}"))
                    self.events.put(
                        ("progress", Progress("Job failed", "Error", 0, str(exc)))
                    )
                self.events.put(("job_finished", None))
            finally:
                self.work_queue.task_done()

    def _ask_confirm(
        self,
        name: str,
        count: int,
        total: int | None,
        settings: Settings,
        generation: int,
        note: str = "",
    ) -> bool:
        event = threading.Event()
        box: dict[str, bool] = {}
        self.events.put(("confirm", (name, count, total, settings, event, box, note)))
        while not event.wait(0.2):
            if self._closing or self._generation_now() != generation:
                return False
        return bool(box.get("ok"))

    def _poll(self) -> None:
        if self._closing:
            return
        handled = 0
        try:
            while handled < 30:
                try:
                    kind, payload = self.events.get_nowait()
                except queue.Empty:
                    break
                handled += 1
                try:
                    self._handle_event(kind, payload)
                except Exception as exc:
                    try:
                        self._log(f"Could not update the window: {exc}")
                    except Exception:
                        pass
        finally:
            if not self._closing:
                try:
                    self.after(50 if handled >= 30 else 100, self._poll)
                except tk.TclError:
                    return

    def _handle_event(self, kind: str, payload: object) -> None:
        if kind == "log":
            self._log(str(payload))
        elif kind == "progress":
            self._show_progress(payload)  # type: ignore[arg-type]
        elif kind == "result":
            self._add_result(payload)  # type: ignore[arg-type]
        elif kind == "job_started":
            self.pending = max(0, self.pending - 1)
            self.active = True
            self._pace.clear()
            self._side_pace.clear()
            self._run_pace.start(time.monotonic())
            self.cancel_button.configure(state="normal")
            self._refresh_queue_label()
            self._sync_meters()
        elif kind == "job_finished":
            self.active = False
            if self.pending == 0:
                self.cancel_button.configure(state="disabled")
            self._refresh_queue_label()
            self._sync_meters()
        elif kind == "confirm":
            self._show_confirm(payload)
        elif kind == "audio_info":
            self._apply_audio_info(payload)
        elif kind == "convert_info":
            self._apply_convert_info(payload)
        elif kind == "ffmpeg":
            text, ok = payload  # type: ignore[misc]
            self._ffmpeg_status = (str(text), bool(ok))
            self._show_ffmpeg(str(text), bool(ok))

    def _show_confirm(self, payload: object) -> None:
        name, count, total, settings, event, box, note = payload  # type: ignore[misc]
        if self._closing:
            box["ok"] = False
            event.set()
            return
        noun = "video" if count == 1 else "videos"
        extra = ""
        if note:
            extra = f"\n{note}"
        elif settings.channel_limit and total and total > count:
            extra = (
                f"\nThe channel has about {total} videos. "
                f"Settings limit this run to {count}."
            )
        message = (
            f'Download {count} {noun} from "{name}"?{extra}\n\n'
            f"Videos:\n{settings.video_dir}\n\n"
            f"Transcripts:\n{settings.transcript_dir}\n\n"
            f"Quality: {quality_label(settings.quality)}\n"
            f"Transcripts: {transcript_source_label(settings.transcript_source)}"
        )
        default = messagebox.NO if count >= 25 else messagebox.YES
        box["ok"] = bool(
            messagebox.askyesno(
                "Download channel",
                message,
                parent=self,
                default=default,
            )
        )
        event.set()

    def _meter_colors(self) -> MeterColors:
        mode = ctk.get_appearance_mode()

        def slot(value: object) -> str:
            if isinstance(value, (tuple, list)) and len(value) >= 2:
                return str(value[1] if mode == "Dark" else value[0])
            return str(value)

        try:
            background = slot(ctk.ThemeManager.theme["CTkFrame"]["fg_color"])
        except (KeyError, AttributeError, TypeError):
            background = "#1a1a1a" if mode == "Dark" else "#f2f2f2"
        text = slot(self._ui.palette.text) if self._ui.palette is not None else slot(self._ui.muted)
        return MeterColors(
            background=background,
            ok=self._ui.ok,
            warn=self._ui.warn,
            error=self._ui.error,
            needle=self._ui.accent,
            text=text,
            tick=slot(self._ui.muted),
        )

    def _style_meters(self) -> None:
        if not hasattr(self, "cpu_meter"):
            return
        colors = self._meter_colors()
        self.cpu_meter.set_colors(colors)
        self.gpu_meter.set_colors(colors)
        if hasattr(self, "pace_label"):
            self.pace_label.configure(text_color=colors.tick)

    def _sync_meters(self) -> None:
        if not hasattr(self, "meters"):
            return
        running = bool(self.active)
        if running and not self._meters_on:
            self._meters_on = True
            self.meters.grid()
            self._paint_pace()
            self._meter_token += 1
            self._poll_meters(self._meter_token)
        elif not running and self._meters_on:
            self._meters_on = False
            self._meter_token += 1
            try:
                self.meters.grid_remove()
            except tk.TclError:
                pass

    def _poll_meters(self, token: int) -> None:
        if token != self._meter_token or self._closing or not self._meters_on:
            return
        try:
            cpu, gpu = read_usage()
            self.cpu_meter.set_reading(cpu)
            self.gpu_meter.set_reading(gpu)
            self._paint_pace()
        except tk.TclError:
            self._meters_on = False
            return
        except Exception:
            pass
        try:
            self.after(500, lambda token=token: self._poll_meters(token))
        except tk.TclError:
            self._meters_on = False

    def _show_ffmpeg(self, text: str, ok: bool) -> None:
        if not hasattr(self, "ffmpeg_label"):
            return
        self.ffmpeg_label.configure(text=text, text_color=self._ui.ok if ok else self._ui.warn)

    def _show_progress(self, progress: Progress) -> None:
        self._last_progress = progress
        self._follow_pace(progress)
        self.current_title.configure(text=progress.title or "Ready")
        color = self._ui.phase_color(progress.phase)
        self.phase_label.configure(
            text=progress.phase,
            text_color=color if color else self._ui.muted,
        )
        self.detail_label.configure(text=progress.detail)
        self.progress.configure(progress_color=self._ui.bar_color(progress.phase))
        if progress.percent is None:
            if not self._pulsing:
                self._pulsing = True
                self._pulse_token += 1
                self._pulse(self._pulse_token)
            return
        self._pulsing = False
        self.progress.set(max(0.0, min(1.0, progress.percent / 100.0)))

    def _pulse(self, token: int) -> None:
        if token != self._pulse_token or not self._pulsing or self._closing:
            return
        self._pulse_pos = (self._pulse_pos + 0.04) % 1.0
        try:
            self.progress.set(self._pulse_pos)
            self.after(80, lambda token=token: self._pulse(token))
        except tk.TclError:
            self._pulsing = False

    def _follow_pace(self, progress: Progress) -> None:
        now = time.monotonic()
        self._run_pace.note_steps(progress.steps)
        self._pace.push(progress.pace, phase=progress.phase, now=now)
        if progress.side_pace is None:
            self._side_pace.clear()
        else:
            self._side_pace.push(progress.side_pace, phase="Transcript", now=now)
        self._paint_pace()

    def _paint_pace(self) -> None:
        if not hasattr(self, "pace_label"):
            return
        if not self.active:
            return
        try:
            text = status_text(
                self._pace.project(time.monotonic()),
                self._side_pace.project(time.monotonic()),
                self._run_pace.seconds_left(time.monotonic()),
                time.time(),
            )
            self.pace_label.configure(text=text)
        except tk.TclError:
            return

    def _add_result(self, result: VideoResult) -> None:
        if self.active:
            self._run_pace.note_finished(time.monotonic())
            self._paint_pace()
        if self._history_placeholder:
            self._history_placeholder = False
            inner = getattr(self.history, "_textbox", self.history)
            inner.delete("1.0", "end")
        line, tag = _format_result(result)
        self._append_text(self.history, line, tag)

    def _log(self, message: str) -> None:
        if not hasattr(self, "log"):
            return
        stamp = time.strftime("%H:%M:%S")
        self._append_text(self.log, f"{stamp}  {message}", None)

    def _clear_history(self) -> None:
        self._history_placeholder = True
        inner = getattr(self.history, "_textbox", self.history)
        inner.delete("1.0", "end")
        self._append_text(self.history, "Finished videos will be listed here.", "muted")

    def _clear_log(self) -> None:
        inner = getattr(self.log, "_textbox", self.log)
        inner.delete("1.0", "end")
        self._append_text(self.log, "Log cleared.", "muted")

    def _load_ffmpeg(self) -> None:
        text, ok = tools_status()
        if not self._closing:
            self.events.put(("ffmpeg", (text, ok)))

    def _refresh_status(self) -> None:
        video = shorten_path(self.settings.video_dir, 36)
        transcript = shorten_path(self.settings.transcript_dir, 36)
        quality = quality_label(self.settings.quality)
        if self.settings.transcript_source == "local":
            source = f"Local {whisper_model_label(self.settings.whisper_model)}"
        else:
            source = "YouTube captions"
        if self.settings.detect_speakers:
            source += f" · {self.settings.speaker_count} speakers"
        self.dest_label.configure(
            text=f"Videos: {video}    Transcripts: {transcript}    {quality}    {source}"
        )

    def _open_video_dir(self) -> None:
        self._open_dir(self.settings.video_dir)

    def _open_transcript_dir(self) -> None:
        self._open_dir(self.settings.transcript_dir)

    def _open_dir(self, path: str) -> None:
        try:
            os.makedirs(path, exist_ok=True)
            os.startfile(path)  # type: ignore[attr-defined]
        except OSError as exc:
            messagebox.showerror("Cannot open folder", str(exc), parent=self)

    def _open_settings(self) -> None:
        dialog = self._settings_dialog
        if dialog is not None and dialog.winfo_exists():
            dialog.focus()
            return
        self._settings_dialog = SettingsDialog(self, self.settings, self._apply_settings)

    def _apply_settings(self, settings: Settings) -> None:
        previous_theme = self.settings.theme
        previous_appearance = self.settings.appearance
        self.settings = settings
        settings.save()
        theme_changed = settings.theme != previous_theme
        if theme_changed:
            self.after(10, self._rebuild_window)
        elif settings.appearance != previous_appearance:
            apply_library_theme(settings.theme, settings.appearance)
            _style_titlebar(self, ctk.get_appearance_mode() == "Dark")
            self._style_meters()
        self._prepare_folders()
        self._refresh_status()
        if hasattr(self, "speakers_var") and not theme_changed:
            self._load_speaker_form(settings)
        speakers = "on" if settings.detect_speakers else "off"
        if settings.detect_speakers:
            speakers += f", {settings.speaker_count}"
        self._log(
            "Saved settings. "
            f"Quality: {quality_label(settings.quality)}. "
            f"Transcripts: {transcript_source_label(settings.transcript_source)}. "
            f"Language: {language_label(settings.language)}. "
            f"Speakers: {speakers}. "
            f"Theme: {theme_label(settings.theme)}."
        )

    def _rebuild_window(self) -> None:
        if self._closing:
            return
        snapshot = self._capture_view()
        self._pulse_token += 1
        self._pulsing = False
        self._meter_token += 1
        self._meters_on = False
        dialog = self._settings_dialog
        if dialog is not None:
            try:
                if dialog.winfo_exists():
                    dialog.destroy()
            except tk.TclError:
                pass
            self._settings_dialog = None
        for child in list(self.winfo_children()):
            try:
                child.destroy()
            except tk.TclError:
                pass
        apply_library_theme(self.settings.theme, self.settings.appearance)
        self._apply_root_color()
        _style_titlebar(self, ctk.get_appearance_mode() == "Dark")
        self._build()
        self._restore_view(snapshot)
        self._refresh_status()
        self._refresh_queue_label()
        if self.pending or self.active:
            self.cancel_button.configure(state="normal")
        self._sync_meters()
        self.after(100, lambda: _style_titlebar(self, ctk.get_appearance_mode() == "Dark"))

    def _apply_root_color(self) -> None:
        try:
            colors = ctk.ThemeManager.theme["CTk"]["fg_color"]
        except (KeyError, AttributeError, TypeError):
            return
        try:
            self.configure(fg_color=colors)
        except (tk.TclError, ValueError):
            pass

    def _capture_view(self) -> dict[str, object]:
        return {
            "url": self.url_entry.get() if hasattr(self, "url_entry") else "",
            "mode": self.mode_button.get() if hasattr(self, "mode_button") else "Single video",
            "tab": self.tabs.get() if hasattr(self, "tabs") else "Download",
            "log": _textbox_text(self.log) if hasattr(self, "log") else "",
            "history": _textbox_text(self.history) if hasattr(self, "history") else "",
            "history_placeholder": self._history_placeholder,
            "channel_sort": self.channel_sort_button.get() if hasattr(self, "channel_sort_button") else "",
            "channel_batch": self.channel_batch_var.get() if hasattr(self, "channel_batch_var") else "",
            "audio_path": self._audio_source,
            "audio_start": self.audio_start_var.get() if hasattr(self, "audio_start_var") else "",
            "audio_stop": self.audio_stop_var.get() if hasattr(self, "audio_stop_var") else "",
            "audio_name": self.audio_name_var.get() if hasattr(self, "audio_name_var") else "",
            "audio_type": self.audio_type_var.get() if hasattr(self, "audio_type_var") else "MP3",
            "audio_quality": self.audio_quality_var.get() if hasattr(self, "audio_quality_var") else "",
            "audio_folder": self.audio_folder_var.get() if hasattr(self, "audio_folder_var") else "",
            "audio_times_touched": self._audio_times_touched,
            "audio_folder_custom": self._audio_folder_custom,
            "audio_duration": self._audio_duration,
            "convert_path": self.convert_video_var.get() if hasattr(self, "convert_video_var") else self._convert_source,
            "convert_preset": self.convert_preset_var.get() if hasattr(self, "convert_preset_var") else RETRO_TV,
            "convert_quality": self.convert_quality_var.get() if hasattr(self, "convert_quality_var") else KEEP_SOURCE_BITRATE,
            "convert_qmin": self.convert_qmin_var.get() if hasattr(self, "convert_qmin_var") else "2",
            "convert_max_rate": self.convert_max_rate_var.get() if hasattr(self, "convert_max_rate_var") else "8000 kb/s",
            "convert_audio_rate": "192 kb/s",
            "convert_output_dir": (
                self.convert_output_dir_var.get()
                if hasattr(self, "convert_output_dir_var")
                else self.settings.convert_output_dir
            ),
            "convert_start": self.convert_start_var.get() if hasattr(self, "convert_start_var") else "0:00",
            "convert_end": self.convert_end_var.get() if hasattr(self, "convert_end_var") else "",
            "convert_times_touched": self._convert_times_touched,
            "convert_duration": self._convert_duration,
        }

    def _restore_view(self, snapshot: dict[str, object]) -> None:
        url = str(snapshot.get("url") or "")
        self.url_entry.set(url)
        mode = str(snapshot.get("mode") or "Single video")
        if mode in {"Single video", "Entire channel"}:
            self.mode_button.set(mode)
        self._channel_ready = False
        sort_label = snapshot.get("channel_sort")
        if isinstance(sort_label, str) and sort_label in {"Newest first", "Oldest first"}:
            self.channel_sort_button.set(sort_label)
        batch_text = snapshot.get("channel_batch")
        if isinstance(batch_text, str):
            self.channel_batch_var.set(batch_text)
        self._channel_ready = True
        self._sync_channel_options()
        self._on_url_changed()
        tab = str(snapshot.get("tab") or "Download")
        if tab in {"Download", "Reprocess", "Extract Audio", "Convert"}:
            self.tabs.set(tab)
        self._restore_audio(snapshot)
        self._restore_convert(snapshot)
        self._replace_textbox(self.log, str(snapshot.get("log") or ""), _log_tag)
        if snapshot.get("history_placeholder"):
            self._history_placeholder = True
        else:
            self._history_placeholder = False
            self._replace_textbox(self.history, str(snapshot.get("history") or ""), _history_tag)
        if self._last_progress is not None:
            self._show_progress(self._last_progress)
        if self._ffmpeg_status is not None:
            text, ok = self._ffmpeg_status
            self._show_ffmpeg(text, ok)

    def _replace_textbox(
        self,
        widget: ctk.CTkTextbox,
        text: str,
        tag_for: Callable[[str], str | None],
    ) -> None:
        inner = getattr(widget, "_textbox", widget)
        inner.delete("1.0", "end")
        if text.endswith("\n"):
            text = text[:-1]
        if not text:
            return
        lines = text.split("\n")
        for index, line in enumerate(lines):
            chunk = line if index == len(lines) - 1 else line + "\n"
            tag = tag_for(line)
            if tag:
                inner.insert("end", chunk, tag)
            else:
                inner.insert("end", chunk)
        inner.see("end")


def _textbox_text(widget: ctk.CTkTextbox) -> str:
    inner = getattr(widget, "_textbox", widget)
    return inner.get("1.0", "end-1c")


def _history_tag(line: str) -> str:
    if line.startswith("Saved") and "   (" in line:
        return "warn"
    if line.startswith("Saved"):
        return "ok"
    if line.startswith("Skipped"):
        return "skip"
    if line.startswith("Stopped"):
        return "warn"
    if line.startswith("Failed"):
        return "err"
    return "muted"


def _log_tag(line: str) -> str | None:
    if line in {"Ready.", "Log cleared."}:
        return "muted"
    return None


def _format_result(result: VideoResult) -> tuple[str, str]:
    if result.status == "saved":
        return f"Saved    {result.title}", "ok"
    if result.status == "no_captions":
        note = result.message or "no captions"
        if note == "No captions available":
            note = "no captions"
        if len(note) > 120:
            note = note[:117] + "..."
        return f"Saved    {result.title}   ({note})", "warn"
    if result.status == "skipped":
        extra = f"   ({result.message})" if result.message else ""
        return f"Skipped  {result.title}{extra}", "skip"
    if result.status == "cancelled":
        return f"Stopped  {result.title}", "warn"
    detail = f" — {result.message}" if result.message else ""
    return f"Failed   {result.title}{detail}", "err"


class SettingsDialog(ctk.CTkToplevel):
    def __init__(self, master: App, settings: Settings, on_save) -> None:
        super().__init__(master)
        self._on_save = on_save
        self.title("Settings")
        self.minsize(640, 560)
        self.transient(master)
        self.grab_set()
        _center(self, 700, 680)
        self._build(settings)
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.after(50, self.lift)
        self.after(80, self.focus_force)

    def _build(self, settings: Settings) -> None:
        self._ui = theme_for(settings.theme)
        self.font_body = ctk.CTkFont(family=self._ui.font, size=13)
        self.font_small = ctk.CTkFont(family=self._ui.font, size=12)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        scroll = ctk.CTkScrollableFrame(self)
        scroll.grid(row=0, column=0, sticky="nsew", padx=16, pady=(16, 8))

        ctk.CTkLabel(
            scroll,
            text="Choose where files go and how videos are downloaded. "
            "Highest available is the default quality.",
            font=self.font_small,
            wraplength=620,
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=8, pady=(4, 8))

        self.video_dir = tk.StringVar(value=settings.video_dir)
        self.transcript_dir = tk.StringVar(value=settings.transcript_dir)
        self.cookies_file = tk.StringVar(value=settings.cookies_file)
        self.channel_limit = tk.StringVar(value=str(settings.channel_limit))
        self.quality = tk.StringVar(value=quality_label(settings.quality))
        self.language = tk.StringVar(value=language_label(settings.language))
        self.transcript_source = tk.StringVar(
            value=transcript_source_label(settings.transcript_source)
        )
        self.whisper_model = tk.StringVar(value=whisper_model_label(settings.whisper_model))
        self.detect_speakers = tk.IntVar(value=1 if settings.detect_speakers else 0)
        self.speaker_count = tk.StringVar(value=str(settings.speaker_count))
        self.appearance = tk.StringVar(value=appearance_label(settings.appearance))
        self.prefer_manual = tk.IntVar(value=1 if settings.prefer_manual else 0)
        self.allow_auto = tk.IntVar(value=1 if settings.allow_auto_captions else 0)
        self.organize = tk.IntVar(value=1 if settings.organize_by_channel else 0)
        self.skip_existing = tk.IntVar(value=1 if settings.skip_existing else 0)

        self._section(scroll, "Video folder")
        self._dir_row(scroll, self.video_dir, self._browse_video)
        self._section(scroll, "Transcript folder")
        self._dir_row(
            scroll,
            self.transcript_dir,
            self._browse_transcript,
            extra=("Same as videos", self._same_folder),
        )
        self._section(scroll, "Download quality")
        ctk.CTkOptionMenu(
            scroll,
            values=[label for _key, label in QUALITY_OPTIONS],
            variable=self.quality,
            font=self.font_body,
            width=280,
        ).pack(anchor="w", padx=8, pady=4)
        self._section(scroll, "Transcripts")
        ctk.CTkOptionMenu(
            scroll,
            values=[label for _key, label in TRANSCRIPT_SOURCE_OPTIONS],
            variable=self.transcript_source,
            font=self.font_body,
            width=320,
            command=self._show_transcript_source,
        ).pack(anchor="w", padx=8, pady=4)
        self.source_help = ctk.CTkLabel(
            scroll,
            text="",
            font=self.font_small,
            text_color=self._ui.muted,
            wraplength=620,
            justify="left",
            anchor="w",
        )
        self.source_help.pack(fill="x", padx=8, pady=(0, 4))
        self.captions_frame = ctk.CTkFrame(scroll, fg_color="transparent")
        self._switch(self.captions_frame, "Prefer manual captions", self.prefer_manual)
        self._switch(
            self.captions_frame,
            "Use auto-generated captions when manual ones are missing",
            self.allow_auto,
        )
        self.local_frame = ctk.CTkFrame(scroll, fg_color="transparent")
        ctk.CTkLabel(
            self.local_frame,
            text="Speech model",
            font=self.font_body,
            anchor="w",
        ).pack(fill="x", padx=8, pady=(4, 2))
        ctk.CTkOptionMenu(
            self.local_frame,
            values=[label for _key, label in WHISPER_MODEL_OPTIONS],
            variable=self.whisper_model,
            font=self.font_body,
            width=280,
        ).pack(anchor="w", padx=8, pady=4)
        ctk.CTkLabel(
            self.local_frame,
            text="Base is the default. Larger models are slower and more accurate. "
            "The model stays on this computer after the first download.",
            font=self.font_small,
            text_color=self._ui.muted,
            wraplength=620,
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=8, pady=(0, 4))
        self._source_anchor = ctk.CTkFrame(scroll, fg_color="transparent", height=1)
        self._source_anchor.pack(fill="x")
        self._show_transcript_source()

        self._section(scroll, "Transcript language")
        ctk.CTkOptionMenu(
            scroll,
            values=[label for _key, label in LANGUAGE_OPTIONS],
            variable=self.language,
            font=self.font_body,
            width=280,
        ).pack(anchor="w", padx=8, pady=4)
        ctk.CTkLabel(
            scroll,
            text="Used for YouTube captions and for local transcription. "
            "Best available lets the local model detect the spoken language, "
            "and for captions it prefers the original spoken language.",
            font=self.font_small,
            text_color=self._ui.muted,
            wraplength=620,
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=8, pady=(0, 4))
        self._switch(scroll, "Detect multiple speakers", self.detect_speakers)
        count_row = ctk.CTkFrame(scroll, fg_color="transparent")
        count_row.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(count_row, text="Number of speakers", font=self.font_body).pack(side="left")
        ctk.CTkOptionMenu(
            count_row,
            values=[str(number) for number in range(SPEAKER_COUNT_MIN, SPEAKER_COUNT_MAX + 1)],
            variable=self.speaker_count,
            width=80,
            font=self.font_body,
        ).pack(side="left", padx=(8, 0))
        ctk.CTkLabel(
            scroll,
            text="Used when a transcript is made on this computer, including Reprocess. "
            "The model labels this many voices instead of guessing. "
            "Names for those voices are on the Reprocess tab. "
            "YouTube caption downloads ignore this switch.",
            font=self.font_small,
            text_color=self._ui.muted,
            wraplength=620,
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=8, pady=(0, 4))

        self._switch(scroll, "Put each channel in its own folder", self.organize)
        self._switch(scroll, "Skip videos that are already downloaded", self.skip_existing)

        self._section(scroll, "Channel download limit")
        limit_row = ctk.CTkFrame(scroll, fg_color="transparent")
        limit_row.pack(fill="x", padx=8, pady=4)
        ctk.CTkEntry(limit_row, textvariable=self.channel_limit, width=80, font=self.font_body).pack(
            side="left"
        )
        ctk.CTkLabel(
            limit_row,
            text="Used when At a time on the Download tab is 0. "
            "0 here downloads every video that is not already saved.",
            font=self.font_small,
            text_color=self._ui.muted,
        ).pack(side="left", padx=10)

        self._section(scroll, "Theme")
        self.theme = tk.StringVar(value=theme_for(settings.theme).key)
        for spec in THEMES:
            row = ctk.CTkFrame(scroll, fg_color="transparent")
            row.pack(fill="x", padx=8, pady=2)
            swatch = ctk.CTkFrame(
                row,
                width=18,
                height=18,
                corner_radius=0 if spec.card_radius == 0 else 4,
                fg_color=spec.swatch,
                border_width=0,
            )
            swatch.pack(side="left", padx=(4, 10))
            swatch.pack_propagate(False)
            ctk.CTkRadioButton(
                row,
                text=spec.label,
                variable=self.theme,
                value=spec.key,
                font=self.font_body,
                width=140,
            ).pack(side="left")
            ctk.CTkLabel(
                row,
                text=spec.blurb,
                font=self.font_small,
                text_color=self._ui.muted,
                anchor="w",
            ).pack(side="left", padx=(8, 0))
        ctk.CTkLabel(
            scroll,
            text="The window updates when you save. Mainframe and Amber stay dark.",
            font=self.font_small,
            text_color=self._ui.muted,
            wraplength=620,
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=8, pady=(0, 4))

        self._section(scroll, "Appearance")
        ctk.CTkOptionMenu(
            scroll,
            values=[label for _key, label in APPEARANCE_OPTIONS],
            variable=self.appearance,
            font=self.font_body,
            width=280,
        ).pack(anchor="w", padx=8, pady=4)
        ctk.CTkLabel(
            scroll,
            text="Light, dark, or the Windows setting. Mainframe and Amber stay dark either way.",
            font=self.font_small,
            text_color=self._ui.muted,
            wraplength=620,
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=8, pady=(0, 4))

        self._section(scroll, "Cookies file (optional)")
        self._dir_row(
            scroll,
            self.cookies_file,
            self._browse_cookies,
            browse_text="Browse",
            extra=("Clear", self._clear_cookies),
        )
        ctk.CTkLabel(
            scroll,
            text="A Netscape cookies.txt file lets yt-dlp download videos that require "
            "you to be signed in. Leave this empty for public videos.",
            font=self.font_small,
            text_color=self._ui.muted,
            wraplength=620,
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=8, pady=(0, 8))

        self.error_label = ctk.CTkLabel(
            self, text="", font=self.font_small, text_color=self._ui.error, anchor="w"
        )
        self.error_label.grid(row=1, column=0, sticky="ew", padx=24)

        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.grid(row=2, column=0, sticky="e", padx=16, pady=(4, 16))
        ctk.CTkButton(
            buttons,
            text="Cancel",
            width=100,
            fg_color="transparent",
            border_width=1,
            command=self.destroy,
        ).pack(side="left", padx=6)
        ctk.CTkButton(buttons, text="Save", width=100, command=self._save).pack(side="left")

    def _show_transcript_source(self, _value: str | None = None) -> None:
        if not hasattr(self, "captions_frame"):
            return
        local = (
            _key_for(TRANSCRIPT_SOURCE_OPTIONS, self.transcript_source.get(), "captions")
            == "local"
        )
        self.captions_frame.pack_forget()
        self.local_frame.pack_forget()
        frame = self.local_frame if local else self.captions_frame
        frame.pack(fill="x", before=self._source_anchor)
        if local:
            _text, ready = local_transcription_status()
            text = (
                "After the video file is saved, a speech model on this computer "
                "writes the transcript. YouTube captions are not downloaded."
            )
            if not ready:
                text += (
                    " The speech package is not installed yet. From the app folder run "
                    ".\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt"
                )
        else:
            text = (
                "Download the transcript from YouTube. "
                "Manual captions are used when they exist."
            )
        self.source_help.configure(text=text)

    def _section(self, parent: ctk.CTkScrollableFrame, text: str) -> None:
        ctk.CTkLabel(
            parent,
            text=text,
            font=ctk.CTkFont(family=self._ui.font, size=13, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=8, pady=(14, 2))

    def _switch(self, parent: ctk.CTkScrollableFrame, text: str, variable: tk.IntVar) -> None:
        ctk.CTkSwitch(
            parent,
            text=text,
            variable=variable,
            onvalue=1,
            offvalue=0,
            font=self.font_body,
        ).pack(anchor="w", padx=8, pady=6)

    def _dir_row(
        self,
        parent: ctk.CTkScrollableFrame,
        variable: tk.StringVar,
        browse,
        extra: tuple[str, Callable] | None = None,
        browse_text: str = "Browse",
    ) -> None:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=4)
        ctk.CTkEntry(row, textvariable=variable, font=self.font_body).pack(
            side="left", fill="x", expand=True
        )
        ctk.CTkButton(row, text=browse_text, width=90, command=browse).pack(side="left", padx=(8, 0))
        if extra:
            label, command = extra
            ctk.CTkButton(row, text=label, width=120, command=command).pack(side="left", padx=(8, 0))

    def _browse_video(self) -> None:
        self._browse_dir(self.video_dir, "Video folder")

    def _browse_transcript(self) -> None:
        self._browse_dir(self.transcript_dir, "Transcript folder")

    def _browse_dir(self, variable: tk.StringVar, title: str) -> None:
        current = variable.get().strip() or os.path.expanduser("~")
        chosen = filedialog.askdirectory(title=title, initialdir=_existing_dir(current), parent=self)
        if chosen:
            variable.set(chosen)

    def _browse_cookies(self) -> None:
        current = self.cookies_file.get().strip()
        initial = _existing_dir(os.path.dirname(current) if current else os.path.expanduser("~"))
        chosen = filedialog.askopenfilename(
            title="Cookies file",
            initialdir=initial,
            filetypes=[("Text and cookies", "*.txt"), ("All files", "*.*")],
            parent=self,
        )
        if chosen:
            self.cookies_file.set(chosen)

    def _same_folder(self) -> None:
        self.transcript_dir.set(self.video_dir.get())

    def _clear_cookies(self) -> None:
        self.cookies_file.set("")

    def _save(self) -> None:
        video_dir = self.video_dir.get().strip()
        transcript_dir = self.transcript_dir.get().strip()
        if not video_dir or not transcript_dir:
            self.error_label.configure(text="Both folders are required.")
            return
        video_dir = os.path.abspath(os.path.expanduser(video_dir))
        transcript_dir = os.path.abspath(os.path.expanduser(transcript_dir))
        for label, path in (("video folder", video_dir), ("transcript folder", transcript_dir)):
            try:
                os.makedirs(path, exist_ok=True)
            except OSError as exc:
                self.error_label.configure(text=f"Could not use the {label}: {exc}")
                return
        try:
            limit = int(self.channel_limit.get().strip() or "0")
        except ValueError:
            self.error_label.configure(text="Channel limit must be a whole number. Use 0 for all videos.")
            return
        if limit < 0 or limit > 5000:
            self.error_label.configure(text="Channel limit must be between 0 and 5000.")
            return
        cookies = self.cookies_file.get().strip()
        if cookies and not os.path.isfile(cookies):
            self.error_label.configure(text="The cookies file does not exist.")
            return
        quality = _key_for(QUALITY_OPTIONS, self.quality.get(), "highest")
        language = _key_for(LANGUAGE_OPTIONS, self.language.get(), "en")
        transcript_source = _key_for(
            TRANSCRIPT_SOURCE_OPTIONS, self.transcript_source.get(), "captions"
        )
        whisper_model = _key_for(WHISPER_MODEL_OPTIONS, self.whisper_model.get(), "base")
        appearance = _key_for(APPEARANCE_OPTIONS, self.appearance.get(), "dark")
        theme = theme_for(self.theme.get()).key
        speaker_count = _as_speaker_count(self.speaker_count.get())
        master = self.master
        typed_names = master.speaker_name_values() if hasattr(master, "speaker_name_values") else []
        if hasattr(master, "channel_sort_value"):
            channel_sort = master.channel_sort_value()
            typed_batch = master.channel_batch_value()
            channel_batch = master.settings.channel_batch if typed_batch < 0 else typed_batch
        else:
            channel_sort = "desc"
            channel_batch = 0
        settings = Settings(
            video_dir=video_dir,
            transcript_dir=transcript_dir,
            quality=quality,
            language=language,
            transcript_source=transcript_source,
            whisper_model=whisper_model,
            detect_speakers=bool(self.detect_speakers.get()),
            speaker_count=speaker_count,
            speaker_names=_as_speaker_names(typed_names, speaker_count),
            prefer_manual=bool(self.prefer_manual.get()),
            allow_auto_captions=bool(self.allow_auto.get()),
            organize_by_channel=bool(self.organize.get()),
            skip_existing=bool(self.skip_existing.get()),
            channel_limit=limit,
            channel_sort=channel_sort,
            channel_batch=channel_batch,
            appearance=appearance,
            theme=theme,
            cookies_file=cookies,
            last_url=master.settings.last_url if isinstance(master, App) else "",
            url_history=list(master.settings.url_history) if isinstance(master, App) else [],
            convert_output_dir=(
                master.convert_output_dir_var.get()
                if isinstance(master, App) and hasattr(master, "convert_output_dir_var")
                else master.settings.convert_output_dir if isinstance(master, App) else ""
            ),
        )
        self._on_save(settings)
        self.destroy()


def _key_for(options: list[tuple[str, str]], label: str, default: str) -> str:
    for key, option_label in options:
        if option_label == label:
            return key
    return default


def _existing_dir(path: str) -> str:
    path = path or os.path.expanduser("~")
    if os.path.isdir(path):
        return path
    parent = os.path.dirname(path)
    if parent and os.path.isdir(parent):
        return parent
    return os.path.expanduser("~")


def main() -> None:
    app = App()
    app.mainloop()
