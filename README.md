# Smart Downloader

Desktop app that saves a YouTube video and a plain-text transcript, or every video on a channel or playlist. The Extract Audio tab copies a time range from a downloaded video into an MP3, M4A, WAV, FLAC, or Opus file. The Convert tab writes a Retro_TV MPEG-2 file from a video you choose, or from every video in a folder. The URL box opens with the last YouTube link you used, and the arrow beside it lists every link you have entered. While a download or transcript is running, the window shows CPU and GPU speedometers beside the processing speed and an estimate of when the work will finish.

Videos and transcripts can go in different folders. Quality defaults to the highest resolution available. Files are named `Title - VideoId` so a later run can skip anything already downloaded. Videos are saved as MP4 and may use a modern codec such as AV1. If the Movies app cannot open one, install Microsoft's AV1 Video Extension or play it in VLC.

## Run

Requires Python 3.11 or newer.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Or:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

FFmpeg, speaker detection, and YouTube's helper programs run with no command window.

## What it stores

```
Videos\SmartDownloader\Channel Name\My Video - abcdefghijk.mp4
Documents\SmartDownloader\Transcripts\Channel Name\My Video - abcdefghijk.txt
```

Those folders are the defaults. Change them in Settings. A transcript looks like this:

```
Title: My Video
Channel: Channel Name
Video ID: abcdefghijk
URL: https://www.youtube.com/watch?v=abcdefghijk
Uploaded: 2024-01-15
Duration: 3:12
Captions: English (manual)

[00:00] First line of the transcript.
```

By default, captions come from YouTube. Manual captions are preferred. Auto-generated captions are used when that is all the video has. If a video has no captions, the video is still saved and the result list says so.

Settings can instead transcribe the video locally after the file is saved. That uses a speech model on this computer (faster-whisper) and does not download YouTube captions. The first local run downloads the model you picked. Base is the default.

**Detect multiple speakers** labels each local transcript line with a speaker name. The Speakers section under the tabs has the switch, the number of speakers, and a name box for each one. Two is the usual number for an interview. Speaker 1 is the first person who talks, and Speaker 2 is the next new voice. Leave a name blank to keep Speaker 1 and Speaker 2. Speaker detection uses sherpa-onnx on the CPU. The speech model still uses the GPU when one is available. The first run downloads the speaker models. A long video takes several minutes. The window stays responsive, and Cancel stops speaker detection. The log is the tall panel on the right.

The **Reprocess** tab rewrites the transcript for a video that is already on disk. The video is not downloaded again. Speaker names from the Speakers section are used when detection is on.

## Settings

- Video folder and transcript folder
- Quality: highest (default), 2160p, 1440p, 1080p, 720p, 480p, or 360p
- Transcript source: YouTube captions (default), or local transcription after the video is saved
- Speech model size for local transcription: Tiny, Base, Small, Medium, or Large
- Detect multiple speakers, for local transcripts and for Reprocess, plus a speaker count (default 2) and a name for each speaker
- Transcript language
- Channel folders, skip-already-downloaded, and a channel video limit (`0` means all remaining)
- Theme: Standard, Colorful, Mainframe, Amber, or Ocean. Mainframe and Amber stay dark.
- Optional Netscape `cookies.txt` for videos that require a signed-in YouTube session

Settings are saved in `%APPDATA%\SmartDownloader\settings.json`.

Channel and playlist downloads ask you to confirm the number of videos before they start. There is a one-second pause between videos.

While a channel list is loading, the log says `Reading the channel list, page 1` and so on. YouTube sends that list in pages. The video files start after the list is ready.

On the Download tab, **Entire channel** can sort newest or oldest and download a set number at a time. `0` downloads every video that is not already in the video folder. The next run skips those files and continues with the next set. A `smartdownloader-progress.json` file saved beside the videos keeps the channel list. Later runs read that saved list and check the newest videos for anything new. Which files are already downloaded still comes from the video folder. When **At a time** is `0`, the channel limit in Settings is used instead. Videos in that set download on one thread while transcripts are written on another, so the next video starts downloading while the previous transcript is still running.

## FFmpeg and Node.js

Highest quality is a separate video stream and audio stream merged into one `.mp4`. The app uses FFmpeg from your PATH when it is installed, and otherwise uses the FFmpeg binary installed with `imageio-ffmpeg`. Without either, it falls back to a single lower-quality file.

YouTube also needs a JavaScript runtime before the highest resolutions are available. Install [Node.js 22 or newer](https://nodejs.org) (or Deno 2.3+) and leave it on your PATH. The app picks it up automatically.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
