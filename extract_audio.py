"""Extract a section of an audio file between a start and end time.

Usage:
    python extract_audio.py <input_audio> <start> <end> [output_name]

Times may be given as seconds (e.g. 12.5) or as HH:MM:SS(.ms) / MM:SS.
Examples:
    python extract_audio.py liu_1.wav 30 90 liu_clip.wav
    python extract_audio.py liu_1.wav 00:00:30 00:01:30

Uses FFmpeg from PATH, D:/Tools/ffmpeg/bin, or the bundled tools directory
to perform the extraction (no re-encoding, so it's fast and lossless).
"""

import os
import shutil
import subprocess
import sys

_BUNDLED_FFMPEG_BIN = os.path.join(
    os.path.dirname(__file__),
    "tools",
    "ffmpeg-n7.1-latest-win64-gpl-shared-7.1",
    "bin",
)
_FFMPEG_BIN = next(
    (
        path
        for path in (_BUNDLED_FFMPEG_BIN, r"D:\Tools\ffmpeg\bin")
        if os.path.isfile(os.path.join(path, "ffmpeg.exe"))
    ),
    None,
)
if _FFMPEG_BIN:
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_FFMPEG_BIN)
    os.environ["PATH"] = _FFMPEG_BIN + os.pathsep + os.environ.get("PATH", "")

_FFMPEG_EXE = (
    os.path.join(_FFMPEG_BIN, "ffmpeg.exe")
    if _FFMPEG_BIN
    else shutil.which("ffmpeg") or "ffmpeg"
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data", "voice_samples")


def parse_time(value: str) -> float:
    """Parse a time string into seconds.

    Accepts plain seconds ("12.5") or colon-separated forms
    ("SS", "MM:SS", "HH:MM:SS"), optionally with fractional seconds.
    """
    value = value.strip()
    parts = value.split(":")
    try:
        parts = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"Invalid time value: {value!r}")

    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + part
    return seconds


def extract_section(
    input_path: str,
    start: str,
    end: str,
    output_name: str = None,
    output_dir: str = OUTPUT_DIR,
) -> str:
    """Extract the audio between ``start`` and ``end`` into a new file.

    Args:
        input_path: Path to the source audio file. If not absolute and not
            found as given, it is looked up inside ``output_dir``.
        start: Start time (seconds or HH:MM:SS).
        end: End time (seconds or HH:MM:SS).
        output_name: Optional output filename. Defaults to
            ``<input>_<start>-<end>.wav``.
        output_dir: Directory to save the resulting file in.

    Returns:
        The absolute path to the saved audio section.
    """
    if not os.path.isfile(input_path):
        candidate = os.path.join(output_dir, input_path)
        if os.path.isfile(candidate):
            input_path = candidate
        else:
            raise FileNotFoundError(f"Input audio file not found: {input_path}")

    start_sec = parse_time(start)
    end_sec = parse_time(end)
    if end_sec <= start_sec:
        raise ValueError("End time must be greater than start time.")
    duration = end_sec - start_sec

    os.makedirs(output_dir, exist_ok=True)

    if output_name:
        base = output_name
    else:
        stem = os.path.splitext(os.path.basename(input_path))[0]
        base = f"{stem}_{start_sec:g}-{end_sec:g}.wav"
    output_path = os.path.join(output_dir, base)

    ffmpeg = _FFMPEG_EXE if os.path.isfile(_FFMPEG_EXE) else "ffmpeg"
    cmd = [
        ffmpeg,
        "-y",
        "-ss", f"{start_sec}",
        "-i", input_path,
        "-t", f"{duration}",
        "-c", "copy",
        output_path,
    ]

    subprocess.run(cmd, check=True)
    return output_path


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python extract_audio.py <input_audio> <start> <end> [output_name]")
        sys.exit(1)

    input_audio = sys.argv[1]
    start_time = sys.argv[2]
    end_time = sys.argv[3]
    name = sys.argv[4] if len(sys.argv) > 4 else None

    saved_path = extract_section(input_audio, start_time, end_time, name)
    print(f"Audio section saved to: {saved_path}")
