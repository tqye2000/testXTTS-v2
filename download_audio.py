"""Download audio from a YouTube URL and save it as a WAV file, along with
any available captions (manual or auto-generated) as SRT files. If the video
has no caption tracks, the audio is transcribed with Whisper into an SRT file.

Usage:
    python download_audio.py <youtube_url> [output_name] [whisper_language]

Requires the `yt-dlp` and `openai-whisper` packages:
    pip install yt-dlp openai-whisper

Uses FFmpeg from PATH, D:/Tools/ffmpeg/bin, or the bundled tools directory
to perform the audio extraction/conversion.
"""

import os
import shutil
import sys

_BUNDLED_FFMPEG_BIN = os.path.join(
    os.path.dirname(__file__),
    "tools",
    "ffmpeg-n7.1-latest-win64-gpl-shared-7.1",
    "bin",
)
_FFMPEG_CANDIDATES = (
    _BUNDLED_FFMPEG_BIN,
    r"D:\Tools\ffmpeg\bin",
)
_FFMPEG_BIN = next(
    (
        path
        for path in _FFMPEG_CANDIDATES
        if all(
            os.path.isfile(os.path.join(path, executable))
            for executable in ("ffmpeg.exe", "ffprobe.exe")
        )
    ),
    _BUNDLED_FFMPEG_BIN,
)
if os.path.isdir(_FFMPEG_BIN):
    os.add_dll_directory(_FFMPEG_BIN)
    os.environ["PATH"] = _FFMPEG_BIN + os.pathsep + os.environ.get("PATH", "")

# Ensure a valid CA certificate bundle is available so HTTPS verification works.
# On Windows, Python often can't locate system root certificates, which causes
# "CERTIFICATE_VERIFY_FAILED" errors. This is especially common behind corporate
# SSL-inspecting proxies whose root CA lives only in the Windows cert store.
# `truststore` makes Python's ssl module use the native OS trust store.
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    # Fall back to certifi's bundled roots if truststore isn't available.
    try:
        import certifi

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
    except ImportError:
        pass

from yt_dlp import YoutubeDL

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data", "voice_samples")


def download_audio(
    url: str,
    output_name: str = None,
    output_dir: str = OUTPUT_DIR,
    caption_langs: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Download the audio track of a YouTube video as WAV, plus captions if available.

    Args:
        url: The YouTube video URL.
        output_name: Optional output filename (without extension). Defaults to the video title.
        output_dir: Directory to save the resulting files in.
        caption_langs: Caption language codes to fetch (yt-dlp patterns allowed). Defaults to ["en"].

    Returns:
        A tuple of (WAV file path, list of saved SRT caption file paths).
    """
    bundled_ffmpeg = all(
        os.path.isfile(os.path.join(_FFMPEG_BIN, executable))
        for executable in ("ffmpeg.exe", "ffprobe.exe")
    )
    system_ffmpeg = shutil.which("ffmpeg") and shutil.which("ffprobe")
    if not bundled_ffmpeg and not system_ffmpeg:
        raise RuntimeError(
            "FFmpeg and ffprobe are required to convert audio to WAV. Install "
            "FFmpeg and add its bin directory to PATH, or place the binaries "
            "in tools/ffmpeg-n7.1-latest-win64-gpl-shared-7.1/bin or "
            "D:\\Tools\\ffmpeg\\bin."
        )

    os.makedirs(output_dir, exist_ok=True)

    outtmpl = os.path.join(output_dir, (output_name or "%(title)s") + ".%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            },
            {
                "key": "FFmpegSubtitlesConvertor",
                "format": "srt",
            },
        ],
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": caption_langs or ["en"],
        "subtitlesformat": "srt/vtt/best",
        "ffmpeg_location": _FFMPEG_BIN if bundled_ffmpeg else None,
        "noplaylist": True,
    }

    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        base_name = os.path.splitext(os.path.basename(ydl.prepare_filename(info)))[0]
        wav_path = os.path.join(output_dir, base_name + ".wav")

    caption_paths = sorted(
        os.path.join(output_dir, f)
        for f in os.listdir(output_dir)
        if f.startswith(base_name + ".") and f.endswith(".srt")
    )

    return wav_path, caption_paths


def transcribe_to_srt(wav_path: str, model_name: str = "turbo", language: str | None = None) -> str:
    """Transcribe a WAV file with Whisper and save timed subtitles next to it as .srt."""
    import whisper
    from whisper.utils import get_writer

    model = whisper.load_model(model_name)
    result = model.transcribe(
        wav_path,
        language=language,
        # Stops one hallucinated line (e.g. over intro music) from repeating for the whole file.
        condition_on_previous_text=False,
        verbose=False,
    )
    if result.get("language") == "zh":
        from opencc import OpenCC

        # Whisper mixes Traditional and Simplified characters; normalise to Simplified.
        to_simplified = OpenCC("t2s")
        for segment in result["segments"]:
            segment["text"] = to_simplified.convert(segment["text"])
    get_writer("srt", os.path.dirname(wav_path))(result, wav_path)
    return os.path.splitext(wav_path)[0] + ".srt"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python download_audio.py <youtube_url> [output_name] [whisper_language]")
        sys.exit(1)

    youtube_url = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else None
    whisper_language = sys.argv[3] if len(sys.argv) > 3 else None

    try:
        saved_path, captions = download_audio(youtube_url, name)
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
    print(f"Audio downloaded and saved to: {saved_path}")
    if captions:
        print("Captions saved to:")
        for caption in captions:
            print(f"  {caption}")
    else:
        print("No captions available; transcribing audio with Whisper...")
        srt_path = transcribe_to_srt(saved_path, language=whisper_language)
        print(f"Whisper subtitles saved to: {srt_path}")
