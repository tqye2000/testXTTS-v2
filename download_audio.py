"""Download audio from a YouTube URL and save it as a WAV file.

Usage:
    python download_audio.py <youtube_url> [output_name]

Requires the `yt-dlp` package:
    pip install yt-dlp

Uses the bundled FFmpeg binaries in tools/ffmpeg-n7.1-latest-win64-gpl-shared-7.1
to perform the audio extraction/conversion.
"""

import os
import sys

_FFMPEG_BIN = os.path.join(
    os.path.dirname(__file__),
    "tools",
    "ffmpeg-n7.1-latest-win64-gpl-shared-7.1",
    "bin",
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


def download_audio(url: str, output_name: str = None, output_dir: str = OUTPUT_DIR) -> str:
    """Download the audio track of a YouTube video and save it as a WAV file.

    Args:
        url: The YouTube video URL.
        output_name: Optional output filename (without extension). Defaults to the video title.
        output_dir: Directory to save the resulting WAV file in.

    Returns:
        The absolute path to the saved WAV file.
    """
    os.makedirs(output_dir, exist_ok=True)

    outtmpl = os.path.join(output_dir, (output_name or "%(title)s") + ".%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
        "ffmpeg_location": _FFMPEG_BIN if os.path.isdir(_FFMPEG_BIN) else None,
        "noplaylist": True,
    }

    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        base_name = output_name or info.get("title", "audio")
        wav_path = os.path.join(output_dir, base_name + ".wav")

    return wav_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python download_audio.py <youtube_url> [output_name]")
        sys.exit(1)

    youtube_url = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else None

    saved_path = download_audio(youtube_url, name)
    print(f"Audio downloaded and saved to: {saved_path}")
