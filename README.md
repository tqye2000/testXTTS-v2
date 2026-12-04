# TestXTTS-v2

Voice cloning / text-to-speech experiments using [Coqui XTTS-v2](https://huggingface.co/coqui/XTTS-v2).

## Setup

1. Create and activate a virtual environment (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
   > `torch`/`torchaudio` are pinned to CUDA 12.8 builds. If your GPU/CUDA setup differs, install the matching build from https://pytorch.org/get-started/locally/ instead.
3. Place the XTTS-v2 model files in `models/XTTS-v2/` (`config.json`, `model.pth`, `vocab.json`, etc.).

Audio downloading and conversion requires FFmpeg and ffprobe. Install FFmpeg and
make sure its `bin` directory is on `PATH`, or place the binaries in
`tools/ffmpeg-n7.1-latest-win64-gpl-shared-7.1/bin/`. The YouTube downloader
also detects an installation at `D:\Tools\ffmpeg\bin\`.

## Project layout

| Path | Purpose |
|---|---|
| [test_xtts.py](test_xtts.py) | Main script: loads the XTTS-v2 model and synthesizes speech from text using a cloned reference voice. |
| [streamlit_app.py](streamlit_app.py) | Streamlit UI for uploading reference clips, entering text, and generating downloadable audio. |
| [download_audio.py](download_audio.py) | Downloads audio from a YouTube URL as a WAV file (for building reference voice samples), plus timed subtitles as `.srt` — from YouTube's caption tracks if available, otherwise transcribed with Whisper. |
| [extract_audio.py](extract_audio.py) | Cuts a start/end section out of an audio file (for trimming reference clips). |
| `data/voice_samples/` | Reference voice `.wav` clips used for cloning. |
| `data/` | Synthesized output `.wav` files. |
| `models/XTTS-v2/` | XTTS-v2 model checkpoint and config. |
| `tools/ffmpeg-*/` | Bundled FFmpeg binaries, used for audio IO/conversion on Windows. |

## Usage

Run the synthesis script:
```powershell
python .\test_xtts.py
```

Run the Streamlit app:
```powershell
python -m streamlit run .\streamlit_app.py
```

The UI accepts one or more WAV reference clips, pasted text, and a few XTTS-v2 tuning controls. Generated output is saved under `data/` with a timestamped filename, then shown in the app for playback and download. English and Chinese are the initial language options.

Edit the `zw_text`, `speaker_wav`, and `language` values in [test_xtts.py](test_xtts.py) to change the input text and target voice. Key `synthesize()` options:

- `speaker_wav` — path (or list of paths) to reference audio for voice cloning.
- `language` — language code of the input text (e.g. `"en"`, `"zh"`).
- `gpt_cond_len` / `gpt_cond_chunk_len` / `max_ref_len` — how much reference audio is used for voice conditioning (more = better voice similarity, up to a point).
- `speed` — playback tempo multiplier (1.0 = normal).
- `temperature` / `top_k` / `top_p` — sampling randomness (lower = more consistent/closer to reference voice).

For the Streamlit app, upload WAV files only. The app uses the same XTTS-v2 model files in `models/XTTS-v2/` and requires a CUDA-capable GPU, matching the command-line script.

To build your own reference clips:
```powershell
python .\download_audio.py <youtube_url> raw_audio
python .\extract_audio.py raw_audio.wav 00:00:30 00:01:00 my_voice_clip.wav
```

### Subtitles

`download_audio.py` also saves timed subtitles next to the WAV in `data/voice_samples/`:

- If the video has YouTube caption tracks (manual or auto-generated), they are saved as `<name>.<lang>.srt`. English is fetched by default; pass `caption_langs` (e.g. `["zh.*"]`) to `download_audio()` for other languages.
- If there are no caption tracks (e.g. subtitles burned into the video), the audio is transcribed with [Whisper](https://github.com/openai/whisper) (`turbo` model, GPU) into `<name>.srt`. The model (~1.5 GB) is downloaded on first use.

Whisper auto-detects the language, but can misdetect it over intro music, so pass the language code as the third argument:
```powershell
python .\download_audio.py <youtube_url> raw_audio zh
```

Chinese transcripts are converted to Simplified characters. Expect rough results for regional dialects, and occasional hallucinated lines over music (e.g. "字幕志愿者 …").
