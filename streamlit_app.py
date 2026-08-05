import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models" / "XTTS-v2"
DATA_DIR = APP_DIR / "data"
FFMPEG_BIN = APP_DIR / "tools" / "ffmpeg-n7.1-latest-win64-gpl-shared-7.1" / "bin"


def register_ffmpeg_dlls() -> None:
    if FFMPEG_BIN.is_dir():
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(FFMPEG_BIN))
        os.environ["PATH"] = str(FFMPEG_BIN) + os.pathsep + os.environ.get("PATH", "")


register_ffmpeg_dlls()

import soundfile as sf
import streamlit as st
import torch
import numpy as np
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts


LANGUAGE_OPTIONS = {
    "English": "en",
    "Chinese": "zh",
}


def verify_runtime() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "XTTS-v2 requires a CUDA-capable GPU. No CUDA device was detected."
        )

    required_files = [
        "config.json",
        "model.pth",
        "vocab.json",
        "speakers_xtts.pth",
        "dvae.pth",
        "mel_stats.pth",
    ]
    missing_files = [name for name in required_files if not (MODEL_DIR / name).exists()]
    if missing_files:
        raise RuntimeError(
            "Missing XTTS model files: " + ", ".join(missing_files)
        )


@st.cache_resource(show_spinner=False)
def load_xtts_model(model_dir: str) -> Xtts:
    config = XttsConfig()
    config.load_json(str(Path(model_dir) / "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=model_dir, eval=True)
    model.cuda()
    return model


def copy_uploaded_files(uploaded_files, destination_dir: Path) -> list[Path]:
    copied_paths: list[Path] = []
    destination_dir.mkdir(parents=True, exist_ok=True)
    for index, uploaded_file in enumerate(uploaded_files, start=1):
        safe_name = Path(uploaded_file.name).name
        target_path = destination_dir / f"{index:02d}_{safe_name}"
        with target_path.open("wb") as target_file:
            target_file.write(uploaded_file.getbuffer())
        copied_paths.append(target_path)
    return copied_paths


def write_output_audio(audio_path: Path, audio_data) -> None:
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(audio_path), audio_data, 24000)


def split_text_at_sentence_stops(text: str) -> list[str]:
    normalized_text = re.sub(r"\r\n?", "\n", text.strip())
    segments = re.split(
        r"(?<=[。！？!?；;])|(?<=\.)(?=\s|$)|\n+",
        normalized_text,
    )
    return [segment.strip() for segment in segments if segment.strip()]


def synthesize_with_sentence_pauses(
    model: Xtts,
    text: str,
    reference_paths: list[Path],
    controls: dict[str, object],
):
    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
        audio_path=[str(path) for path in reference_paths],
        gpt_cond_len=controls["gpt_cond_len"],
        gpt_cond_chunk_len=controls["gpt_cond_chunk_len"],
        max_ref_length=controls["max_ref_len"],
        sound_norm_refs=controls["sound_norm_refs"],
    )

    segments = split_text_at_sentence_stops(text)
    pause_samples = int(24000 * controls["sentence_pause_ms"] / 1000)
    silence = np.zeros(pause_samples, dtype=np.float32)
    audio_segments = []

    for index, segment in enumerate(segments):
        outputs = model.inference(
            segment,
            controls["language"],
            gpt_cond_latent,
            speaker_embedding,
            enable_text_splitting=controls["enable_text_splitting"],
            temperature=controls["temperature"],
            repetition_penalty=controls["repetition_penalty"],
            speed=controls["speed"],
        )
        audio_segments.append(outputs["wav"])
        if index < len(segments) - 1 and pause_samples:
            audio_segments.append(silence)

    return np.concatenate(audio_segments)


def build_controls() -> dict[str, object]:
    with st.sidebar:
        st.header("Settings")
        language_name = st.selectbox("Language", list(LANGUAGE_OPTIONS.keys()))
        temperature = st.slider(
            "Temperature",
            0.05,
            1.0,
            0.65,
            0.05,
            help="Very low values can make the autoregressive decoder get stuck repeating phrases.",
        )
        repetition_penalty = st.slider(
            "Repetition penalty",
            1.0,
            15.0,
            10.0,
            0.5,
            help="Higher values discourage repeated sounds and text fragments.",
        )
        speed = st.slider("Speed", 0.5, 2.0, 1.0, 0.05)
        sentence_pause_ms = st.slider(
            "Sentence pause (ms)",
            0,
            1000,
            350,
            50,
            help="Adds real silence after sentence-ending punctuation.",
        )

        with st.expander("Advanced conditioning", expanded=True):
            gpt_cond_len = st.slider("GPT conditioning length (s)", 1, 30, 20)
            gpt_cond_chunk_len = st.slider("GPT chunk length (s)", 4, 12, 6)
            max_ref_len = st.slider("Maximum reference length (s)", 10, 30, 30)
            sound_norm_refs = st.checkbox("Normalize reference audio", value=True)
            enable_text_splitting = st.checkbox("Enable text splitting", value=True)

    return {
        "language": LANGUAGE_OPTIONS[language_name],
        "temperature": temperature,
        "repetition_penalty": repetition_penalty,
        "speed": speed,
        "sentence_pause_ms": sentence_pause_ms,
        "gpt_cond_len": gpt_cond_len,
        "gpt_cond_chunk_len": gpt_cond_chunk_len,
        "max_ref_len": max_ref_len,
        "sound_norm_refs": sound_norm_refs,
        "enable_text_splitting": enable_text_splitting,
    }


def render_previous_result() -> None:
    latest_output_path = st.session_state.get("latest_output_path")
    latest_audio_bytes = st.session_state.get("latest_audio_bytes")

    if not latest_output_path or not latest_output_path.exists() or not latest_audio_bytes:
        return

    st.subheader("Latest output")
    st.audio(latest_audio_bytes, format="audio/wav")
    st.download_button(
        label="Download generated WAV",
        data=latest_audio_bytes,
        file_name=latest_output_path.name,
        mime="audio/wav",
        use_container_width=True,
        key="latest_output_download",
    )
    st.markdown(f"Saved file: [{latest_output_path.name}]({latest_output_path.as_uri()})")
    st.caption(str(latest_output_path))


def main() -> None:
    st.set_page_config(page_title="XTTS-v2 Streamlit Voice App", layout="wide")
    st.title("XTTS-v2 Voice Cloning")
    st.caption(
        "Upload one or more WAV reference clips, paste text, tune synthesis settings, and generate a timestamped WAV output."
    )

    try:
        verify_runtime()
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()

    try:
        model = load_xtts_model(str(MODEL_DIR))
    except Exception as exc:
        st.error(f"Failed to load XTTS-v2: {exc}")
        st.stop()

    controls = build_controls()

    left_column, right_column = st.columns([2, 1])
    with left_column:
        text_input = st.text_area(
            "Text to synthesize",
            height=220,
            placeholder="Paste the text you want the cloned voice to speak here.",
            max_chars=6000,
            key="text_input",
        )

    with right_column:
        uploaded_files = st.file_uploader(
            "Reference WAV clips",
            type=["wav"],
            accept_multiple_files=True,
            help="Upload one or more WAV files for voice cloning.",
            key="reference_clips",
        )
        if uploaded_files:
            st.write(f"{len(uploaded_files)} clip(s) selected")
            for uploaded_file in uploaded_files:
                st.write(uploaded_file.name)

    synthesize_clicked = st.button("Generate speech", type="primary", use_container_width=True)

    if synthesize_clicked:
        if not text_input.strip():
            st.error("Please enter some text to synthesize.")
            st.stop()

        if not uploaded_files:
            st.error("Please upload at least one WAV reference clip.")
            st.stop()

        temp_upload_dir = Path(tempfile.mkdtemp(prefix="xtts_uploads_", dir=str(APP_DIR)))
        try:
            reference_paths = copy_uploaded_files(uploaded_files, temp_upload_dir)
            output_name = f"xtts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
            output_path = DATA_DIR / output_name

            with st.spinner("Synthesizing audio..."):
                generated_audio = synthesize_with_sentence_pauses(
                    model,
                    text_input,
                    reference_paths,
                    controls,
                )

            write_output_audio(output_path, generated_audio)
            latest_audio_bytes = output_path.read_bytes()
            st.session_state["latest_output_path"] = output_path
            st.session_state["latest_audio_bytes"] = latest_audio_bytes

            st.success(f"Saved generated audio to {output_path}")
        except Exception as exc:
            st.error(f"Synthesis failed: {exc}")
        finally:
            shutil.rmtree(temp_upload_dir, ignore_errors=True)

    render_previous_result()


if __name__ == "__main__":
    main()