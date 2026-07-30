import os

# torchcodec (used by torchaudio in torch >= 2.9) needs FFmpeg's shared DLLs.
# Register the bundled FFmpeg "shared" build so audio IO works on Windows.
_FFMPEG_BIN = os.path.join(
    os.path.dirname(__file__),
    "tools",
    "ffmpeg-n7.1-latest-win64-gpl-shared-7.1",
    "bin",
)
if os.path.isdir(_FFMPEG_BIN):
    os.add_dll_directory(_FFMPEG_BIN)
    os.environ["PATH"] = _FFMPEG_BIN + os.pathsep + os.environ.get("PATH", "")

from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models", "XTTS-v2")

config = XttsConfig()
config.load_json(os.path.join(MODEL_DIR, "config.json"))
model = Xtts.init_from_config(config)
model.load_checkpoint(config, checkpoint_dir=MODEL_DIR, eval=True)
model.cuda()

# outputs = model.synthesize(
#     "It took me quite a long time to develop a voice and now that I have it I am not going to be silent.",
#     config,
#     speaker_wav=os.path.join(
#         os.path.dirname(__file__), "data", "voice_samples", "voice_01_alice_ch1.wav"
#     ),
#     gpt_cond_len=3,
#     language="en",
# )

#zw_text = "我花了很长时间才培养出自己的声音，现在我有了它，我不会沉默。"
zw_text = "近几天，网上出现大量短视频，试图解释今年菲尔兹奖得主王虹在挂谷问题上的突破，但不少介绍混淆了原始挂谷转针问题和挂谷集合猜想，容易误导大众。"
outputs = model.synthesize(
    zw_text,
    config,
    # Use every available clip of this speaker: more/varied reference audio
    # gives the model a better estimate of the true voice characteristics.
    speaker_wav=[
        os.path.join(os.path.dirname(__file__), "data", "voice_samples", "liu_2a.wav"),
        os.path.join(os.path.dirname(__file__), "data", "voice_samples", "liu_1a.wav"),
        os.path.join(os.path.dirname(__file__), "data", "voice_samples", "liu_1b.wav"),
    ],
    language="zh",
    # Use as much of the reference audio as possible for conditioning
    # (defaults are quite short and reduce voice similarity).
    gpt_cond_len=20,
    gpt_cond_chunk_len=6,
    max_ref_len=30,
    sound_norm_refs=True,  # normalize reference volume for a more stable voice print
    enable_text_splitting=True,  # enable text splitting for long text
    #speed=1.15,  # corrected speed to 1.15 for better pronunciation
    temperature=0.15,  # lower = closer/more consistent to reference voice, less random
)

import soundfile as sf

_OUT_PATH = os.path.join(os.path.dirname(__file__), "data", "output_3.wav")
sf.write(_OUT_PATH, outputs["wav"], 24000)
print(f"Synthesis complete. Saved: {_OUT_PATH}")
