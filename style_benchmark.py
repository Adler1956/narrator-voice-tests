"""Evaluate free-form style control in VoxCPM2 using a short synthetic passage."""
import json
import random
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from voxcpm import VoxCPM

TEXT = "I told her I had everything under control. She looked at the clock, then at me. Apparently we had very different definitions of everything."
CANDIDATES = [
    ("D", "Mature American man, medium pitch, warm and slightly weathered voice, unhurried everyday conversation, gently self-deprecating, quietly amused, natural conversational inflections, speaking to a friend rather than an audience. No announcer delivery.", 42),
    ("E", "Middle-aged American male storyteller, light medium register, easygoing and companionable, informal and intimate, mild smile in the voice, casually tells a funny personal anecdote, pauses naturally, dry understated humor.", 173),
    ("F", "Mature American man with a clear, medium pitched voice and lightly wry tone. Speak naturally as in a private conversation, not a performance. Subtle comic timing, modest expressiveness, a small thoughtful pause before the last sentence.", 314),
]

def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    out = Path("style-samples")
    out.mkdir(exist_ok=True)
    print("Loading VoxCPM2 on CPU", flush=True)
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False, device="cpu")
    sr = model.tts_model.sample_rate
    report = {"model": "openbmb/VoxCPM2", "sample_rate": sr, "text": TEXT, "candidates": []}
    for name, description, seed in CANDIDATES:
        print(f"Generating voice {name}: {description}", flush=True)
        start = time.monotonic()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        audio = model.generate(text=f"({description}){TEXT}", cfg_value=2.0, inference_timesteps=10)
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if not np.isfinite(audio).all() or len(audio) < sr or peak < 0.005 or rms < 0.001:
            raise RuntimeError(f"Invalid audio {name}")
        filename=f"candidate-{name}.wav"
        sf.write(out/filename, audio, sr, subtype="PCM_16")
        result = {"name":name,"file":filename,"description":description,"seed":seed,
                  "duration_seconds":round(len(audio)/sr,2),"generation_seconds":round(time.monotonic()-start,2),"rms":rms,"peak":peak}
        report["candidates"].append(result)
        (out/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)

if __name__ == "__main__":
    main()
