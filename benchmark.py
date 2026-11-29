"""Short non-commercial CPU inference benchmark for original synthetic narrators."""
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from omnivoice import OmniVoice

TEXT = (
    "I told her I had everything under control. She looked at the clock, "
    "then at me. Apparently we had very different definitions of everything."
)
CANDIDATES = (
    ("A", "male, middle-aged, moderate pitch, american accent", 0.96, 42),
    ("B", "male, middle-aged, american accent", 1.02, 173),
    ("C", "male, middle-aged, low pitch, american accent", 1.04, 314),
)

def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    output = Path("samples")
    output.mkdir(exist_ok=True)
    report = {"model": "k2-fsa/OmniVoice", "device": "cpu", "text": TEXT, "candidates": []}
    start = time.monotonic()
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cpu", dtype=torch.float32)
    report["load_seconds"] = round(time.monotonic() - start, 2)

    for name, instruct, speed, seed in CANDIDATES:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        print(f"Generating candidate {name}: {instruct}, speed={speed}", flush=True)
        start = time.monotonic()
        with torch.inference_mode():
            result = model.generate(text=TEXT, instruct=instruct, speed=speed, num_step=32)[0]
        wave = result.detach().cpu().float().numpy() if isinstance(result, torch.Tensor) else np.asarray(result)
        wave = wave.reshape(-1)
        if not np.isfinite(wave).all() or wave.size < 24000:
            raise RuntimeError(f"Invalid audio for {name}")
        peak = float(np.max(np.abs(wave)))
        rms = float(np.sqrt(np.mean(wave ** 2)))
        if peak < 0.005 or rms < 0.001:
            raise RuntimeError(f"Silent output for {name}")
        path = output / f"candidate-{name}.wav"
        sf.write(path, wave, 24000, subtype="PCM_16")
        duration = wave.size / 24000
        info = {"name": name, "file": path.name, "attributes": instruct, "speed": speed,
                "seed": seed, "duration_seconds": round(duration, 2),
                "generation_seconds": round(time.monotonic() - start, 2),
                "peak": peak, "rms": rms}
        report["candidates"].append(info)
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(info), flush=True)

    assert len(report["candidates"]) == 3

if __name__ == "__main__":
    main()
