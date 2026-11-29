"""Narrow the voice down on kristin, the public-domain head.

Two files, both on en_US-kristin-medium:

  matrix.wav    both treatments at all three intensities, one line each, so treatment and
                strength can be chosen in a single listen
  compare.wav   the same two treatments at moderate, on real sentences rather than a greeting

A lab tool. Writes only to --out and touches nothing in the backend.
"""
import argparse
import io
import time
import wave
from pathlib import Path

import numpy as np
from piper import PiperVoice, SynthesisConfig

import kip_identity

TREATMENTS = {
    "curious": dict(
        formant_extra=0.18, harmonic=0.45, companion=0.22, interval=1.5,
        resonances=((2400, 4.0, 3.5), (4200, 2.5, 4.0)),
        warmth=-1.0, presence=3.0, lowcut=140,
    ),
    "balanced": dict(
        formant_extra=0.14, harmonic=0.35, companion=0.16, interval=2.0,
        resonances=((1600, 3.0, 3.0), (3400, 2.0, 3.5)),
        warmth=1.5, presence=2.0, lowcut=110,
    ),
}
LEVELS = {"subtle": 0.20, "moderate": 0.40, "strong": 0.60}
MOODS = {
    "plain": dict(rate=1.00, harmonic=1.00, depth=1.00),
    "curiosity": dict(rate=1.02, harmonic=1.15, depth=1.20),
    "excitement": dict(rate=0.92, harmonic=1.35, depth=1.15),
    "technical": dict(rate=0.98, harmonic=0.95, depth=0.95),
}
GREETING = "Hello. I am Kip."
SENTENCES = [
    ("curiosity", "Oh? That is odd. Why would the pressure drop at night?"),
    ("excitement", "They won! Four nil, and you missed every single goal."),
    ("technical", "The embedding model loads once at boot and stays in memory, so looking "
                  "something up costs about forty milliseconds instead of two seconds."),
]


def settings_for(treatment, level, mood="plain"):
    base = TREATMENTS[treatment]
    strength = LEVELS[level]
    feeling = MOODS[mood]
    return {
        "formant": 1.0 + base["formant_extra"] * strength,
        "harmonic": base["harmonic"] * strength * feeling["harmonic"],
        "companion": base["companion"] * strength,
        "interval": base["interval"],
        "resonances": base["resonances"],
        "depth": strength * feeling["depth"],
        "warmth": base["warmth"], "presence": base["presence"], "lowcut": base["lowcut"],
        "restore_pitch": False,
        "rate": feeling["rate"],
    }


def kip(voice, text, settings, noise):
    config = SynthesisConfig(length_scale=settings["rate"] * settings["formant"],
                             noise_scale=noise, noise_w_scale=noise, normalize_audio=False)
    buf = io.BytesIO()
    started = time.perf_counter()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w, syn_config=config)
    inference = time.perf_counter() - started
    buf.seek(0)
    with wave.open(buf) as w:
        rate = w.getframerate()
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    started = time.perf_counter()
    shaped = kip_identity.apply(raw.astype(np.float32) / 32768.0, rate, settings)
    return shaped, rate, inference, time.perf_counter() - started


def write(path, chunks, rate, gap=0.75):
    silence = np.zeros(int(rate * gap), dtype=np.float32)
    joined = np.concatenate([c for chunk in chunks for c in (chunk, silence)])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.clip(joined * 32767.0, -32768, 32767).astype(np.int16).tobytes())
    return len(joined) / rate


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--voices", default=".")
parser.add_argument("--out", default=".")
parser.add_argument("--noise", type=float, default=0.0)
args = parser.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
voice = PiperVoice.load(str(Path(args.voices) / "en_US-kristin-medium.onnx"))
rate = 22050

print(f"matrix: both treatments at every intensity (noise {args.noise})")
chunks = []
for treatment in TREATMENTS:
    for level in LEVELS:
        shaped, rate, inference, layer = kip(voice, GREETING, settings_for(treatment, level), args.noise)
        chunks.append(shaped)
        seconds = len(shaped) / rate
        print(f"  {treatment:9s} {level:9s} ({int(LEVELS[level]*100):2d}%)"
              f"   piper {inference/seconds:.3f}   layer {layer/seconds:.3f}")
print(f"  -> matrix.wav ({write(out / 'matrix.wav', chunks, rate):.1f}s)\n")

print("compare: real sentences, both treatments at moderate")
chunks = []
for treatment in TREATMENTS:
    for mood, line in SENTENCES:
        shaped, rate, _, _ = kip(voice, line, settings_for(treatment, "moderate", mood), args.noise)
        chunks.append(shaped)
        print(f"  {treatment:9s} {mood}")
print(f"  -> compare.wav ({write(out / 'compare.wav', chunks, rate):.1f}s)")
