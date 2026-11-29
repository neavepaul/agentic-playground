"""Second round of the voice lab: two treatments, three voices, three intensities.

Produces four comparisons, all from identical text:

  voices.wav   each candidate voice under both treatments, at the middle intensity
  levels.wav   one voice and treatment at 20, 40 and 60 per cent artificial character
  corpus.wav   the extended emotional corpus, so the voice is judged on more than greetings
  noise.wav    deterministic zero-noise against low but nonzero noise, same line

A lab tool. Nothing in the backend imports it, and it writes only to --out.

  python kip-voice-lab2.py --voices <dir> --out <dir>
"""
import argparse
import io
import json
import time
import wave
from pathlib import Path

import numpy as np
from piper import PiperVoice, SynthesisConfig

import kip_identity

# Licence status matters more than how each one sounds, so it is recorded next to the name.
VOICES = [
    ("en_GB-cori-medium", "CC BY 4.0 - attribution"),
    ("en_US-kristin-medium", "public domain"),
    ("en_GB-alan-medium", "UNRESOLVED - traces to MycroftAI"),
]

# The two that survived the last round, rebuilt around pitch-synchronous processing.
# Values here are at full strength; a level scales them down.
TREATMENTS = {
    "curious": dict(
        formant_extra=0.18, harmonic=0.45, companion=0.22, interval=1.5,
        resonances=((2400, 4.0, 3.5), (4200, 2.5, 4.0)),
        warmth=-1.0, presence=3.0, lowcut=140, restore_pitch=False,
    ),
    "balanced": dict(
        formant_extra=0.14, harmonic=0.35, companion=0.16, interval=2.0,
        resonances=((1600, 3.0, 3.0), (3400, 2.0, 3.5)),
        warmth=1.5, presence=2.0, lowcut=110, restore_pitch=False,
    ),
}
LEVELS = {"subtle": 0.20, "moderate": 0.40, "strong": 0.60}

# Emotion moves the harmonics and the resonance, not only the pitch: a disappointed Kip is
# duller as well as lower, and an excited one rings more.
MOODS = {
    "plain":          dict(rate=1.00, harmonic=1.00, depth=1.00),
    "curiosity":      dict(rate=1.02, harmonic=1.15, depth=1.20),
    "excitement":     dict(rate=0.92, harmonic=1.35, depth=1.15),
    "disappointment": dict(rate=1.12, harmonic=0.70, depth=0.75),
    "humour":         dict(rate=1.00, harmonic=1.10, depth=1.05),
    "reassurance":    dict(rate=1.06, harmonic=0.90, depth=0.90),
    "technical":      dict(rate=0.98, harmonic=0.95, depth=0.95),
}

SHORT = ["Hello. I am Kip.", "Pat the dog. Good cat. Big bag."]
CORPUS = [
    ("curiosity", "Oh? That is odd. Why would the pressure drop at night?"),
    ("excitement", "They won! Four nil, and you missed every single goal."),
    ("disappointment", "Ah. The train is cancelled again."),
    ("humour", "I have checked twice. The dog is, I am afraid, still asleep."),
    ("reassurance", "It is alright. I saved everything before the power went."),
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
        "restore_pitch": base["restore_pitch"],
        "rate": feeling["rate"],
    }


def say(voice, text, length_scale, noise=0.0):
    config = SynthesisConfig(length_scale=length_scale, noise_scale=noise,
                             noise_w_scale=noise, normalize_audio=False)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w, syn_config=config)
    buf.seek(0)
    with wave.open(buf) as w:
        rate = w.getframerate()
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return raw.astype(np.float32) / 32768.0, rate


def kip(voice, text, settings, noise=0.0):
    """One line, spoken and then made Kip's. Returns samples, inference cost, layer cost."""
    started = time.perf_counter()
    # Piper is asked for longer speech so that resampling lands it back at the right pace.
    samples, rate = say(voice, text, settings["rate"] * settings["formant"], noise)
    inference = time.perf_counter() - started
    started = time.perf_counter()
    shaped = kip_identity.apply(samples, rate, settings)
    return shaped, rate, inference, time.perf_counter() - started


def write(path, chunks, rate, gap=0.7):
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
parser.add_argument("--pick-voice", default="en_GB-cori-medium")
parser.add_argument("--pick-treatment", default="balanced")
args = parser.parse_args()
here = Path(args.voices)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
rate = 22050
timing = {}


def note(name, inference, layer, seconds):
    timing[name] = {"piper_rtf": inference / seconds, "layer_rtf": layer / seconds}
    print(f"  {name:44s} piper {inference/seconds:.3f}   layer {layer/seconds:.3f}"
          f"   ({layer/inference*100:4.1f}% of inference)")


print("each voice under both treatments, at moderate")
chunks = []
order = []
for name, licence in VOICES:
    voice = PiperVoice.load(str(here / f"{name}.onnx"))
    for treatment in TREATMENTS:
        shaped, rate, inference, layer = kip(voice, SHORT[0], settings_for(treatment, "moderate"))
        chunks.append(shaped)
        order.append(f"{name} / {treatment}")
        note(f"{name} / {treatment}", inference, layer, len(shaped) / rate)
    print(f"      licence: {licence}")
print(f"  -> voices.wav ({write(out / 'voices.wav', chunks, rate):.1f}s)\n")

voice = PiperVoice.load(str(here / f"{args.pick_voice}.onnx"))

print(f"three intensities, {args.pick_voice} / {args.pick_treatment}")
chunks = []
for level in LEVELS:
    for line in SHORT:
        shaped, rate, inference, layer = kip(voice, line, settings_for(args.pick_treatment, level))
        chunks.append(shaped)
    note(f"{level} ({int(LEVELS[level]*100)}%)", inference, layer, len(shaped) / rate)
print(f"  -> levels.wav ({write(out / 'levels.wav', chunks, rate):.1f}s)\n")

print(f"the extended corpus, {args.pick_treatment} at moderate")
chunks = []
for mood, line in CORPUS:
    shaped, rate, inference, layer = kip(voice, line, settings_for(args.pick_treatment, "moderate", mood))
    chunks.append(shaped)
    note(mood, inference, layer, len(shaped) / rate)
print(f"  -> corpus.wav ({write(out / 'corpus.wav', chunks, rate):.1f}s)\n")

print("deterministic against a little noise")
chunks = []
for label, noise in (("zero noise, reproducible", 0.0), ("noise 0.25", 0.25), ("noise 0.45", 0.45)):
    shaped, rate, _, _ = kip(voice, CORPUS[0][1], settings_for(args.pick_treatment, "moderate", "curiosity"), noise)
    chunks.append(shaped)
    print(f"  {label}")
print(f"  -> noise.wav ({write(out / 'noise.wav', chunks, rate):.1f}s)")

(out / "order.json").write_text(json.dumps({"voices": order, "levels": list(LEVELS),
                                            "corpus": [m for m, _ in CORPUS],
                                            "timing": timing}, indent=2))
