"""Give Piper's output a voice of its own.

Piper makes a convincing person. Kip is not a person, and a person's voice is the wrong
answer even when it is the clearest one. This is a small deterministic layer that sits on the
samples Piper returns and shifts them towards something synthetic but still easy to follow.

Four stages, all cheap and all pure arithmetic:

  resample      a smaller head. Shortening the vocal tract raises the formants, which is what
                makes a voice sound small rather than merely high. Piper is asked for
                correspondingly longer speech first, so the words still land at the right pace.
  waveshape     gentle saturation, adding harmonics the model never produced. Kept low: this
                is the stage that turns into distortion if pushed.
  spectral      shelves and a resonant peak applied in the frequency domain. The peak is the
                signature, a formant that is always there whatever Kip says.
  level         peak protection only, so loud moods stay louder than quiet ones.

A lab tool, not production. Nothing in the running backend imports this.

  python kip-voice-lab.py --voices <dir> --out <dir> [--base en_GB-alan-medium]
"""
import argparse
import io
import json
import time
import wave
from pathlib import Path

import numpy as np
from piper import PiperVoice, SynthesisConfig

# The five lines the voice has been judged on all along, plus the consonant-heavy one.
LINES = [
    "Hello. I am Kip.",
    "Arsenal three, Chelsea one. Shall I check again?",
    "The weather in Bengaluru is twenty eight degrees.",
    "I am rather tired now.",
    "Pat the dog. Good cat. Big bag.",
]
SHORT = [LINES[0], LINES[4]]

# Each variant is a point in the same small parameter space, so they can be compared fairly
# and blended later. formant is the vocal tract length; everything else is colour.
VARIANTS = {
    "1-slightly-synthetic": dict(
        formant=1.03, drive=0.08, warmth=0.0, presence=1.5,
        peak_hz=1800, peak_db=1.5, peak_q=2.0, lowcut=90,
    ),
    "2-warm-companion": dict(
        formant=1.06, drive=0.18, warmth=2.0, presence=1.0,
        peak_hz=1200, peak_db=3.0, peak_q=2.5, lowcut=80,
    ),
    "3-curious-alien": dict(
        formant=1.13, drive=0.12, warmth=-1.0, presence=3.0,
        peak_hz=2400, peak_db=4.0, peak_q=3.5, lowcut=140,
    ),
    "4-crisp-assistant": dict(
        formant=1.04, drive=0.10, warmth=-1.5, presence=4.0,
        peak_hz=2000, peak_db=1.5, peak_q=2.0, lowcut=180,
    ),
    "5-balanced": dict(
        formant=1.07, drive=0.14, warmth=1.5, presence=2.5,
        peak_hz=1600, peak_db=2.5, peak_q=3.0, lowcut=110,
    ),
}


def resample(x, factor):
    """Linear resampling. factor > 1 shortens the signal and raises formants and pitch together."""
    if abs(factor - 1.0) < 1e-6:
        return x
    n = int(round(len(x) / factor))
    return np.interp(np.arange(n) * factor, np.arange(len(x)), x).astype(np.float32)


def waveshape(x, drive):
    """Soft saturation. Mixed in rather than replacing, so the original shape survives."""
    if drive <= 0:
        return x
    a = 1.0 + 4.0 * drive
    return ((1 - drive) * x + drive * np.tanh(a * x) / np.tanh(a)).astype(np.float32)


def spectral(x, rate, warmth, presence, peak_hz, peak_db, peak_q, lowcut):
    """Shelves and one resonant peak, applied as a magnitude curve over the spectrum.

    Done in the frequency domain because it is a handful of vectorised operations rather than
    a per-sample filter loop, and because the curve is then exactly what was asked for.
    """
    spectrum = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / rate)
    safe = np.maximum(f, 1.0)
    db = np.zeros_like(f)
    # Warmth is a low shelf, presence a high one; tanh gives each a gentle knee.
    db += warmth * 0.5 * (1 - np.tanh((safe - 500.0) / 400.0))
    db += presence * 0.5 * (1 + np.tanh((safe - 3000.0) / 1500.0))
    # The signature resonance, a gaussian bump in log frequency so it is symmetric by ear.
    db += peak_db * np.exp(-((np.log(safe / peak_hz)) ** 2) / (2 * (1.0 / peak_q) ** 2))
    # Everything below lowcut is rumble the small head would not have.
    db -= 12.0 * (1 - np.tanh((safe - lowcut) / (lowcut * 0.5))) * 0.5
    shaped = spectrum * (10.0 ** (db / 20.0))
    return np.fft.irfft(shaped, n=len(x)).astype(np.float32)


def kipify(samples, rate, settings):
    """The whole identity layer, in order."""
    x = resample(samples, settings["formant"])
    x = waveshape(x, settings["drive"])
    x = spectral(x, rate, settings["warmth"], settings["presence"],
                 settings["peak_hz"], settings["peak_db"], settings["peak_q"], settings["lowcut"])
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.89:                      # protection only, so moods keep their own loudness
        x = x * (0.89 / peak)
    return x


def say(voice, text, length_scale):
    """Piper to float samples, with the rate pre-stretched to survive resampling.

    Piper's own loudness normalisation is off: it would flatten a tired Kip up to the level
    of a pleased one, and the difference between those is part of the point.
    """
    # Piper is a VITS model and samples noise during inference, so by default the same words
    # come out slightly different every time. Pinning both noise scales to zero makes it
    # reproducible, which the voice has to be, and costs nothing Kip wants: the variation it
    # removes is the human breathiness we are trying to get away from anyway.
    settings = SynthesisConfig(length_scale=length_scale, noise_scale=0.0,
                               noise_w_scale=0.0, normalize_audio=False)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w, syn_config=settings)
    buf.seek(0)
    with wave.open(buf) as w:
        rate = w.getframerate()
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return raw.astype(np.float32) / 32768.0, rate


def write(path, chunks, rate, gap=0.7):
    silence = np.zeros(int(rate * gap), dtype=np.float32)
    joined = np.concatenate([c for chunk in chunks for c in (chunk, silence)])
    pcm = np.clip(joined * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return len(joined) / rate


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--voices", default=".")
parser.add_argument("--out", default=".")
parser.add_argument("--base", default="en_GB-alan-medium")
args = parser.parse_args()
voices = Path(args.voices)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

# Every Piper voice we have, one line each, untouched: which head to build Kip on.
bases = sorted(p.stem for p in voices.glob("*.onnx"))
print("base voices, unprocessed")
chunks = []
rate = 22050
for name in bases:
    voice = PiperVoice.load(str(voices / f"{name}.onnx"))
    started = time.perf_counter()
    samples, rate = say(voice, "Hello. I am Kip. Shall I check the score again?", 1.0)
    print(f"  {name:38s} {len(samples)/rate:5.2f}s  synth {time.perf_counter()-started:5.2f}s")
    chunks.append(samples)
seconds = write(out / "bases.wav", chunks, rate)
print(f"  -> bases.wav ({seconds:.1f}s)\n")

voice = PiperVoice.load(str(voices / f"{args.base}.onnx"))
print(f"five variants on {args.base}")
report = {}
chunks = []
for name, settings in VARIANTS.items():
    spent = 0.0
    produced = 0.0
    overhead = 0.0
    for line in SHORT:
        started = time.perf_counter()
        samples, rate = say(voice, line, settings["formant"])
        inference = time.perf_counter() - started
        started = time.perf_counter()
        shaped = kipify(samples, rate, settings)
        layer = time.perf_counter() - started
        spent += inference
        overhead += layer
        produced += len(shaped) / rate
        chunks.append(shaped)
    report[name] = dict(rtf=spent / produced, overhead=overhead / produced, seconds=produced)
    print(f"  {name:22s} piper rtf {spent/produced:.3f}   layer rtf {overhead/produced:.4f}"
          f"   ({overhead/spent*100:.1f}% of inference)")
seconds = write(out / "variants.wav", chunks, rate)
print(f"  -> variants.wav ({seconds:.1f}s, two lines per variant, in order)")
(out / "variants.json").write_text(json.dumps({"base": args.base, "variants": VARIANTS,
                                               "timing": report}, indent=2))
