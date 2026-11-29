"""Kip's acoustic identity: the layer that makes Piper's output stop sounding like a person.

The first attempt treated the whole waveform the same way, which is why it came out as a human
voice through a filter. Everything here instead starts by finding where the voice actually is
-- its pitch, moment to moment, and whether a given instant is voiced at all -- and only adds
anything where that makes sense.

  track         pitch and voicing, by autocorrelation
  psola         pitch shifted back after resampling, so vocal tract size and pitch are separate
  harmonics     partials synthesised on Kip's own fundamental, so they move exactly as he does
  companion     a second voice a fixed interval above, voiced moments only
  chamber       two fixed resonances, suggesting something small and hard-walled
  shaping       shelves, and peak protection that leaves moods their own loudness

The musical part is intrinsic because it is locked to the speech's own pitch and gated by its
own envelope: it cannot drift away from the words the way an added layer would. Consonants are
left alone entirely, which is what keeps it intelligible.

Pure numpy, deterministic, no models. A lab module; production imports nothing from here.
"""
import numpy as np

FRAME_MS = 10.0
F0_MIN, F0_MAX = 70.0, 400.0


def track(x, rate, frame_ms=FRAME_MS):
    """Pitch and voicing confidence per frame, by normalised autocorrelation.

    Cheap and good enough: we are not transcribing, only deciding where to put harmonics.
    Confidence is the height of the autocorrelation peak, which falls away on consonants and
    silence all by itself, so it doubles as the voicing gate.
    """
    hop = max(1, int(rate * frame_ms / 1000))
    size = int(rate / F0_MIN * 2.5)
    lo, hi = int(rate / F0_MAX), int(rate / F0_MIN)
    f0 = np.zeros(max(1, len(x) // hop), dtype=np.float32)
    voiced = np.zeros_like(f0)
    window = np.hanning(size).astype(np.float32)
    for i in range(len(f0)):
        start = i * hop
        frame = x[start:start + size]
        if len(frame) < size:
            frame = np.pad(frame, (0, size - len(frame)))
        frame = frame * window
        energy = float(np.dot(frame, frame))
        if energy < 1e-6:
            continue
        # Autocorrelation through the spectrum: n log n rather than the n squared that
        # np.correlate costs, which is the difference between this being free and this
        # costing as much as Piper itself.
        padded = 1 << (2 * size - 1).bit_length()
        spec = np.fft.rfft(frame, padded)
        corr = np.fft.irfft(spec * np.conj(spec), padded)[:size]
        band = corr[lo:hi]
        if not len(band):
            continue
        best = int(np.argmax(band))
        peak = float(band[best] / (corr[0] + 1e-12))
        if peak > 0.25:                       # below this it is noise, not a voice
            f0[i] = rate / (lo + best)
            voiced[i] = min(1.0, (peak - 0.25) / 0.45)
    # A lone voiced frame in a run of consonants is a tracking error, not a sound.
    for i in range(1, len(voiced) - 1):
        if voiced[i] > 0 and voiced[i - 1] == 0 and voiced[i + 1] == 0:
            voiced[i] = 0.0
    return f0, voiced


def spread(frames, n, hop):
    """A per-frame curve stretched to one value per sample, linearly."""
    if len(frames) < 2:
        return np.full(n, frames[0] if len(frames) else 0.0, dtype=np.float32)
    at = np.arange(len(frames)) * hop
    return np.interp(np.arange(n), at, frames).astype(np.float32)


def resample(x, factor):
    """factor > 1 shortens the signal and lifts formants and pitch together."""
    if abs(factor - 1.0) < 1e-6:
        return x
    n = int(round(len(x) / factor))
    return np.interp(np.arange(n) * factor, np.arange(len(x)), x).astype(np.float32)


def psola(x, rate, f0, voiced, ratio, frame_ms=FRAME_MS):
    """Shift pitch by ratio without moving the formants or changing the duration.

    Resampling alone raises pitch and formants together, which is one knob where the spec
    wants two. This puts the pitch back: grains of two pitch periods each are lifted from the
    original and laid down at a different spacing. The vocal tract stays the size resampling
    made it; only the rate the folds open at changes.
    """
    if abs(ratio - 1.0) < 1e-3:
        return x
    hop = max(1, int(rate * frame_ms / 1000))
    pitch = spread(f0, len(x), hop)
    gate = spread(voiced, len(x), hop)
    default = rate / 150.0

    marks = []
    at = 0.0
    while at < len(x):
        marks.append(int(at))
        hz = pitch[int(at)]
        at += (rate / hz) if hz > F0_MIN else default
    if len(marks) < 3:
        return x

    out = np.zeros(len(x) + int(default * 4), dtype=np.float32)
    weight = np.zeros_like(out)
    place = 0.0
    while place < len(x):
        here = int(place)
        hz = pitch[here]
        period = (rate / hz) if hz > F0_MIN else default
        # Unvoiced stretches are copied at their own spacing, so consonants are not retimed.
        step = period / ratio if gate[here] > 0.05 else period
        nearest = min(range(len(marks)), key=lambda m: abs(marks[m] - here))
        centre = marks[nearest]
        half = int(period)
        lo, hi = max(0, centre - half), min(len(x), centre + half)
        grain = x[lo:hi]
        if len(grain) > 3:
            shaped = grain * np.hanning(len(grain)).astype(np.float32)
            start = here - (centre - lo)
            if start >= 0 and start + len(shaped) < len(out):
                out[start:start + len(shaped)] += shaped
                weight[start:start + len(shaped)] += np.hanning(len(shaped)).astype(np.float32)
        place += step
    busy = weight > 1e-3
    out[busy] /= weight[busy]
    return out[:len(x)].astype(np.float32)


def envelope(x, rate, ms=12.0):
    """How loud the voice is, moment to moment, smoothed enough not to buzz."""
    width = max(1, int(rate * ms / 1000))
    kernel = np.ones(width, dtype=np.float32) / width
    return np.convolve(np.abs(x), kernel, mode="same").astype(np.float32)


def voice_layers(x, rate, f0, voiced, harmonic, companion, interval, frame_ms=FRAME_MS):
    """Partials on Kip's own pitch, plus a second voice above it. Voiced moments only.

    The phase runs continuously across the whole utterance rather than restarting per frame,
    which is what stops it clicking at frame edges and what makes it sit inside the voice
    instead of on top of it.
    """
    if harmonic <= 0 and companion <= 0:
        return x
    hop = max(1, int(rate * frame_ms / 1000))
    pitch = spread(f0, len(x), hop)
    gate = spread(voiced, len(x), hop)
    level = envelope(x, rate)
    step = np.where(pitch > F0_MIN, 2 * np.pi * pitch / rate, 0.0)
    phase = np.cumsum(step).astype(np.float32)

    added = np.zeros(len(x), dtype=np.float32)
    if harmonic > 0:
        # Second and third partials, falling away: reinforcement, not a new timbre.
        added += harmonic * (0.6 * np.sin(2 * phase) + 0.3 * np.sin(3 * phase))
    if companion > 0:
        added += companion * np.sin(interval * phase)
    return (x + added * level * gate * 2.2).astype(np.float32)


def chamber(x, rate, resonances, depth, warmth, presence, lowcut):
    """Fixed resonances and shelves, as one magnitude curve over the spectrum.

    The resonances are the signature. They never move, whatever Kip says, which is what makes
    them read as the shape of a body rather than as an effect applied to the words.
    """
    spectrum = np.fft.rfft(x)
    f = np.maximum(np.fft.rfftfreq(len(x), 1.0 / rate), 1.0)
    db = np.zeros_like(f)
    db += warmth * 0.5 * (1 - np.tanh((f - 500.0) / 400.0))
    db += presence * 0.5 * (1 + np.tanh((f - 3000.0) / 1500.0))
    for hz, gain, q in resonances:
        db += depth * gain * np.exp(-((np.log(f / hz)) ** 2) / (2 * (1.0 / q) ** 2))
    db -= 6.0 * (1 - np.tanh((f - lowcut) / (lowcut * 0.5)))
    return np.fft.irfft(spectrum * (10.0 ** (db / 20.0)), n=len(x)).astype(np.float32)


def apply(samples, rate, settings):
    """The whole identity, in order. Returns the samples and what each stage cost."""
    x = samples
    f0, voiced = track(x, rate)
    if settings.get("formant", 1.0) != 1.0:
        x = resample(x, settings["formant"])
        f0, voiced = track(x, rate)
        if settings.get("restore_pitch"):
            # Put the pitch back down, keeping the smaller vocal tract resampling just made.
            x = psola(x, rate, f0, voiced, 1.0 / settings["formant"])
            # Tracking again would cost as much as the shift did, and the answer is known:
            # the pitch is exactly what it was divided by the shift. The voicing is unmoved.
            f0 = f0 / settings["formant"]
    # Register, moved on its own. Resampling would take the formants with it and undo the
    # small head; this moves only how often the folds open, so the body stays the same size.
    semitones = settings.get("pitch_semitones", 0.0)
    if semitones:
        ratio = 2.0 ** (semitones / 12.0)
        x = psola(x, rate, f0, voiced, ratio)
        f0 = f0 * ratio
    x = voice_layers(x, rate, f0, voiced, settings.get("harmonic", 0.0),
                     settings.get("companion", 0.0), settings.get("interval", 1.5))
    x = chamber(x, rate, settings.get("resonances", ()), settings.get("depth", 0.0),
                settings.get("warmth", 0.0), settings.get("presence", 0.0),
                settings.get("lowcut", 100.0))
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.89:
        x = x * (0.89 / peak)
    return x
