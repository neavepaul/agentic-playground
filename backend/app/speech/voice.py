"""Kip's voice: Piper for the words, a small DSP layer for who is saying them.

Piper on its own makes a convincing person, and Kip is not a person. identity.py reshapes
what it produces -- a smaller, lower vocal tract, harmonics locked to Kip's own pitch, and a
pair of fixed resonances that are there whatever he says. The numbers below are KIP Voice
V1.1, chosen by listening rather than by measurement, and they are the regression baseline:
changing them changes who Kip is, so they live here and nowhere else.

The model is loaded once and kept. Loading costs about a second and a half on a Pi, which is
fine at boot and not fine per sentence. Synthesis itself runs at about 0.4 of real time there,
so a three-second reply takes a little over a second to make.

Everything is local. Nothing about the voice leaves the machine Kip runs on.
"""
from __future__ import annotations

import asyncio
import io
import logging
import math
import threading
import wave
from dataclasses import dataclass, field, replace
from pathlib import Path

_log = logging.getLogger("agentic_friend.speech")

# KIP Voice V1.1. The formant figure is relative to the unprocessed voice; because resampling
# moves pitch and formants together it already supplies -2.81 of the -3 semitones wanted, so
# the pitch shift only makes up the difference. That is what keeps the artefacts away.
FORMANT = 0.85
TARGET_SEMITONES = -3.0


@dataclass(frozen=True)
class Identity:
    """Who Kip sounds like. Frozen: emotion must not reach in and change these."""

    formant: float = FORMANT
    pitch_semitones: float = TARGET_SEMITONES - 12.0 * math.log2(FORMANT)
    harmonic: float = 0.21
    companion: float = 0.096
    interval: float = 2.0            # an octave: a real partial, so it reads as fullness
    depth: float = 0.6
    warmth: float = 1.5
    presence: float = 2.0
    lowcut: float = 110.0
    resonances: tuple = ((1600.0, 3.0, 3.0), (3400.0, 2.0, 3.5))
    restore_pitch: bool = False


@dataclass(frozen=True)
class Feeling:
    """How Kip is saying it. Separate from Identity on purpose: a mood should never be able
    to make him sound like somebody else."""

    rate: float = 1.0
    harmonic: float = 1.0
    depth: float = 1.0


# Mood moves the pace, how strongly the harmonics ring and how deep the resonances sit --
# never the vocal tract. A disappointed Kip is duller as well as slower.
FEELINGS = {
    "content": Feeling(),
    "pleased": Feeling(rate=0.96, harmonic=1.20, depth=1.10),
    "curious": Feeling(rate=1.02, harmonic=1.15, depth=1.20),
    "determined": Feeling(rate=0.94, harmonic=1.25, depth=1.10),
    "concerned": Feeling(rate=1.08, harmonic=0.80, depth=0.85),
    "tired": Feeling(rate=1.14, harmonic=0.70, depth=0.75),
}


@dataclass
class VoiceSettings:
    """Everything configurable about speech, so none of it is buried in the code."""

    enabled: bool = True
    model: Path | None = None
    identity: Identity = field(default_factory=Identity)
    noise: float = 0.0               # zero keeps synthesis reproducible; 0.25 is livelier
    max_characters: int = 600


class KipVoice:
    """A Piper model held open, plus the layer that makes it Kip.

    One lock guards inference: onnxruntime is not re-entrant per session, and two replies
    arriving together must queue rather than corrupt each other. Synthesis runs in a worker
    thread so it never blocks the event loop that is also carrying the websocket.
    """

    def __init__(self, settings: VoiceSettings) -> None:
        self.settings = settings
        self._voice = None
        self._lock = threading.Lock()
        self._rate = 22050

    @property
    def ready(self) -> bool:
        return self._voice is not None

    def load(self) -> bool:
        """Open the model. Returns False rather than raising: no voice is a disappointment,
        not a reason for Kip to fail to start."""
        if self._voice is not None:
            return True
        model = self.settings.model
        if not self.settings.enabled or model is None or not Path(model).exists():
            _log.info("Speech is off (no model at %s); the browser falls back to its own voice.", model)
            return False
        try:
            from piper import PiperVoice
            self._voice = PiperVoice.load(str(model))
            _log.info("Voice model loaded from %s", model)
            return True
        except Exception:
            _log.exception("Could not load the voice model; falling back to the browser's own voice")
            return False

    def _speak(self, text: str, mood: str) -> bytes:
        from piper import SynthesisConfig
        import numpy as np

        from . import identity as shaping

        feeling = FEELINGS.get(mood) or FEELINGS["content"]
        voice = self.settings.identity
        # Piper is asked for faster speech so that resampling lands it back at the right pace.
        config = SynthesisConfig(length_scale=feeling.rate * voice.formant,
                                 noise_scale=self.settings.noise,
                                 noise_w_scale=self.settings.noise,
                                 normalize_audio=False)
        raw = io.BytesIO()
        with self._lock:
            with wave.open(raw, "wb") as out:
                self._voice.synthesize_wav(text, out, syn_config=config)
        raw.seek(0)
        with wave.open(raw) as opened:
            rate = opened.getframerate()
            samples = np.frombuffer(opened.readframes(opened.getnframes()), dtype=np.int16)
        self._rate = rate

        shaped = shaping.apply(samples.astype(np.float32) / 32768.0, rate, {
            "formant": voice.formant,
            "pitch_semitones": voice.pitch_semitones,
            "harmonic": voice.harmonic * feeling.harmonic,
            "companion": voice.companion,
            "interval": voice.interval,
            "resonances": voice.resonances,
            "depth": voice.depth * feeling.depth,
            "warmth": voice.warmth,
            "presence": voice.presence,
            "lowcut": voice.lowcut,
            "restore_pitch": voice.restore_pitch,
        })
        written = io.BytesIO()
        with wave.open(written, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(rate)
            out.writeframes(np.clip(shaped * 32767.0, -32768, 32767).astype(np.int16).tobytes())
        return written.getvalue()

    async def say(self, text: str, mood: str = "content") -> bytes | None:
        """One sentence as a WAV, or None when there is no voice to say it with."""
        said = " ".join(text.split())[: self.settings.max_characters]
        if not said or not self.load():
            return None
        try:
            return await asyncio.to_thread(self._speak, said, mood)
        except Exception:
            _log.exception("Could not speak %r", said[:40])
            return None

    def with_identity(self, **changes) -> "KipVoice":
        """A copy of this voice with some identity parameters changed, for experiments.
        The running voice is left alone."""
        settings = replace(self.settings, identity=replace(self.settings.identity, **changes))
        other = KipVoice(settings)
        other._voice = self._voice        # the model is read-only; sharing it is safe
        return other
