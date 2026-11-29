/**
 * The synthesizer itself: a parameter track in, samples out.
 *
 * A Klatt-style cascade. The voice is a buzz — the pulse of air released each time the vocal
 * folds snap shut — pushed through five resonators standing in for the throat and mouth.
 * Nasals add an anti-resonator, which cancels rather than boosts. Fricatives bypass the voice
 * entirely and filter hiss instead.
 *
 * Everything is computed here in plain arithmetic rather than with Web Audio nodes, and at a
 * fixed sample rate, because a BiquadFilterNode runs at whatever rate the hardware happens to
 * use: the same words would come out different on a Pi and on a laptop. Doing the sums
 * ourselves is what makes Kip sound the same everywhere, and it is the only version a test
 * can measure.
 *
 * Pure and browser-free; tested in tests/klatt.test.js.
 */
import { FIXED_BANDWIDTHS, FIXED_FORMANTS } from './phonemes.js';
import { FRAME_MS } from './frames.js';

export const RATE = 16000;

/**
 * A second differentiation, on purpose.
 *
 * glottis() below returns the rate of change of glottal flow, not the flow itself, and that
 * derivative already has the lift that sound leaving the lips would give it. So this is not
 * the radiation characteristic, whatever it looks like: radiation is already in the source,
 * and adding this differentiates twice.
 *
 * It is here because it is what makes the voice intelligible. Measured on its own, the
 * excitation goes from about -4 dB an octave to about +1, and in the vocal tract that lifts
 * F2 by roughly 18 dB -- from 29 dB under F1 to 11. F2 is what tells an "ee" from an "ah",
 * and at 29 dB down every vowel arrived as the same hum. The physically correct single
 * differentiation was tried and could not be understood.
 *
 * So: deliberate, measured, and the knob to turn if the voice sounds harsh rather than dull.
 */
const EMPHASIS = 0.97;

/** Repeatable noise. The voice must be identical every time, so Math.random is never used. */
export function noiseSource(seed) {
  let state = (seed >>> 0) || 0x9e3779b9;
  return () => {
    state ^= (state << 13) >>> 0;
    state >>>= 0;
    state ^= state >>> 17;
    state ^= (state << 5) >>> 0;
    state >>>= 0;
    return (state / 0x80000000) - 1;
  };
}

// A two-pole resonator: the standard Klatt difference equation, flat at zero Hz.
function resonator() {
  let y1 = 0;
  let y2 = 0;
  let a = 1;
  let b = 0;
  let c = 0;
  return {
    set(freq, bw, rate) {
      c = -Math.exp((-2 * Math.PI * bw) / rate);
      b = 2 * Math.exp((-Math.PI * bw) / rate) * Math.cos((2 * Math.PI * freq) / rate);
      a = 1 - b - c;
    },
    run(x) {
      const y = a * x + b * y1 + c * y2;
      y2 = y1;
      y1 = y;
      return y;
    },
  };
}

// The same shape inverted: a notch instead of a peak, which is what hollows out a nasal.
function antiresonator() {
  let x1 = 0;
  let x2 = 0;
  let a = 1;
  let b = 0;
  let c = 0;
  return {
    set(freq, bw, rate) {
      const pc = -Math.exp((-2 * Math.PI * bw) / rate);
      const pb = 2 * Math.exp((-Math.PI * bw) / rate) * Math.cos((2 * Math.PI * freq) / rate);
      const pa = 1 - pb - pc;
      a = 1 / pa;
      b = -pb / pa;
      c = -pc / pa;
    },
    run(x) {
      const y = a * x + b * x1 + c * x2;
      x2 = x1;
      x1 = x;
      return y;
    },
  };
}

/**
/**
 * One glottal pulse, as the rate of change of airflow rather than the airflow itself: the
 * sharp negative spike is the moment the folds close, and it is what the mouth resonates.
 * Normalised so that spike is exactly -1.
 */
function glottis(openFraction) {
  const t = openFraction;
  return 2 * t - 3 * t * t;
}

/** A parameter track to mono samples at RATE. Deterministic for a given track and seed. */
export function render(frames, options = {}) {
  const { rate = RATE, frameMs = FRAME_MS, seed = 1 } = options;
  const perFrame = Math.max(1, Math.round((rate * frameMs) / 1000));
  const out = new Float32Array(frames.length * perFrame);
  if (out.length === 0) return out;

  const hiss = noiseSource(seed);
  const cascade = [resonator(), resonator(), resonator(), resonator(), resonator()];
  const nasalZero = antiresonator();
  const band = resonator();
  let phase = 0;
  let tilt = 0;
  let lastPressure = 0;
  let at = 0;

  for (const frame of frames) {
    for (let k = 0; k < 3; k += 1) cascade[k].set(frame.f[k], frame.bw[k], rate);
    cascade[3].set(FIXED_FORMANTS[0], FIXED_BANDWIDTHS[0], rate);
    cascade[4].set(FIXED_FORMANTS[1], FIXED_BANDWIDTHS[1], rate);
    nasalZero.set(Math.max(200, frame.zero), 200, rate);
    band.set(Math.min(frame.noise[0], rate / 2 - 500), frame.noise[1], rate);
    const period = rate / Math.max(50, frame.f0);
    const open = period * 0.6;

    for (let n = 0; n < perFrame; n += 1, at += 1) {
      phase += 1;
      if (phase >= period) phase -= period;
      const pulse = phase < open ? glottis(phase / open) : 0;
      // A real voice has no sharp corners. How much of the corner survives is what makes one
      // voice bright and another dull, so a cheerful, confident Kip rounds it off less.
      tilt += (pulse - tilt) * (frame.tilt ?? 0.55);

      let voiced = tilt * frame.av;
      const blocked = nasalZero.run(voiced);   // run every sample so its state stays honest
      voiced += (blocked - voiced) * frame.nasal;
      for (const stage of cascade) voiced = stage.run(voiced);

      const pressure = voiced * 3 + band.run(hiss()) * frame.af * 0.6;
      out[at] = pressure - EMPHASIS * lastPressure;
      lastPressure = pressure;
    }
  }

  let peak = 0;
  for (const sample of out) peak = Math.max(peak, Math.abs(sample));
  if (peak > 0) {
    const gain = 0.85 / peak;
    for (let i = 0; i < out.length; i += 1) out[i] *= gain;
  }
  // Fade the ends so starting and stopping is not itself a click.
  const edge = Math.min(Math.round(rate * 0.004), Math.floor(out.length / 2));
  for (let i = 0; i < edge; i += 1) {
    const ramp = i / edge;
    out[i] *= ramp;
    out[out.length - 1 - i] *= ramp;
  }
  return out;
}
