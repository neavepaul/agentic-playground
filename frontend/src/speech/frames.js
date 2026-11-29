/**
 * Phonemes into a parameter track: what the mouth is doing every five milliseconds.
 *
 * Speech is not a row of separate sounds. The mouth is always on its way from the last shape
 * to the next, and that movement is most of what makes a word recognisable rather than a
 * string of beeps. So each sound is an anchor rather than a plateau: its target is pinned at
 * its middle, and the frames between anchors glide from one to the next on a raised cosine.
 * A short sound therefore never holds still at all, which is exactly right for unstressed
 * vowels, and a long stressed one sits on its target for most of its length.
 *
 * Pure and browser-free; tested in tests/klatt.test.js.
 */
import { DEFAULT_BANDWIDTHS, excitation, read, targetOf } from './phonemes.js';

export const FRAME_MS = 5;

const NASAL_BANDWIDTHS = [100, 120, 200];
const SILENCE = { voice: 0, noise: 0 };

function segmentsOf(symbols) {
  const segments = [];
  for (const symbol of symbols) {
    const { name, stress, phone } = read(symbol);
    if (phone.type === 'stop') {
      // A stop is a silence with a noise burst on the end; the silence is the sound.
      segments.push({ phone, name, stress, kind: 'closure', ms: phone.dur * 0.6 });
      segments.push({ phone, name, stress, kind: 'burst', ms: phone.dur * 0.4 });
    } else if (phone.to) {
      // A diphthong is two anchors, so the glide between them falls out of the interpolation.
      segments.push({ phone, name, stress, kind: 'steady', ms: phone.dur * 0.5 });
      segments.push({ phone, name, stress, kind: 'glide', ms: phone.dur * 0.5 });
    } else {
      segments.push({ phone, name, stress, kind: 'steady', ms: phone.dur });
    }
  }
  return segments;
}

function shapeOf(segment) {
  const { phone, kind } = segment;
  if (phone.type === 'vowel' || phone.type === 'nasal') return kind === 'glide' ? phone.to : phone.f;
  return null;  // stops and fricatives take their shape from whatever is next to them
}

function stretch(segment, index, total, pace) {
  let ms = segment.ms;
  if (segment.stress === 1) ms *= 1.25;
  else if (segment.stress === 0) ms *= 0.7;
  if (index >= total - 2) ms *= 1.35;   // the last sound of a phrase is drawn out
  return ms / pace;
}

// Raised cosine: starts and ends flat, so a formant never changes direction with a corner.
const ease = (t) => 0.5 - 0.5 * Math.cos(Math.PI * Math.min(1, Math.max(0, t)));

function interpolate(anchors, count, pick) {
  const out = new Array(count);
  for (let i = 0; i < count; i += 1) {
    let next = anchors.findIndex((anchor) => anchor.at >= i);
    if (next < 0) next = anchors.length - 1;
    const previous = Math.max(0, next - 1);
    const from = anchors[previous];
    const to = anchors[next];
    const span = to.at - from.at;
    out[i] = span <= 0 ? pick(to) : blend(pick(from), pick(to), ease((i - from.at) / span));
  }
  return out;
}

function blend(from, to, t) {
  if (Array.isArray(from)) return from.map((value, i) => value + (to[i] - value) * t);
  return from + (to - from) * t;
}

// Amplitudes switch between sounds rather than glide, so they are smoothed to avoid clicks.
function smooth(values, width) {
  return values.map((_, i) => {
    let sum = 0;
    let seen = 0;
    for (let k = i - width; k <= i + width; k += 1) {
      if (k < 0 || k >= values.length) continue;
      sum += values[k];
      seen += 1;
    }
    return sum / seen;
  });
}

/**
 * A list of ARPAbet symbols to one frame every FRAME_MS, each holding the formants,
 * bandwidths, excitation and pitch the synthesizer should use for those five milliseconds.
 */
export function track(symbols, options = {}) {
  const { pace = 1, f0 = 110, question = false, frameMs = FRAME_MS } = options;
  const segments = segmentsOf(symbols);
  if (segments.length === 0) return [];

  const shapes = segments.map(shapeOf);
  segments.forEach((segment, i) => {
    if (shapes[i]) {
      segment.target = shapes[i];
      return;
    }
    const after = shapes.slice(i + 1).find(Boolean);
    const before = shapes.slice(0, i).reverse().find(Boolean);
    segment.target = targetOf(segment.phone, after || before);
  });

  let at = 0;
  for (const [i, segment] of segments.entries()) {
    segment.frames = Math.max(1, Math.round(stretch(segment, i, segments.length, pace) / frameMs));
    segment.start = at;
    segment.middle = at + Math.floor(segment.frames / 2);
    at += segment.frames;
  }
  const count = at;

  const anchors = segments.map((segment) => ({
    at: segment.middle,
    f: segment.target,
    bw: segment.phone.type === 'nasal' ? NASAL_BANDWIDTHS : DEFAULT_BANDWIDTHS,
    zero: segment.phone.zero || 0,
    nasal: segment.phone.type === 'nasal' ? 1 : 0,
  }));
  const formants = interpolate(anchors, count, (anchor) => anchor.f);
  const bandwidths = interpolate(anchors, count, (anchor) => anchor.bw);
  const zeros = interpolate(anchors, count, (anchor) => anchor.zero || 1000);
  const nasality = smooth(interpolate(anchors, count, (anchor) => anchor.nasal), 1);

  const voice = new Array(count).fill(0);
  const hiss = new Array(count).fill(0);
  const bands = new Array(count).fill(null);
  for (const segment of segments) {
    const { phone, kind } = segment;
    let level = excitation(phone);
    let band = phone.noise || null;
    if (kind === 'closure') {
      level = phone.voiced ? { voice: 0.2, noise: 0 } : SILENCE;   // a voice bar, or nothing
      band = null;
    } else if (kind === 'burst') {
      level = { voice: phone.voiced ? 0.3 : 0, noise: phone.affricate ? 0.9 : 0.6 };
      band = phone.burst;
    }
    for (let i = segment.start; i < segment.start + segment.frames; i += 1) {
      voice[i] = level.voice;
      hiss[i] = level.noise;
      bands[i] = band;
    }
  }

  // Pitch falls across an utterance the way breath does; a question turns that round at the end.
  const lift = Math.max(1, Math.round(300 / frameMs));
  const pitch = new Array(count);
  for (let i = 0; i < count; i += 1) {
    const through = count <= 1 ? 0 : i / (count - 1);
    let hz = f0 * 2 ** (-0.06 * (through * count * frameMs) / 1000);
    if (question && i > count - lift) hz *= 2 ** ((6 / 12) * ease((i - (count - lift)) / lift));
    pitch[i] = hz;
  }

  const smoothVoice = smooth(voice, 1);
  const smoothHiss = smooth(hiss, 1);
  let lastBand = null;
  return formants.map((f, i) => {
    lastBand = bands[i] || lastBand;
    return {
      f,
      bw: bandwidths[i],
      f0: pitch[i],
      av: smoothVoice[i],
      af: smoothHiss[i],
      noise: lastBand || [1500, 2000],
      zero: zeros[i],
      nasal: nasality[i],
    };
  });
}
