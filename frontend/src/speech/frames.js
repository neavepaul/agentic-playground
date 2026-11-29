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
 * Consonants carry the shape of the vowel around them, which is how anyone can tell a b from
 * a d when the closure itself is silence. How fast the vowel then arrives depends on where in
 * the mouth the consonant was: see reach in phonemes.js.
 *
 * Pure and browser-free; tested in tests/klatt.test.js.
 */
import {
  BURST_MS, DEFAULT_BANDWIDTHS, PHONES, R_FORMANT3, R_LEAD_MS, SCHWA,
  excitation, read, targetOf,
} from './phonemes.js';

export const FRAME_MS = 5;

const NASAL_BANDWIDTHS = [100, 120, 200];
const SILENCE = { voice: 0, noise: 0 };
const ASPIRATION_BAND = [1200, 2500];
const CENTRALISE = 0.3;   // how far an unstressed vowel drifts towards schwa

function segmentsOf(symbols) {
  const sounds = symbols.map(read);
  const segments = [];
  for (const [i, { name, stress, phone }] of sounds.entries()) {
    const next = sounds[i + 1];
    const base = { phone, name, stress };
    if (phone.type === 'pause') {
      segments.push({ ...base, kind: 'pause', ms: phone.dur });
    } else if (phone.type === 'stop') {
      segments.push({ ...base, kind: 'closure', ms: phone.dur });
      // A stop straight before another stop is never released: "act" has one burst, not two.
      if (next && next.phone.type === 'stop') continue;
      segments.push({ ...base, kind: 'burst', ms: BURST_MS });
      if (phone.affricate) {
        const hiss = PHONES[phone.affricate];
        segments.push({ phone: hiss, name: phone.affricate, stress, kind: 'steady', ms: hiss.dur * 0.6 });
      } else {
        // The breath that keeps going after the release. Long for p, t, k; barely there for b, d, g.
        segments.push({ ...base, kind: 'aspiration', ms: phone.vot });
      }
    } else if (phone.to) {
      // A diphthong is two anchors, so the glide between them falls out of the interpolation.
      segments.push({ ...base, kind: 'steady', ms: phone.dur * 0.5 });
      segments.push({ ...base, kind: 'glide', ms: phone.dur * 0.5 });
    } else {
      segments.push({ ...base, kind: 'steady', ms: phone.dur });
    }
  }
  return segments;
}

const isShaped = (segment) => segment.phone.type === 'vowel' || segment.phone.type === 'nasal';

function shapeOf(segment, next) {
  const { phone, kind, stress } = segment;
  if (!isShaped(segment)) return null;   // consonants take their shape from what is beside them
  if (kind === 'glide') return phone.to;
  // A dark L, at the end of a syllable, is made further back in the mouth than a light one.
  let target = phone.coda && !(next && isShaped(next)) ? phone.coda : phone.f;
  if (stress === 0) target = target.map((hz, k) => hz + (SCHWA[k] - hz) * CENTRALISE);
  return target;
}

function stretch(segment, index, total, pace, pauseScale) {
  let ms = segment.ms;
  if (segment.kind === 'pause') return (ms * pauseScale) / pace;
  if (segment.kind === 'burst' || segment.kind === 'aspiration') return ms / pace;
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
    const from = anchors[Math.max(0, next - 1)];
    const to = anchors[next];
    const span = to.at - from.at;
    if (span <= 0) {
      out[i] = pick(to);
      continue;
    }
    // reach makes the move finish early and then hold, which is what a vowel does on leaving
    // a consonant: it arrives fast, and sooner after an alveolar than after a velar.
    const over = to.reach ? Math.min(span, to.reach) : span;
    out[i] = blend(pick(from), pick(to), ease((i - from.at) / over));
  }
  return out;
}

function blend(from, to, t) {
  if (Array.isArray(from)) return from.map((value, i) => value + (to[i] - value) * t);
  return from + (to - from) * t;
}

/**
 * Amplitudes switch between sounds rather than glide, so they are smoothed to avoid clicks.
 *
 * Except at a stop release. A burst is a transient, not a glide: it is twelve milliseconds
 * long, and smoothing it over five on each side halves its height and smears it across
 * twenty-two, which is most of what makes a t stop sounding like a t. So transient frames
 * keep their own value and are also left out of their neighbours' averages, which keeps the
 * silence before a release properly silent instead of ramping up into it.
 */
function smooth(values, width, transient) {
  return values.map((value, i) => {
    if (transient[i]) return value;
    let sum = 0;
    let seen = 0;
    for (let k = i - width; k <= i + width; k += 1) {
      if (k < 0 || k >= values.length || transient[k]) continue;
      sum += values[k];
      seen += 1;
    }
    return seen ? sum / seen : value;
  });
}

function levelOf(segment) {
  const { phone, kind } = segment;
  if (kind === 'pause') return { ...SILENCE, band: null };
  if (kind === 'closure') {
    return phone.voiced ? { voice: 0.2, noise: 0, band: null } : { ...SILENCE, band: null };
  }
  if (kind === 'burst') {
    return { voice: phone.voiced ? 0.3 : 0, noise: 0.7, band: phone.burst };
  }
  if (kind === 'aspiration') {
    return { voice: 0, noise: 0.35, band: ASPIRATION_BAND };
  }
  return { ...excitation(phone), band: phone.noise || null };
}

/**
 * A list of ARPAbet symbols to one frame every FRAME_MS, each holding the formants,
 * bandwidths, excitation and pitch the synthesizer should use for those five milliseconds.
 */
export function track(symbols, options = {}) {
  const { pace = 1, f0 = 110, question = false, frameMs = FRAME_MS,
    accent = 3, brightness = 0.5, pause = 1 } = options;
  const segments = segmentsOf(symbols);
  if (segments.length === 0) return [];

  const shapes = segments.map((segment, i) => shapeOf(segment, segments[i + 1]));
  segments.forEach((segment, i) => {
    if (shapes[i]) {
      segment.target = shapes[i];
      return;
    }
    const after = shapes.slice(i + 1).find(Boolean);
    const before = shapes.slice(0, i).reverse().find(Boolean);
    const neighbour = after || before || SCHWA;
    // Aspiration is simply the coming vowel, whispered, so it already has that vowel's shape.
    segment.target = segment.kind === 'aspiration' ? neighbour : targetOf(segment.phone, neighbour);
  });

  // A consonant hands its reach to whatever vowel comes out of it.
  let pending = 0;
  for (const segment of segments) {
    if (isShaped(segment)) {
      segment.reach = pending;
      pending = 0;
    } else if (segment.phone.reach) {
      pending = segment.phone.reach;
    }
  }

  let at = 0;
  for (const [i, segment] of segments.entries()) {
    segment.frames = Math.max(1, Math.round(stretch(segment, i, segments.length, pace, pause) / frameMs));
    segment.start = at;
    segment.middle = at + Math.floor(segment.frames / 2);
    at += segment.frames;
  }
  const count = at;

  // Which frames are a stop release, and so must keep their edges. See smooth().
  const transient = new Array(count).fill(false);
  for (const segment of segments) {
    if (segment.kind !== 'burst') continue;
    for (let i = segment.start; i < segment.start + segment.frames; i += 1) transient[i] = true;
  }

  // Aspiration gets no anchor of its own. The formants are mid-glide from the consonant's
  // locus to the vowel all the way through it, which is where most of the cue to which
  // consonant it was actually lives; pinning it to either end would flatten that out.
  const anchors = [];
  for (const segment of segments) {
    if (segment.kind === 'aspiration') continue;
    segment.anchor = {
      at: segment.middle,
      f: segment.target,
      bw: segment.phone.type === 'nasal' ? NASAL_BANDWIDTHS : DEFAULT_BANDWIDTHS,
      zero: segment.phone.zero || 0,
      nasal: segment.phone.type === 'nasal' ? 1 : 0,
      reach: segment.reach ? Math.max(1, Math.round(segment.reach / frameMs)) : 0,
    };
    anchors.push(segment.anchor);
  }

  // The third formant dives for an R, and starts diving well before the R itself arrives.
  const lead = Math.max(1, Math.round(R_LEAD_MS / frameMs));
  for (const segment of segments) {
    if (segment.name !== 'R' || !segment.anchor) continue;
    const here = anchors.indexOf(segment.anchor);
    if (here < 1) continue;
    const before = anchors[here - 1];
    if (segment.anchor.at - before.at > lead) continue;
    before.f = [before.f[0], before.f[1], before.f[2] + (R_FORMANT3 - before.f[2]) * 0.5];
  }

  const formants = interpolate(anchors, count, (anchor) => anchor.f);
  const bandwidths = interpolate(anchors, count, (anchor) => anchor.bw);
  const zeros = interpolate(anchors, count, (anchor) => anchor.zero || 1000);
  const nasality = smooth(interpolate(anchors, count, (anchor) => anchor.nasal), 1, transient);

  const voice = new Array(count).fill(0);
  const hiss = new Array(count).fill(0);
  const bands = new Array(count).fill(null);
  for (const segment of segments) {
    const level = levelOf(segment);
    for (let i = segment.start; i < segment.start + segment.frames; i += 1) {
      voice[i] = level.voice;
      hiss[i] = level.noise;
      bands[i] = level.band;
    }
  }

  // Pitch falls across a phrase the way breath does, and starts again after a full stop:
  // without the reset a long reply would slide steadily into the floor.
  const pitch = new Array(count).fill(f0);
  let phrase = 0;
  for (const segment of segments) {
    for (let i = segment.start; i < segment.start + segment.frames; i += 1) {
      pitch[i] = f0 * 2 ** ((-0.06 * (i - phrase) * frameMs) / 1000);
    }
    if (segment.kind === 'pause' && segment.phone.sentence) phrase = segment.start + segment.frames;
  }

  // Each stressed sound is lifted and let down again. That rise and fall is the tune of a
  // phrase, and without it the words are intelligible but plainly not English.
  for (const segment of segments) {
    if (segment.stress !== 1 || !isShaped(segment)) continue;
    for (let i = segment.start; i < segment.start + segment.frames; i += 1) {
      pitch[i] *= 2 ** ((accent * Math.sin(Math.PI * ((i - segment.start) / segment.frames))) / 12);
    }
  }

  const lift = Math.max(1, Math.round(300 / frameMs));
  if (question) {
    for (let i = Math.max(0, count - lift); i < count; i += 1) {
      pitch[i] *= 2 ** (0.5 * ease((i - (count - lift)) / lift));
    }
  }

  const smoothVoice = smooth(voice, 1, transient);
  const smoothHiss = smooth(hiss, 1, transient);
  let lastBand = null;
  return formants.map((f, i) => {
    lastBand = bands[i] || lastBand;
    return {
      f,
      bw: bandwidths[i],
      f0: pitch[i],
      av: smoothVoice[i],
      af: smoothHiss[i],
      noise: lastBand || ASPIRATION_BAND,
      zero: zeros[i],
      tilt: 0.35 + 0.45 * brightness,
      nasal: nasality[i],
    };
  });
}
