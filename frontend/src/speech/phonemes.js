/**
 * What each sound is made of: formant targets, noise bands and natural durations.
 *
 * A vowel is three resonances (F1, F2, F3) held in the throat and mouth, so saying one is a
 * matter of filtering a buzz at those frequencies. A nasal adds an anti-resonance, which is
 * why it sounds hollow. A fricative is filtered hiss with no buzz at all. Everything below is
 * those numbers, in Hz and milliseconds, for a male voice around 110 Hz.
 *
 * Values follow the usual Peterson-Barney vowel measurements and Klatt's consonant tables.
 *
 * Pure data and lookups; no browser, no audio. Tested in tests/klatt.test.js.
 */

export const DEFAULT_BANDWIDTHS = [60, 90, 150];
// Above F3 the vocal tract hardly moves between sounds, so these never change.
export const FIXED_FORMANTS = [3500, 4500];
export const FIXED_BANDWIDTHS = [200, 250];

// type: vowel (buzz through formants), nasal (plus an anti-resonance), fricative (hiss),
// stop (silence then a burst). to: a second target, for diphthongs that move while said.
export const PHONES = {
  IY: { type: 'vowel', f: [270, 2290, 3010], dur: 120 },
  IH: { type: 'vowel', f: [390, 1990, 2550], dur: 100 },
  EH: { type: 'vowel', f: [530, 1840, 2480], dur: 110 },
  AE: { type: 'vowel', f: [660, 1720, 2410], dur: 130 },
  AA: { type: 'vowel', f: [730, 1090, 2440], dur: 130 },
  AO: { type: 'vowel', f: [570, 840, 2410], dur: 130 },
  UH: { type: 'vowel', f: [440, 1020, 2240], dur: 100 },
  UW: { type: 'vowel', f: [300, 870, 2240], dur: 120 },
  AH: { type: 'vowel', f: [640, 1190, 2390], dur: 110 },
  AX: { type: 'vowel', f: [500, 1500, 2500], dur: 70 },
  ER: { type: 'vowel', f: [490, 1350, 1690], dur: 130 },

  EY: { type: 'vowel', f: [530, 1840, 2480], to: [270, 2290, 3010], dur: 180 },
  AY: { type: 'vowel', f: [730, 1090, 2440], to: [270, 2290, 3010], dur: 190 },
  OY: { type: 'vowel', f: [570, 840, 2410], to: [270, 2290, 3010], dur: 190 },
  AW: { type: 'vowel', f: [730, 1090, 2440], to: [300, 870, 2240], dur: 190 },
  OW: { type: 'vowel', f: [570, 840, 2410], to: [300, 870, 2240], dur: 170 },

  // Approximants are vowels that never quite settle, so they are shaped the same way.
  // An L before a vowel is light; after one it is dark, with the tongue further back.
  L: { type: 'vowel', f: [380, 1200, 2800], coda: [380, 880, 2600], dur: 70 },
  R: { type: 'vowel', f: [490, 1350, 1690], dur: 80 },
  W: { type: 'vowel', f: [290, 610, 2150], dur: 60 },
  Y: { type: 'vowel', f: [280, 2250, 2900], dur: 60 },

  // The zero is what hollows a nasal out: an anti-resonance where the mouth is closed off.
  M: { type: 'nasal', f: [250, 1100, 2200], zero: 1000, dur: 75 },
  N: { type: 'nasal', f: [250, 1700, 2600], zero: 1700, dur: 70 },
  NG: { type: 'nasal', f: [250, 2300, 3000], zero: 3000, dur: 80 },

  // noise: [centre, bandwidth]. amp sets how loud the hiss is; f and v are famously quiet.
  // reach: how long the next vowel takes to arrive at its own shape, in ms. See LOCUS below.
  F: { type: 'fricative', noise: [1400, 2000], amp: 0.3, reach: 45, dur: 110 },
  V: { type: 'fricative', noise: [1400, 2000], amp: 0.25, voiced: true, reach: 45, dur: 80 },
  TH: { type: 'fricative', noise: [1800, 2500], amp: 0.25, reach: 35, dur: 110 },
  DH: { type: 'fricative', noise: [1800, 2500], amp: 0.2, voiced: true, reach: 35, dur: 70 },
  S: { type: 'fricative', noise: [5500, 1000], amp: 1, reach: 35, dur: 120 },
  Z: { type: 'fricative', noise: [5500, 1000], amp: 0.7, voiced: true, reach: 35, dur: 90 },
  SH: { type: 'fricative', noise: [2600, 1400], amp: 1, reach: 40, dur: 130 },
  ZH: { type: 'fricative', noise: [2600, 1400], amp: 0.7, voiced: true, reach: 40, dur: 90 },
  HH: { type: 'fricative', noise: [1000, 2000], amp: 0.2, aspirate: true, reach: 30, dur: 70 },

  // locus is where F2 points during the closure: the only cue to where the mouth shut, since
  // the closure itself is silence. vot is how long the breath keeps hissing after the release,
  // which is most of what separates a p from a b even when both are whispered.
  P: { type: 'stop', locus: 750, burst: [1000, 1500], vot: 55, reach: 45, dur: 70 },
  B: { type: 'stop', locus: 750, burst: [1000, 1500], vot: 10, voiced: true, reach: 45, dur: 60 },
  T: { type: 'stop', locus: 1750, burst: [4000, 2000], vot: 55, reach: 35, dur: 70 },
  D: { type: 'stop', locus: 1750, burst: [4000, 2000], vot: 10, voiced: true, reach: 35, dur: 60 },
  K: { type: 'stop', locus: 2200, burst: [2500, 2000], vot: 65, reach: 60, dur: 75 },
  G: { type: 'stop', locus: 2200, burst: [2500, 2000], vot: 12, voiced: true, reach: 60, dur: 65 },
  // An affricate is a stop that opens into a fricative rather than straight into the vowel.
  CH: { type: 'stop', locus: 1750, burst: [2600, 1400], affricate: 'SH', reach: 40, dur: 70 },
  JH: { type: 'stop', locus: 1750, burst: [2600, 1400], affricate: 'ZH', voiced: true, reach: 40, dur: 60 },
};

/** How long the burst itself lasts, before any aspiration. */
export const BURST_MS = 12;

/** Where an unstressed vowel drifts to when it is hurried: nowhere in particular. */
export const SCHWA = [500, 1500, 2500];

/** How far the third formant drops for an R, and how early it starts falling. */
export const R_FORMANT3 = 1690;
export const R_LEAD_MS = 80;

// Silence between phrases. A comma is a breath; a full stop is a longer one, and the pitch
// starts again from the top after it rather than sliding ever further down.
export const PAUSES = { ',': '_', ';': '_', ':': '_', '.': '__', '!': '__', '?': '__' };
PHONES._ = { type: 'pause', dur: 120 };
PHONES.__ = { type: 'pause', dur: 260, sentence: true };

const NEUTRAL = { type: 'vowel', f: [500, 1500, 2500], dur: 70 };

/** Split an ARPAbet symbol into its sound and its stress: AE1 -> { phone, stress: 1 }. */
export function read(symbol) {
  const stress = /[0-2]$/.test(symbol) ? Number(symbol.slice(-1)) : null;
  const name = stress === null ? symbol : symbol.slice(0, -1);
  return { name, stress, phone: PHONES[name] || NEUTRAL };
}

/** Where the mouth is during a sound, as three formants. Stops borrow their locus for F2. */
export function targetOf(phone, neighbour) {
  if (phone.type === 'stop') {
    const around = neighbour || NEUTRAL.f;
    return [250, phone.locus, around[2]];
  }
  if (phone.type === 'fricative' || phone.type === 'pause') {
    // Frication has no formants of its own; the mouth is already moving to the next sound.
    return neighbour || NEUTRAL.f;
  }
  return phone.f;
}

/** Whether this sound is driven by the voice, the hiss, or both. */
export function excitation(phone) {
  if (phone.type === 'fricative') return { voice: phone.voiced ? 0.35 : 0, noise: phone.amp };
  if (phone.type === 'stop') return { voice: phone.voiced ? 0.25 : 0, noise: 0 };
  return { voice: 1, noise: 0 };
}
