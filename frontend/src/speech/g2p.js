/**
 * Letters to phonemes: English spelling into ARPAbet.
 *
 * Three steps. The rules in rules.js say what each letter sounds like in the company it
 * keeps; stress.js then decides which syllable the word leans on and lets the others go;
 * and anything the rules read wrongly is simply listed in lexicon.js instead, which is
 * consulted first and skips both.
 *
 * Pure and browser-free; tested in tests/g2p.test.js.
 */
import { PAUSES, PHONES } from './phonemes.js';
import { lookup } from './lexicon.js';
import { normalize } from './normalize.js';
import { RULES } from './rules.js';
import { applyStress } from './stress.js';

const VOWELS = 'AEIOUY';
const FRONT = 'EIY';
const VOICED = 'BDVGJLMNRWZ';
const SUFFIXES = ['EMENT', 'EFUL', 'ERS', 'ING', 'ELY', 'ED', 'ES', 'ER', 'E'];

const isVowel = (c) => c !== undefined && VOWELS.includes(c);
const isConsonant = (c) => c !== undefined && c >= 'A' && c <= 'Z' && !VOWELS.includes(c);

function matchRight(text, from, pattern) {
  let i = from;
  for (const token of pattern) {
    if (token === '#') {
      if (!isVowel(text[i])) return -1;
      while (isVowel(text[i])) i += 1;
    } else if (token === ':') {
      while (isConsonant(text[i])) i += 1;
    } else if (token === '^') {
      if (!isConsonant(text[i])) return -1;
      i += 1;
    } else if (token === '+') {
      if (text[i] === undefined || !FRONT.includes(text[i])) return -1;
      i += 1;
    } else if (token === '.') {
      if (text[i] === undefined || !VOICED.includes(text[i])) return -1;
      i += 1;
    } else if (token === '%') {
      const suffix = SUFFIXES.find((candidate) => text.startsWith(candidate, i));
      if (suffix === undefined) return -1;
      i += suffix.length;
    } else if (text[i] !== token) return -1;
    else i += 1;
  }
  return i;
}

// The left context is read right-to-left, outward from the letters being matched.
function matchLeft(text, upto, pattern) {
  let i = upto;
  for (let p = pattern.length - 1; p >= 0; p -= 1) {
    const token = pattern[p];
    if (token === '#') {
      if (!isVowel(text[i - 1])) return -1;
      while (isVowel(text[i - 1])) i -= 1;
    } else if (token === ':') {
      while (isConsonant(text[i - 1])) i -= 1;
    } else if (token === '^') {
      if (!isConsonant(text[i - 1])) return -1;
      i -= 1;
    } else if (token === '+') {
      if (text[i - 1] === undefined || !FRONT.includes(text[i - 1])) return -1;
      i -= 1;
    } else if (token === '.') {
      if (text[i - 1] === undefined || !VOICED.includes(text[i - 1])) return -1;
      i -= 1;
    } else if (text[i - 1] !== token) return -1;
    else i -= 1;
  }
  return i;
}

/** The rules alone, with no stress marked yet and the lexicon ignored. */
export function sounds(word) {
  const text = ' ' + word.toUpperCase().replace(/[^A-Z]/g, '') + ' ';
  const out = [];
  let i = 1;
  while (i < text.length - 1) {
    const rules = RULES[text[i]] || [];
    let taken = 0;
    for (const [left, matched, right, phones] of rules) {
      if (!text.startsWith(matched, i)) continue;
      if (matchRight(text, i + matched.length, right) < 0) continue;
      if (matchLeft(text, i, left) < 0) continue;
      if (phones) out.push(...phones.split(' '));
      taken = matched.length;
      break;
    }
    i += taken || 1;  // a letter no rule claims is simply skipped
  }
  return out;
}

/** One word to ARPAbet by rule alone, stress and all, ignoring the lexicon. */
export function pronounce(word) {
  return applyStress(sounds(word));
}

/** One word to ARPAbet, the lexicon first. */
export function phonemes(word) {
  const plain = word.toLowerCase().replace(/[^a-z]/g, '');
  if (!plain) return [];
  return lookup(plain) || pronounce(plain);
}

/** Whole text to words with their phonemes, numbers and abbreviations already spelled out. */
export function transcribe(text) {
  return (normalize(text).match(/[A-Za-z]+/g) || [])
    .map((word) => ({ word, phonemes: phonemes(word) }))
    .filter((entry) => entry.phonemes.length > 0);
}

/**
 * The same, but keeping punctuation as the pauses it stands for, so a reply is said in
 * phrases instead of as one unbroken run. Commas become a breath and full stops a longer one.
 */
export function speakable(text) {
  const isPause = (symbol) => PHONES[symbol]?.type === 'pause';
  const out = [];
  for (const piece of normalize(text).match(/[A-Za-z]+|[,;:.!?]/g) || []) {
    const pause = PAUSES[piece];
    if (!pause) {
      out.push(...phonemes(piece));
      continue;
    }
    if (out.length === 0) continue;                       // nothing to pause after yet
    const last = out[out.length - 1];
    if (!isPause(last)) out.push(pause);
    else if (pause === '__') out[out.length - 1] = pause;  // the longer mark wins
  }
  while (out.length > 0 && isPause(out[out.length - 1])) out.pop();
  return out;
}
