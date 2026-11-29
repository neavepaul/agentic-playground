/**
 * Letters to phonemes: English spelling into ARPAbet, by rule.
 *
 * Context-sensitive rules in the NRL style. Each rule is [left, matched, right, phonemes]:
 * the letters in the middle become those phonemes when the text either side fits the context
 * patterns. The first rule that fits wins, so rules run specific before general and every
 * letter ends with a catch-all. Irregular words never reach the rules; they are in lexicon.js.
 *
 * Context patterns: a space is a word edge, # one or more vowels, : zero or more consonants,
 * ^ one consonant, + a front vowel (E, I or Y), . a voiced consonant, % a suffix.
 *
 * Pure and browser-free; tested in tests/g2p.test.js.
 */
import { PAUSES, PHONES } from './phonemes.js';
import { lookup } from './lexicon.js';
import { normalize } from './normalize.js';

const VOWELS = 'AEIOUY';
const FRONT = 'EIY';
const VOICED = 'BDVGJLMNRWZ';
const SUFFIXES = ['EMENT', 'EFUL', 'ERS', 'ING', 'ELY', 'ED', 'ES', 'ER', 'E'];

const isVowel = (c) => c !== undefined && VOWELS.includes(c);
const isConsonant = (c) => c !== undefined && c >= 'A' && c <= 'Z' && !VOWELS.includes(c);

// Rules are grouped by the letter they start at, so only a handful are ever tried.
const RULES = {
  A: [
    [' ', 'A', ' ', 'AH0'], ['', 'AWAY', '', 'AH0 W EY1'], ['', 'AW', '', 'AO1'],
    [' ', 'ANY', '', 'EH1 N IY0'], ['', 'AI', '', 'EY1'], [' ', 'AY', '', 'EY1'],
    ['', 'AIR', '', 'EH1 R'], ['', 'AU', '', 'AO1'], ['', 'ALK', '', 'AO1 K'],
    ['#:', 'ALLY', '', 'AH0 L IY0'], ['#:', 'AL', ' ', 'AH0 L'], ['', 'AL', '^', 'AO1 L'],
    [' :', 'ABLE', '', 'EY1 B AH0 L'], ['', 'ABLE', '', 'AH0 B AH0 L'],
    ['', 'ANG', '+', 'EY1 N JH'], ['', 'AR', 'O', 'AH0 R'], ['', 'AR', '#', 'EH1 R'],
    ['', 'AR', '', 'AA1 R'], ['', 'A', '^+#', 'EY1'], ['', 'A', '^%', 'EY1'],
    ['', 'A', '^+:#', 'AE1'], ['', 'A', '', 'AE1'],
  ],
  B: [[' ', 'BE', '^#', 'B IH0'], ['', 'BB', '', 'B'], ['', 'B', '', 'B']],
  C: [
    [' ', 'CH', '^', 'K'], ['', 'CH', '', 'CH'], ['', 'CI', 'A', 'SH'],
    ['', 'CI', 'O', 'SH'], ['', 'CI', 'EN', 'SH'], ['', 'CK', '', 'K'],
    ['', 'CC', '+', 'K S'], ['', 'CC', '', 'K'], ['', 'C', '+', 'S'], ['', 'C', '', 'K'],
  ],
  D: [
    ['#:', 'DED', ' ', 'D IH0 D'], ['.E', 'D', ' ', 'D'], ['#:^E', 'D', ' ', 'T'],
    [' ', 'DE', '^#', 'D IH0'], ['', 'DG', '+', 'JH'], ['', 'DD', '', 'D'], ['', 'D', '', 'D'],
  ],
  E: [
    ['#:', 'E', ' ', ''], [' :', 'E', ' ', 'IY1'], ['#', 'ED', ' ', 'D'],
    ['', 'EV', 'ER', 'EH1 V'], ['', 'EE', '', 'IY1'], ['', 'EARN', '', 'ER1 N'],
    [' ', 'EAR', '^', 'ER1'], ['', 'EAD', '', 'EH1 D'], ['#:', 'EA', ' ', 'IY0 AH0'],
    ['', 'EA', 'SU', 'EH1'], ['', 'EA', '', 'IY1'], ['', 'EIGH', '', 'EY1'],
    ['', 'EI', '', 'IY1'], [' ', 'EYE', '', 'AY1'], ['', 'EY', '', 'IY1'],
    ['', 'EU', '', 'Y UW1'], ['', 'EW', '', 'Y UW1'], ['', 'ER', ' ', 'ER0'],
    ['', 'ER', '#', 'EH1 R'], ['', 'ER', '', 'ER1'], ['', 'E', '^%', 'IY1'],
    ['', 'E', '^+:#', 'EH1'], ['', 'E', '', 'EH1'],
  ],
  F: [['', 'FUL', '', 'F UH0 L'], ['', 'FF', '', 'F'], ['', 'F', '', 'F']],
  G: [
    ['', 'GIV', '', 'G IH1 V'], [' ', 'G', 'I^', 'G'], ['', 'GE', 'T', 'G EH1'],
    ['', 'GG', '', 'G'], ['', 'GH', '', ''], ['', 'G', '+', 'JH'], ['', 'G', '', 'G'],
  ],
  H: [[' ', 'HAV', '', 'HH AE1 V'], [' ', 'HERE', '', 'HH IY1 R'], ['', 'H', '', 'HH']],
  I: [
    [' ', 'IN', '', 'IH0 N'], [' ', 'I', ' ', 'AY1'], ['', 'IGH', '', 'AY1'],
    ['', 'ILD', '', 'AY1 L D'], ['', 'IGN', ' ', 'AY1 N'], ['', 'IGN', '^', 'AY1 N'],
    ['', 'IND', ' ', 'AY1 N D'], ['', 'IQUE', '', 'IY1 K'], ['', 'IE', '', 'IY1'],
    // I is long when something follows the consonant after it (bike, silent) and short when
    // nothing does (is, it, sit). Defaulting the other way made every closed syllable wrong.
    ['', 'I', '^%', 'AY1'], ['', 'IR', '', 'ER1'], ['', 'I', 'ON', 'AY1'],
    ['', 'I', '', 'IH1'],
  ],
  J: [['', 'J', '', 'JH']],
  K: [[' ', 'K', 'N', ''], ['', 'K', '', 'K']],
  L: [['', 'LO', 'C#', 'L OW1'], ['#:^', 'L', '%', 'AH0 L'], ['', 'LL', '', 'L'], ['', 'L', '', 'L']],
  M: [['', 'MB', ' ', 'M'], ['', 'MM', '', 'M'], ['', 'M', '', 'M']],
  N: [
    ['E', 'NG', '+', 'N JH'], ['', 'NGL', '%', 'NG G AH0 L'], ['', 'NG', 'R', 'NG G'],
    ['', 'NG', '#', 'NG G'], ['', 'NG', '', 'NG'], ['', 'NN', '', 'N'], ['', 'N', '', 'N'],
  ],
  O: [
    ['', 'OF', ' ', 'AH1 V'], ['', 'OROUGH', '', 'ER1 OW0'], ['#:', 'OR', ' ', 'ER0'],
    ['#:', 'ORS', ' ', 'ER0 Z'], ['', 'OR', '', 'AO1 R'], [' ', 'ONE', '', 'W AH1 N'],
    ['', 'OW', '', 'OW1'], [' ', 'OVER', '', 'OW1 V ER0'], ['', 'OV', '', 'AH1 V'],
    ['', 'OUGHT', '', 'AO1 T'], ['', 'OUGH', '', 'AH1 F'], ['', 'OULD', '', 'UH1 D'],
    ['', 'OUR', '', 'AO1 R'], ['', 'OUS', '', 'AH0 S'], ['', 'OU', '', 'AW1'],
    ['', 'OY', '', 'OY1'], ['', 'OI', '', 'OY1'], ['', 'OO', '', 'UW1'],
    ['', 'OA', '', 'OW1'], ['', 'OE', '', 'OW1'], ['', 'OL', 'D', 'OW1 L'],
    ['', 'O', '^%', 'OW1'], ['', 'O', '^EN', 'OW1'], ['', 'O', ' ', 'OW1'],
    ['', 'O', '^^', 'AA1'], ['', 'O', '', 'AA1'],
  ],
  P: [['', 'PH', '', 'F'], [' ', 'P', 'N', ''], ['', 'PP', '', 'P'], ['', 'P', '', 'P']],
  Q: [['', 'QU', '', 'K W'], ['', 'Q', '', 'K']],
  R: [['', 'RR', '', 'R'], ['', 'R', '', 'R']],
  S: [
    ['', 'SH', '', 'SH'], ['#', 'SION', '', 'ZH AH0 N'], ['', 'SION', '', 'SH AH0 N'],
    ['', 'SC', '+', 'S'], ['#:', 'S', ' ', 'Z'], ['', 'SS', '', 'S'], ['', 'S', '', 'S'],
  ],
  T: [
    [' ', 'THE', ' ', 'DH AH0'], ['', 'TION', '', 'SH AH0 N'], ['', 'TURE', '', 'CH ER0'],
    ['', 'TCH', '', 'CH'], ['', 'TH', '', 'TH'], ['', 'TT', '', 'T'], ['', 'T', '', 'T'],
  ],
  U: [
    [' ', 'UN', 'I', 'Y UW1 N'], [' ', 'UN', '', 'AH1 N'], [' ', 'UPON', '', 'AH0 P AO1 N'],
    ['', 'UR', '#', 'Y UH1 R'], ['', 'UR', '', 'ER1'], ['', 'UY', '', 'AY1'],
    ['', 'UI', '', 'UW1'], ['', 'U', '^^', 'AH1'], ['', 'U', '^%', 'Y UW1'], ['', 'U', '', 'AH1'],
  ],
  V: [['', 'VIEW', '', 'V Y UW1'], ['', 'V', '', 'V']],
  W: [
    [' ', 'WERE', '', 'W ER1'], ['', 'WHERE', '', 'W EH1 R'], ['', 'WA', 'S', 'W AA1'],
    ['', 'WA', 'T', 'W AA1'], ['', 'WOR', '^', 'W ER1'], ['', 'WH', '', 'W'],
    ['', 'WR', '', 'R'], ['', 'W', '', 'W'],
  ],
  X: [[' ', 'X', '', 'Z'], ['', 'X', '', 'K S']],
  Y: [
    ['', 'YOUNG', '', 'Y AH1 NG'], [' ', 'YOU', '', 'Y UW1'], [' ', 'YES', '', 'Y EH1 S'],
    [' ', 'Y', '', 'Y'], ['#:^', 'Y', ' ', 'IY0'], ['#:^', 'Y', 'I', 'IY0'],
    [' :', 'Y', ' ', 'AY1'], [' :', 'Y', '#', 'AY1'], ['', 'Y', '', 'IH0'],
  ],
  Z: [['', 'ZZ', '', 'Z'], ['', 'Z', '', 'Z']],
};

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

/** One word to ARPAbet by rule alone, ignoring the lexicon. */
export function pronounce(word) {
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
