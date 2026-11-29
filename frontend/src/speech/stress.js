/**
 * Which syllable a word leans on, and what happens to the ones it does not.
 *
 * The letter-to-sound rules give every vowel its full value, but English does not say words
 * that way. Only the stressed syllable keeps its vowel; the rest collapse towards schwa, so
 * "business" is not BIZ-NESS but BIZ-nuss, and "policy" is POL-uh-see. Saying every vowel in
 * full is the single biggest thing that makes read-aloud English sound wrong, and it was by
 * far the commonest disagreement with the dictionary before this existed.
 *
 * Words in the lexicon never come through here: they arrive with their real stress already.
 * This is for everything else, names included, where a sensible guess beats none.
 *
 * Pure and browser-free; tested in tests/stress.test.js.
 */

const VOWELS = new Set(['IY', 'IH', 'EH', 'AE', 'AA', 'AO', 'UH', 'UW', 'AH', 'AX', 'ER',
  'EY', 'AY', 'OY', 'AW', 'OW']);

// These survive losing their stress. A diphthong keeps its movement, and ER is already the
// reduced vowel; the plain ones collapse.
const KEEPS_ITS_SHAPE = new Set(['IY', 'UW', 'ER', 'IH', 'EY', 'AY', 'OY', 'AW', 'OW']);

// Endings that pull the stress onto the syllable in front of them, as in naTIONal, elecTRICity.
const PULLS_STRESS_BACK = [
  ['SH', 'AH', 'N'], ['ZH', 'AH', 'N'], ['SH', 'AH', 'S'],
  ['IH', 'K'], ['IH', 'K', 'AH', 'L'], ['AH', 'T', 'IY'], ['IH', 'T', 'IY'],
  ['AH', 'B', 'AH', 'L'], ['IH', 'F', 'AY'],
];

const endsWith = (phones, tail) =>
  tail.length <= phones.length && tail.every((p, i) => phones[phones.length - tail.length + i] === p);

/** Where each vowel sits in a list of phonemes. One vowel, one syllable. */
export function syllables(phones) {
  return phones.map((p, i) => (VOWELS.has(p) ? i : -1)).filter((i) => i >= 0);
}

/**
 * Which syllable carries the stress, as an index into syllables(). English is irregular
 * enough that this is a guess, but a first-syllable guess is right more often than not for
 * the content words that reach it, and the listed endings cover the productive exceptions.
 */
export function stressed(phones) {
  const vowels = syllables(phones);
  if (vowels.length <= 1) return 0;
  for (const ending of PULLS_STRESS_BACK) {
    if (!endsWith(phones, ending)) continue;
    // The ending itself is unstressed; the syllable before it takes the weight.
    const firstOfEnding = phones.length - ending.length;
    const before = vowels.filter((at) => at < firstOfEnding);
    if (before.length > 0) return before.length - 1;
  }
  return 0;
}

/**
 * Phonemes with stress marked and unstressed vowels reduced. Everything keeps its consonants;
 * only vowels change, and only the ones that English lets go of.
 */
export function applyStress(phones) {
  const vowels = syllables(phones);
  if (vowels.length === 0) return phones.slice();
  const peak = vowels[stressed(phones)];
  return phones.map((phone, i) => {
    if (!VOWELS.has(phone)) return phone;
    if (i === peak) return `${phone}1`;
    return KEEPS_ITS_SHAPE.has(phone) ? `${phone}0` : 'AH0';
  });
}
