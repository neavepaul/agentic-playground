/**
 * The words the letter-to-sound rules get wrong.
 *
 * English spelling is irregular enough that no rule set reads "though", "colonel" or "women"
 * correctly, so those words are listed instead. Only the exceptions are here: anything the
 * rules already handle is deliberately absent, which is what keeps this file small.
 *
 * tools/build-lexicon.mjs regenerates and extends this from CMUdict by keeping only the
 * entries where the rules and the dictionary disagree. Hand edits survive regeneration.
 *
 * Pure data; no imports, no browser.
 */

import { GENERATED } from './lexicon-generated.js';

export const LEXICON = {
  the: 'DH AH0', of: 'AH1 V', to: 'T UW1', one: 'W AH1 N', two: 'T UW1', once: 'W AH1 N S',
  said: 'S EH1 D', says: 'S EH1 Z', was: 'W AA1 Z', were: 'W ER1', are: 'AA1 R',
  who: 'HH UW1', whose: 'HH UW1 Z', what: 'W AH1 T', where: 'W EH1 R', there: 'DH EH1 R',
  their: 'DH EH1 R', they: 'DH EY1', you: 'Y UW1', your: 'Y AO1 R',
  could: 'K UH1 D', would: 'W UH1 D', should: 'SH UH1 D',
  through: 'TH R UW1', though: 'DH OW1', thought: 'TH AO1 T', enough: 'IH0 N AH1 F',
  rough: 'R AH1 F', tough: 'T AH1 F', laugh: 'L AE1 F', cough: 'K AO1 F',
  friend: 'F R EH1 N D', people: 'P IY1 P AH0 L', again: 'AH0 G EH1 N',
  against: 'AH0 G EH1 N S T', any: 'EH1 N IY0', many: 'M EH1 N IY0', money: 'M AH1 N IY0',
  come: 'K AH1 M', some: 'S AH1 M', done: 'D AH1 N', none: 'N AH1 N', love: 'L AH1 V',
  above: 'AH0 B AH1 V', move: 'M UW1 V', prove: 'P R UW1 V', heart: 'HH AA1 R T',
  break: 'B R EY1 K', great: 'G R EY1 T', both: 'B OW1 TH', most: 'M OW1 S T',
  only: 'OW1 N L IY0', other: 'AH1 DH ER0', mother: 'M AH1 DH ER0', brother: 'B R AH1 DH ER0',
  another: 'AH0 N AH1 DH ER0', women: 'W IH1 M IH0 N', woman: 'W UH1 M AH0 N',
  busy: 'B IH1 Z IY0', business: 'B IH1 Z N AH0 S', build: 'B IH1 L D', built: 'B IH1 L T',
  eye: 'AY1', eyes: 'AY1 Z', buy: 'B AY1', give: 'G IH1 V', live: 'L IH1 V', have: 'HH AE1 V',
  gone: 'G AO1 N', sure: 'SH UH1 R', sugar: 'SH UH1 G ER0', island: 'AY1 L AH0 N D',
  iron: 'AY1 ER0 N', often: 'AO1 F AH0 N', listen: 'L IH1 S AH0 N', castle: 'K AE1 S AH0 L',
  answer: 'AE1 N S ER0', sword: 'S AO1 R D', knee: 'N IY1', know: 'N OW1', knife: 'N AY1 F',
  write: 'R AY1 T', wrong: 'R AO1 NG', half: 'HH AE1 F', talk: 'T AO1 K', walk: 'W AO1 K',
  folk: 'F OW1 K', salmon: 'S AE1 M AH0 N', choir: 'K W AY1 ER0', chorus: 'K AO1 R AH0 S',
  character: 'K EH1 R IH0 K T ER0', machine: 'M AH0 SH IY1 N', chef: 'SH EH1 F',
  school: 'S K UW1 L', science: 'S AY1 AH0 N S', scene: 'S IY1 N', muscle: 'M AH1 S AH0 L',
  receipt: 'R IH0 S IY1 T', debt: 'D EH1 T', doubt: 'D AW1 T', climb: 'K L AY1 M',
  comb: 'K OW1 M', thumb: 'TH AH1 M', lamb: 'L AE1 M', autumn: 'AO1 T AH0 M',
  column: 'K AA1 L AH0 M', foreign: 'F AO1 R AH0 N', height: 'HH AY1 T', weight: 'W EY1 T',
  eight: 'EY1 T', series: 'S IH1 R IY0 Z', idea: 'AY0 D IY1 AH0', every: 'EH1 V R IY0',
  very: 'V EH1 R IY0', year: 'Y IH1 R', been: 'B IH1 N', early: 'ER1 L IY0', earth: 'ER1 TH',
  learn: 'L ER1 N', heard: 'HH ER1 D', search: 'S ER1 CH', world: 'W ER1 L D', word: 'W ER1 D',
  work: 'W ER1 K', worth: 'W ER1 TH', journey: 'JH ER1 N IY0', young: 'Y AH1 NG',
  country: 'K AH1 N T R IY0', touch: 'T AH1 CH', couple: 'K AH1 P AH0 L',
  trouble: 'T R AH1 B AH0 L', double: 'D AH1 B AH0 L', cousin: 'K AH1 Z AH0 N',
  blood: 'B L AH1 D', flood: 'F L AH1 D', door: 'D AO1 R', floor: 'F L AO1 R', poor: 'P UH1 R',
  four: 'F AO1 R', hour: 'AW1 ER0', our: 'AW1 ER0', water: 'W AO1 T ER0', father: 'F AA1 DH ER0',
  rather: 'R AE1 DH ER0', tomato: 'T AH0 M AA1 T OW0', potato: 'P AH0 T EY1 T OW0',
  data: 'D EY1 T AH0', radio: 'R EY1 D IY0 OW0', video: 'V IH1 D IY0 OW0',
  piano: 'P IY0 AE1 N OW0', zero: 'Z IH1 R OW0', hero: 'HH IH1 R OW0', photo: 'F OW1 T OW0',
  area: 'EH1 R IY0 AH0', korea: 'K AO0 R IY1 AH0',
  that: 'DH AE1 T', this: 'DH IH1 S', these: 'DH IY1 Z', those: 'DH OW1 Z',
  them: 'DH EH1 M', then: 'DH EH1 N', than: 'DH AE1 N', thus: 'DH AH1 S',
  with: 'W IH1 DH', within: 'W IH0 DH IH1 N', us: 'AH1 S', yes: 'Y EH1 S',
  city: 'S IH1 T IY0', weather: 'W EH1 DH ER0', whether: 'W EH1 DH ER0', either: 'IY1 DH ER0',
  together: 'T AH0 G EH1 DH ER0', gather: 'G AE1 DH ER0', neither: 'N IY1 DH ER0',
  pretty: 'P R IH1 T IY0', because: 'B IH0 K AO1 Z', about: 'AH0 B AW1 T',
};

/** The listed pronunciation for a lowercase word, or null when the rules should handle it.
 *  Hand-written entries win over generated ones, so a correction here is never overwritten. */
export function lookup(word) {
  const found = LEXICON[word] || GENERATED[word];
  return found ? found.split(' ') : null;
}
