/**
 * The letter-to-sound rules, in the NRL style.
 *
 * Each rule is [left, matched, right, phonemes]: the letters in the middle become those
 * phonemes when the text either side fits the context patterns. The first rule that fits
 * wins, so they run specific before general and every letter ends with a catch-all.
 *
 * Context patterns: a space is a word edge, # one or more vowels, : zero or more consonants,
 * ^ one consonant, + a front vowel (E, I or Y), . a voiced consonant, % a suffix.
 *
 * The phonemes carry no stress marks. Which syllable a word leans on is not a property of
 * any one letter, so stress.js decides it afterwards, looking at the whole word.
 *
 * Pure data. Tested through g2p.js in tests/g2p.test.js.
 */

export const RULES = {
  A: [
    [' ', 'A', ' ', 'AH'], ['', 'AWAY', '', 'AH W EY'], ['', 'AW', '', 'AO'],
    [' ', 'ANY', '', 'EH N IY'], ['', 'AI', '', 'EY'], [' ', 'AY', '', 'EY'],
    // Word-final AY is the vowel of may, day and play, not of cat.
    ['', 'AY', ' ', 'EY'],
    ['', 'AIR', '', 'EH R'], ['', 'AU', '', 'AO'], ['', 'ALK', '', 'AO K'],
    ['#:', 'ALLY', '', 'AH L IY'], ['#:', 'AL', ' ', 'AH L'], ['', 'AL', '^', 'AO L'],
    [' :', 'ABLE', '', 'EY B AH L'], ['', 'ABLE', '', 'AH B AH L'],
    ['', 'ANG', '+', 'EY N JH'], ['', 'AR', 'O', 'AH R'], ['', 'AR', '#', 'EH R'],
    ['', 'AR', '', 'AA R'], ['', 'A', '^+#', 'EY'], ['', 'A', '^%', 'EY'],
    ['', 'A', '^+:#', 'AE'], ['', 'A', '', 'AE'],
  ],
  B: [[' ', 'BE', '^#', 'B IH'], ['', 'BB', '', 'B'], ['', 'B', '', 'B']],
  C: [
    [' ', 'CH', '^', 'K'], ['', 'CH', '', 'CH'], ['', 'CI', 'A', 'SH'],
    ['', 'CI', 'O', 'SH'], ['', 'CI', 'EN', 'SH'], ['', 'CK', '', 'K'],
    ['', 'CC', '+', 'K S'], ['', 'CC', '', 'K'], ['', 'C', '+', 'S'], ['', 'C', '', 'K'],
  ],
  D: [
    ['#:', 'DED', ' ', 'D IH D'], ['.E', 'D', ' ', 'D'], ['#:^E', 'D', ' ', 'T'],
    [' ', 'DE', '^#', 'D IH'], ['', 'DG', '+', 'JH'], ['', 'DD', '', 'D'], ['', 'D', '', 'D'],
  ],
  E: [
    ['#:', 'E', ' ', ''], [' :', 'E', ' ', 'IY'], ['#', 'ED', ' ', 'D'],
    ['', 'EV', 'ER', 'EH V'], ['', 'EE', '', 'IY'], ['', 'EARN', '', 'ER N'],
    [' ', 'EAR', '^', 'ER'], ['', 'EAD', '', 'EH D'],
    // A word-final EA is one sound, as in sea and Chelsea. The handful that are two, area
    // and idea, are listed in the lexicon: as a rule it put a spare vowel on every name.
    ['', 'EA', 'SU', 'EH'], ['', 'EA', '', 'IY'], ['', 'EIGH', '', 'EY'],
    ['', 'EI', '', 'IY'], [' ', 'EYE', '', 'AY'], ['', 'EY', '', 'IY'],
    ['', 'EU', '', 'Y UW'], ['', 'EW', '', 'Y UW'], ['', 'ER', ' ', 'ER'],
    ['', 'ER', '#', 'EH R'], ['', 'ER', '', 'ER'], ['', 'E', '^%', 'IY'],
    ['', 'E', '^+:#', 'EH'], ['', 'E', '', 'EH'],
  ],
  F: [['', 'FUL', '', 'F UH L'], ['', 'FF', '', 'F'], ['', 'F', '', 'F']],
  G: [
    ['', 'GIV', '', 'G IH V'], [' ', 'G', 'I^', 'G'], ['', 'GE', 'T', 'G EH'],
    ['', 'GG', '', 'G'], ['', 'GH', '', ''], ['', 'G', '+', 'JH'], ['', 'G', '', 'G'],
  ],
  H: [[' ', 'HAV', '', 'HH AE V'], [' ', 'HERE', '', 'HH IY R'], ['', 'H', '', 'HH']],
  I: [
    [' ', 'IN', '', 'IH N'], [' ', 'I', ' ', 'AY'], ['', 'IGH', '', 'AY'],
    ['', 'ILD', '', 'AY L D'], ['', 'IND', ' ', 'AY N D'], ['', 'IGN', ' ', 'AY N'],
    ['', 'IGN', '^', 'AY N'], ['', 'IQUE', '', 'IY K'], ['', 'IE', '', 'IY'],
    // I is long when something follows the consonant after it (bike, silent), short otherwise.
    ['', 'I', '^%', 'AY'], ['', 'IR', '', 'ER'], ['', 'I', 'ON', 'AY'], ['', 'I', '', 'IH'],
  ],
  J: [['', 'J', '', 'JH']],
  K: [[' ', 'K', 'N', ''], ['', 'K', '', 'K']],
  L: [['', 'LO', 'C#', 'L OW'], ['#:^', 'L', '%', 'AH L'], ['', 'LL', '', 'L'], ['', 'L', '', 'L']],
  M: [['', 'MB', ' ', 'M'], ['', 'MM', '', 'M'], ['', 'M', '', 'M']],
  N: [
    ['E', 'NG', '+', 'N JH'], ['', 'NGL', '%', 'NG G AH L'], ['', 'NG', 'R', 'NG G'],
    ['', 'NG', '#', 'NG G'], ['', 'NG', '', 'NG'], ['', 'NN', '', 'N'], ['', 'N', '', 'N'],
  ],
  O: [
    ['', 'OF', ' ', 'AH V'], ['', 'OROUGH', '', 'ER OW'], ['#:', 'OR', ' ', 'ER'],
    ['#:', 'ORS', ' ', 'ER Z'], ['', 'OR', '', 'AO R'], [' ', 'ONE', '', 'W AH N'],
    ['', 'OW', '', 'OW'], [' ', 'OVER', '', 'OW V ER'], ['', 'OV', '', 'AH V'],
    ['', 'OUGHT', '', 'AO T'], ['', 'OUGH', '', 'AH F'], ['', 'OULD', '', 'UH D'],
    ['', 'OUR', '', 'AO R'], ['', 'OUS', '', 'AH S'], ['', 'OU', '', 'AW'],
    ['', 'OY', '', 'OY'], ['', 'OI', '', 'OY'], ['', 'OO', '', 'UW'],
    ['', 'OA', '', 'OW'], ['', 'OE', '', 'OW'], ['', 'OL', 'D', 'OW L'],
    ['', 'O', '^%', 'OW'], ['', 'O', '^EN', 'OW'], ['', 'O', ' ', 'OW'],
    ['', 'O', '^^', 'AA'], ['', 'O', '', 'AA'],
  ],
  P: [['', 'PH', '', 'F'], [' ', 'P', 'N', ''], ['', 'PP', '', 'P'], ['', 'P', '', 'P']],
  Q: [['', 'QU', '', 'K W'], ['', 'Q', '', 'K']],
  R: [['', 'RR', '', 'R'], ['', 'R', '', 'R']],
  S: [
    ['', 'SH', '', 'SH'], ['#', 'SION', '', 'ZH AH N'], ['', 'SION', '', 'SH AH N'],
    ['', 'SC', '+', 'S'],
    // A final S is voiced only after a voiced sound: dogs has a Z, cats does not.
    ['.', 'S', ' ', 'Z'], ['#', 'S', ' ', 'Z'],
    ['', 'SS', '', 'S'], ['', 'S', '', 'S'],
  ],
  T: [
    [' ', 'THE', ' ', 'DH AH'], ['', 'TION', '', 'SH AH N'], ['', 'TURE', '', 'CH ER'],
    ['', 'TCH', '', 'CH'], ['', 'TH', '', 'TH'], ['', 'TT', '', 'T'], ['', 'T', '', 'T'],
  ],
  U: [
    [' ', 'UN', 'I', 'Y UW N'], [' ', 'UN', '', 'AH N'], [' ', 'UPON', '', 'AH P AO N'],
    ['', 'UR', '#', 'Y UH R'], ['', 'UR', '', 'ER'], ['', 'UY', '', 'AY'],
    ['', 'UI', '', 'UW'], ['', 'U', '^^', 'AH'], ['', 'U', '^%', 'Y UW'], ['', 'U', '', 'AH'],
  ],
  V: [['', 'VIEW', '', 'V Y UW'], ['', 'V', '', 'V']],
  W: [
    [' ', 'WERE', '', 'W ER'], ['', 'WHERE', '', 'W EH R'], ['', 'WA', 'S', 'W AA'],
    ['', 'WA', 'T', 'W AA'], ['', 'WOR', '^', 'W ER'], ['', 'WH', '', 'W'],
    ['', 'WR', '', 'R'], ['', 'W', '', 'W'],
  ],
  X: [[' ', 'X', '', 'Z'], ['', 'X', '', 'K S']],
  Y: [
    ['', 'YOUNG', '', 'Y AH NG'], [' ', 'YOU', '', 'Y UW'], [' ', 'YES', '', 'Y EH S'],
    [' ', 'Y', '', 'Y'], ['#:^', 'Y', ' ', 'IY'], ['#:^', 'Y', 'I', 'IY'],
    [' :', 'Y', ' ', 'AY'], [' :', 'Y', '#', 'AY'], ['', 'Y', '', 'IH'],
  ],
  Z: [['', 'ZZ', '', 'Z'], ['', 'Z', '', 'Z']],
};
