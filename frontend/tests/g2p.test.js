import test from 'node:test';
import assert from 'node:assert/strict';
import { phonemes, pronounce, transcribe } from '../src/speech/g2p.js';
import { LEXICON } from '../src/speech/lexicon.js';
import { GENERATED } from '../src/speech/lexicon-generated.js';

const said = (word) => phonemes(word).join(' ');

test('the rules read ordinary spelling', () => {
  assert.equal(said('cat'), 'K AE1 T');
  assert.equal(said('queen'), 'K W IY1 N');
  assert.equal(said('phone'), 'F OW1 N');
  assert.equal(said('sing'), 'S IH1 NG');
  assert.equal(said('nation'), 'N EY1 SH AH0 N');
});

test('silent letters stay silent', () => {
  assert.equal(said('knight'), 'N AY1 T');
  assert.equal(said('write'), 'R AY1 T');
  assert.equal(said('lamb'), 'L AE1 M');
});

test('the lexicon wins over the rules', () => {
  assert.equal(said('through'), 'TH R UW1');
  assert.equal(said('though'), 'DH OW1');
  assert.notEqual(said('though'), pronounce('though').join(' '));
  assert.equal(said('women'), 'W IH1 M IH0 N');
});

test('every phoneme is ARPAbet, every lexicon entry included', () => {
  const shape = /^[A-Z]{1,2}[0-2]?$/;
  for (const word of ['strength', 'awkward', 'journeys', 'rhythm', 'twelfth', 'science']) {
    for (const phone of phonemes(word)) assert.match(phone, shape);
  }
  for (const [word, spelling] of Object.entries({ ...GENERATED, ...LEXICON })) {
    assert.match(word, /^[a-z]+$/, `${word} should be plain lowercase`);
    for (const phone of spelling.split(' ')) assert.match(phone, shape, `${word}: ${phone}`);
  }
});

test('the generated lexicon is only what the rules get wrong', () => {
  // Anything the rules already read correctly is dead weight, and anything corrected by hand
  // belongs to lexicon.js alone, or regenerating would quietly undo the correction.
  for (const word of Object.keys(GENERATED)) {
    assert.ok(!LEXICON[word], `${word} is listed by hand and should not be generated too`);
    assert.notEqual(pronounce(word).join(' '), GENERATED[word], `${word} needs no entry`);
  }
  assert.equal(said('is'), 'IH1 Z');
  assert.equal(said('question'), 'K W EH1 S CH AH0 N');
});

test('the same word always reads the same way, and every word says something', () => {
  assert.deepEqual(phonemes('synthesizer'), phonemes('synthesizer'));
  for (const word of ['a', 'I', 'strength', 'xyzzy', 'Verstappen']) {
    assert.ok(phonemes(word).length > 0, `${word} said nothing`);
  }
});

test('transcribe spells out numbers before reading them', () => {
  const words = transcribe('Arsenal 3, Chelsea 1.').map((entry) => entry.word);
  assert.deepEqual(words, ['Arsenal', 'three', 'Chelsea', 'one']);
  assert.deepEqual(transcribe('2026').map((entry) => entry.word), ['twenty', 'twenty', 'six']);
});

test('nothing to read, nothing returned', () => {
  assert.deepEqual(phonemes(''), []);
  assert.deepEqual(phonemes('123'), []);
  assert.deepEqual(transcribe(''), []);
});
