import test from 'node:test';
import assert from 'node:assert/strict';
import { score } from '../src/voicebox.js';

test('the same words always make the same chords', () => {
  assert.deepEqual(score('Good. Very good.'), score('Good. Very good.'));
  assert.notDeepEqual(score('Good.'), score('Bad.'));
});

test('one chord per word, two or three tones each, in time order', () => {
  const chords = score('Stubborn problem, good. Best kind.');
  assert.equal(chords.length, 5);
  for (const chord of chords) assert.ok(chord.freqs.length >= 2 && chord.freqs.length <= 3);
  for (let i = 1; i < chords.length; i++) assert.ok(chords[i].at > chords[i - 1].at);
});

test('a question climbs at the end', () => {
  const question = score('Ready, question?').at(-1);
  const plain = score('Ready, question').at(-1);
  assert.ok(question.freqs[0] > plain.freqs[0]);
  assert.ok(question.dur > plain.dur);
});

test('mood moves the register and pace', () => {
  const tired = score('I check now.', 'tired');
  const pleased = score('I check now.', 'pleased');
  assert.ok(tired[0].freqs[0] < pleased[0].freqs[0]);
  assert.ok(tired.at(-1).at > pleased.at(-1).at);
  assert.deepEqual(score('Hi.', 'nonsense'), score('Hi.', 'content'));
});

test('nothing to say, nothing played; long answers are capped', () => {
  assert.deepEqual(score(''), []);
  assert.deepEqual(score('...?'), []);
  assert.equal(score('word '.repeat(500)).length, 60);
});
