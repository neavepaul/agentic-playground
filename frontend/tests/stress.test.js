import test from 'node:test';
import assert from 'node:assert/strict';
import { applyStress, stressed, syllables } from '../src/speech/stress.js';
import { pronounce, sounds } from '../src/speech/g2p.js';

const marks = (phones) => phones.filter((p) => p.endsWith('1')).length;

test('one vowel is one syllable', () => {
  assert.deepEqual(syllables(['K', 'AE', 'T']), [1]);
  assert.deepEqual(syllables(['B', 'AE', 'N', 'AE', 'N', 'AE']), [1, 3, 5]);
  assert.deepEqual(syllables(['S', 'T', 'R']), []);
});

test('a word leans on exactly one syllable, never none and never all', () => {
  // The rules used to mark every vowel, which put a pitch accent on every syllable.
  for (const word of ['cat', 'banana', 'information', 'yesterday', 'computer', 'strength']) {
    const said = pronounce(word);
    assert.equal(marks(said), 1, `${word} came out as ${said.join(' ')}`);
  }
});

test('unstressed vowels let go, except the ones English keeps', () => {
  const reduced = applyStress(['K', 'AA', 'N', 'T', 'AE', 'K', 'T']);
  assert.equal(reduced[1], 'AA1', 'the stressed vowel keeps its value');
  assert.equal(reduced[4], 'AH0', 'and the unstressed one collapses to schwa');
  // A diphthong keeps its movement and IH stays itself; both would be wrong as schwa.
  const kept = applyStress(['M', 'EY', 'B', 'IY']);
  assert.deepEqual(kept, ['M', 'EY1', 'B', 'IY0']);
  assert.deepEqual(applyStress(['M', 'AA', 'D', 'IH', 'N']), ['M', 'AA1', 'D', 'IH0', 'N']);
});

test('some endings pull the stress back off themselves', () => {
  // nation leans on its first syllable, not on the -tion.
  assert.equal(stressed(['N', 'EY', 'SH', 'AH', 'N']), 0);
  assert.deepEqual(pronounce('nation'), ['N', 'EY1', 'SH', 'AH0', 'N']);
  const long = pronounce('information');
  assert.equal(long[long.indexOf('EY1')], 'EY1', 'information leans on its EY');
  assert.equal(marks(long), 1);
});

test('a word with one syllable keeps its vowel whole', () => {
  for (const word of ['cat', 'dog', 'strength', 'through']) {
    const said = sounds(word);
    const marked = applyStress(said);
    assert.equal(marks(marked), 1);
    assert.ok(!marked.includes('AH0'), `${word} should not have reduced anything`);
  }
});

test('consonants are never touched, and nothing is dropped', () => {
  const before = sounds('splendid');
  const after = applyStress(before);
  assert.equal(before.length, after.length);
  before.forEach((phone, i) => {
    assert.equal(after[i].replace(/[0-2]$/, ''), /[0-2]/.test(after[i]) ? after[i].slice(0, -1) : phone);
  });
  assert.deepEqual(applyStress([]), []);
  assert.deepEqual(applyStress(['S', 'T']), ['S', 'T']);
});
