import test from 'node:test';
import assert from 'node:assert/strict';
import { sentences } from '../src/speech/remote.js';

test('a reply is broken where a speaker would breathe', () => {
  assert.deepEqual(sentences('Hello. I am Kip.'), ['Hello.', 'I am Kip.']);
  assert.deepEqual(sentences('Ready? Yes! Go.'), ['Ready?', 'Yes!', 'Go.']);
  // The punctuation stays on, because it is what tells the voice how to end the line.
  assert.ok(sentences('Shall I check again?')[0].endsWith('?'));
});

test('a sentence too long for one breath is split at its clauses', () => {
  const long = `The embedding model loads once at boot and stays in memory, ${'so looking something up is quick, '.repeat(8)}which is the point.`;
  const parts = sentences(long);
  assert.ok(parts.length > 1, 'it should not be sent as one piece');
  for (const part of parts) assert.ok(part.length <= 240, `too long: ${part.length}`);
  // Nothing is dropped: every word still arrives, in order.
  const joined = parts.join(' ').replace(/\s+/g, ' ');
  assert.equal(joined.replace(/\s+/g, ''), long.replace(/\s+/g, ''));
});

test('nothing to say asks for nothing', () => {
  assert.deepEqual(sentences(''), []);
  assert.deepEqual(sentences(null), []);
  assert.deepEqual(sentences('   '), []);
});

test('a very long answer is capped rather than queued forever', () => {
  const many = 'This is a sentence. '.repeat(40);
  assert.ok(sentences(many).length <= 12, 'the screen has the rest');
});
