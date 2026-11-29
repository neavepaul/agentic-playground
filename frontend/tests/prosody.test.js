import test from 'node:test';
import assert from 'node:assert/strict';
import { PLAIN, voiceOf } from '../src/speech/prosody.js';
import { speakable } from '../src/speech/g2p.js';
import { track } from '../src/speech/frames.js';

const tune = (symbols, options) => track(symbols, { ...PLAIN, ...options }).map((f) => f.f0);
const sentence = speakable('Pat the dog, then rest. Good news today.');

test('feeling shows up in pitch, pace and the size of the tune', () => {
  const tired = voiceOf({ mood: 'tired' });
  const pleased = voiceOf({ mood: 'pleased' });
  assert.ok(pleased.f0 > tired.f0, 'a pleased voice sits higher');
  assert.ok(pleased.pace > tired.pace, 'and moves faster');
  assert.ok(pleased.accent > tired.accent, 'and has more tune in it');
  assert.ok(pleased.pause < tired.pause, 'and leaves shorter gaps');
  assert.ok(pleased.brightness > tired.brightness, 'and is brighter');
});

test('the continuous numbers are used when they are there', () => {
  const low = voiceOf({ mood: 'content', energy: 0.1, valence: -0.5 });
  const high = voiceOf({ mood: 'content', energy: 0.9, valence: 0.5 });
  assert.ok(high.f0 - low.f0 > 10, 'energy and valence should move the pitch');
  assert.ok(high.pace > low.pace);
  // Same label, different numbers: the numbers must win, or the label was all that mattered.
  assert.notEqual(low.f0, voiceOf({ mood: 'content' }).f0);
});

test('a persona with nothing in it still says something sensible', () => {
  for (const persona of [null, undefined, {}, { mood: 'nonsense' }]) {
    const voice = voiceOf(persona);
    assert.ok(voice.f0 > 70 && voice.f0 < 200, `pitch out of range: ${voice.f0}`);
    assert.ok(voice.pace >= 0.6 && voice.pace <= 1.5);
    assert.ok(voice.brightness >= 0 && voice.brightness <= 1);
  }
});

test('nonsense numbers are clamped rather than believed', () => {
  const wild = voiceOf({ valence: 99, energy: -99, affect: { frustration: 1e9 } });
  assert.ok(Number.isFinite(wild.f0) && wild.f0 > 70 && wild.f0 < 200);
  assert.ok(wild.pace <= 1.5 && wild.pace >= 0.6);
});

test('a stressed sound is lifted above the line, an unstressed one is not', () => {
  const stressed = tune(['AX0', 'AA1', 'AX0'], { accent: 4 });
  const flat = tune(['AX0', 'AA1', 'AX0'], { accent: 0 });
  const peak = Math.max(...stressed) / Math.max(...flat);
  assert.ok(peak > 1.1, `the accent should lift the stressed sound, got ${peak.toFixed(3)}`);
  assert.ok(Math.abs(stressed[0] - flat[0]) < 0.5, 'but it should leave the unstressed one alone');
});

test('pitch falls across a phrase and starts again after a full stop', () => {
  // The tune is switched off here so the slow drift is the only thing moving.
  const line = tune(sentence, { accent: 0 });
  const lowest = Math.min(...line);
  const bottom = line.indexOf(lowest);
  assert.ok(line[0] > lowest + 2, 'the first phrase should sag');
  assert.ok(bottom < line.length - 1, 'and the sag should not just run to the end');
  assert.ok(Math.max(...line.slice(bottom + 1)) > lowest + 5, 'the next phrase should start afresh');
});

test('punctuation becomes silence, and a tired voice rests longer', () => {
  const brisk = track(sentence, { ...PLAIN, pause: 0.6 });
  const weary = track(sentence, { ...PLAIN, pause: 1.5 });
  assert.ok(weary.length > brisk.length, 'longer pauses should make a longer utterance');
  const quiet = brisk.filter((f) => f.av === 0 && f.af === 0).length;
  assert.ok(quiet > 10, `the pauses should be real silence, found ${quiet} frames`);
});

test('brightness reaches the synthesizer as the shape of the pulse', () => {
  const dull = track(['AA1'], { ...PLAIN, brightness: 0 })[0].tilt;
  const bright = track(['AA1'], { ...PLAIN, brightness: 1 })[0].tilt;
  assert.ok(bright > dull, 'a brighter voice should keep more of the corner');
  assert.ok(dull > 0 && bright < 1, 'and both should stay a usable filter coefficient');
});
