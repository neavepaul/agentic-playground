import test from 'node:test';
import assert from 'node:assert/strict';
import { track } from '../src/speech/frames.js';

// What the mouth is doing, read straight off the parameter track: these are the cues a
// listener actually uses to tell one consonant from another, so they are worth pinning down.
const frames = (symbols) => track(symbols, {});
const breathy = (symbols) => frames(symbols).filter((f) => f.af > 0.15 && f.av < 0.1).length;
const releases = (symbols) => frames(symbols).filter((f, i, all) => f.af > 0.5 && (i === 0 || all[i - 1].af <= 0.5)).length;

function atBurst(symbols) {
  const all = frames(symbols);
  return all[all.findIndex((f) => f.af > 0.5)];
}

function atVoicing(symbols) {
  const all = frames(symbols);
  const burst = all.findIndex((f) => f.af > 0.5);
  return all[all.findIndex((f, i) => i > burst && f.av > 0.6)];
}

test('a p is held longer than a b, because the breath keeps going', () => {
  assert.ok(breathy(['P', 'AA1']) > 8, 'p should be followed by real aspiration');
  assert.ok(breathy(['B', 'AA1']) <= 2, 'b should release almost straight into the vowel');
  assert.ok(breathy(['K', 'AA1']) > breathy(['G', 'AA1']), 'k should outlast g');
});

test('where the mouth shut shows up in the second formant', () => {
  // The closure is silence, so this is the only thing telling a b from a d from a g.
  assert.ok(Math.abs(atBurst(['B', 'AA1']).f[1] - 750) < 60, 'b should point at the lips');
  assert.ok(Math.abs(atBurst(['D', 'AA1']).f[1] - 1750) < 60, 'd should point behind the teeth');
  assert.ok(Math.abs(atBurst(['G', 'AA1']).f[1] - 2200) < 60, 'g should point at the soft palate');
});

test('and it is still audible once the voice comes back', () => {
  const lips = atVoicing(['B', 'AA1']).f[1];
  const teeth = atVoicing(['D', 'AA1']).f[1];
  const palate = atVoicing(['G', 'AA1']).f[1];
  assert.ok(lips < teeth && teeth < palate, `expected rising order, got ${[lips, teeth, palate]}`);
  assert.ok(palate - lips > 500, 'the three should be clearly apart, not nearly the same');
});

test('a stop against another stop is never released', () => {
  assert.equal(releases(['AE1', 'K', 'T']), 1, 'act has one burst, on the t');
  assert.equal(releases(['AE1', 'K', 'AH0', 'T']), 2, 'but a vowel between them gives two');
});

test('the third formant dives ahead of an r', () => {
  const beforeR = Math.min(...frames(['AA1', 'R']).map((f) => f.f[2]));
  const beforeN = Math.min(...frames(['AA1', 'N']).map((f) => f.f[2]));
  assert.ok(beforeR < beforeN - 100, `r should pull F3 down: ${beforeR} against ${beforeN}`);
});

test('an l is light before a vowel and dark after one', () => {
  const light = frames(['L', 'IY1']);
  const dark = frames(['IY1', 'L']);
  const onset = light[Math.floor(light.length * 0.15)].f[1];
  const coda = dark[Math.floor(dark.length * 0.85)].f[1];
  assert.ok(onset > coda + 200, `light l should sit higher: ${onset} against ${coda}`);
});

test('an unstressed vowel drifts towards the middle of the mouth', () => {
  const middle = (symbols) => frames(symbols)[Math.floor(frames(symbols).length / 2)].f[1];
  const stressed = middle(['AA1']);
  const unstressed = middle(['AA0']);
  assert.ok(unstressed > stressed, 'AA should rise towards schwa when unstressed');
  assert.ok(unstressed < 1500, 'but it should not arrive there');
  assert.ok(middle(['IY1']) > middle(['IY0']), 'and IY should fall towards it');
});

test('an affricate is a stop that opens into a fricative', () => {
  const plain = breathy(['T', 'IY1']);
  const affricate = breathy(['CH', 'IY1']);
  assert.ok(affricate > plain, `ch should hiss longer than t: ${affricate} against ${plain}`);
});
