import test from 'node:test';
import assert from 'node:assert/strict';
import { track } from '../src/speech/frames.js';
import { RATE, render } from '../src/speech/klatt.js';

const say = (symbols, options) => render(track(symbols, options), options);
const middle = (pcm) => Math.floor(pcm.length / 2);

// A plain DFT bin, windowed. Slow, but it means a test can ask what a sound actually sounds like.
function magnitude(pcm, from, size, bin) {
  let re = 0;
  let im = 0;
  for (let i = 0; i < size; i += 1) {
    const window = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / size);
    const angle = (2 * Math.PI * bin * i) / size;
    re += pcm[from + i] * window * Math.cos(angle);
    im -= pcm[from + i] * window * Math.sin(angle);
  }
  return Math.sqrt(re * re + im * im);
}

function energy(pcm, low, high, size = 1024) {
  const from = middle(pcm) - size / 2;
  let total = 0;
  for (let bin = 0; bin < size / 2; bin += 1) {
    const freq = (bin * RATE) / size;
    if (freq >= low && freq <= high) total += magnitude(pcm, from, size, bin);
  }
  return total;
}

function loudestNear(pcm, target, spread = 0.3, size = 1024) {
  const from = middle(pcm) - size / 2;
  let best = 0;
  let at = 0;
  for (let bin = 0; bin < size / 2; bin += 1) {
    const freq = (bin * RATE) / size;
    if (Math.abs(freq - target) > target * spread) continue;
    const mag = magnitude(pcm, from, size, bin);
    if (mag > best) {
      best = mag;
      at = freq;
    }
  }
  return at;
}

// The period is checked against the one that was asked for, not searched for blindly:
// plain autocorrelation happily locks onto twice the period and calls it an octave lower.
function periodHz(pcm, expected, size = 1024) {
  const from = middle(pcm) - size / 2;
  const ideal = RATE / expected;
  let best = -Infinity;
  let bestLag = ideal;
  for (let lag = Math.floor(ideal * 0.8); lag <= Math.ceil(ideal * 1.2); lag += 1) {
    let sum = 0;
    for (let i = 0; i < size; i += 1) sum += pcm[from + i] * pcm[from + i + lag];
    if (sum > best) {
      best = sum;
      bestLag = lag;
    }
  }
  return RATE / bestLag;
}

test('the same words always make the same sound, sample for sample', () => {
  const once = say(['HH', 'EH1', 'L', 'OW1'], {});
  const again = say(['HH', 'EH1', 'L', 'OW1'], {});
  assert.equal(once.length, again.length);
  for (let i = 0; i < once.length; i += 1) assert.equal(once[i], again[i]);
  assert.notDeepEqual(Array.from(say(['IY1'], {})), Array.from(say(['AA1'], {})));
});

test('samples stay in range, finite, and centred on silence', () => {
  const pcm = say(['S', 'AE1', 'N', 'D', 'W', 'IH0', 'CH'], {});
  let sum = 0;
  for (const sample of pcm) {
    assert.ok(Number.isFinite(sample), 'sample was not a number');
    assert.ok(Math.abs(sample) <= 1, `sample ${sample} is outside the range`);
    sum += sample;
  }
  assert.ok(Math.abs(sum / pcm.length) < 0.01, 'the signal drifts off centre');
});

test('every frame becomes its own slice of samples', () => {
  const frames = track(['AA1', 'M', 'IY1'], {});
  const perFrame = (RATE * 5) / 1000;
  assert.equal(render(frames, {}).length, frames.length * perFrame);
  assert.ok(frames.length > 20, 'three sounds should be more than a moment');
});

test('nothing to say makes no sound', () => {
  assert.equal(track([], {}).length, 0);
  assert.equal(render([], {}).length, 0);
});

test('each vowel puts its energy where its formants are', () => {
  const ee = say(['IY1', 'IY1', 'IY1'], {});
  const ah = say(['AA1', 'AA1', 'AA1'], {});
  // IY is the bright one: its second formant sits up at 2290, where AA has nothing.
  assert.ok(energy(ee, 1800, 2600) > energy(ah, 1800, 2600) * 2, 'IY should outshine AA up high');
  // AA is the open one: its first formant is way up at 730 rather than down at 270.
  const low = loudestNear(ah, 730, 0.2);
  assert.ok(Math.abs(low - 730) < 730 * 0.15, `AA first formant landed at ${low}`);
});

test('an ess is hiss, and it sits high up', () => {
  const ess = say(['S', 'S', 'S'], {});
  assert.ok(energy(ess, 4000, 7500) > energy(ess, 0, 1000) * 5, 'S should be mostly high frequency');
});

test('the voice sits at the pitch it was given', () => {
  // accent: 0 takes the tune off, leaving the carrier pitch on its own to be measured.
  for (const asked of [80, 110, 160]) {
    const pcm = say(['AA1', 'AA1', 'AA1'], { f0: asked, accent: 0 });
    const heard = periodHz(pcm, asked);
    assert.ok(Math.abs(heard - asked) < asked * 0.08, `asked ${asked} Hz, heard ${heard.toFixed(1)}`);
  }
});

test('stress and pace change how long a sound lasts', () => {
  assert.ok(track(['AA1'], {}).length > track(['AA0'], {}).length, 'stressed should last longer');
  assert.ok(track(['AA1'], { pace: 2 }).length < track(['AA1'], {}).length, 'pace should hurry it');
});

test('a question lifts at the end', () => {
  const plain = track(['AA1', 'M', 'IY1'], {});
  const asked = track(['AA1', 'M', 'IY1'], { question: true });
  assert.ok(asked.at(-1).f0 > plain.at(-1).f0 * 1.2, 'a question should end higher');
  assert.ok(Math.abs(asked[0].f0 - plain[0].f0) < 1, 'but it should start the same');
});
