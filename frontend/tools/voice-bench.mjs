/**
 * Render the standard voice test set to WAVs and measure it.
 *
 * Every change to the synthesizer is judged against the same text, the same seed and the same
 * measurements, so two runs can be compared honestly. Acoustic numbers cannot tell you whether
 * a voice is intelligible, so the WAVs are the point and the figures are the guard rails.
 *
 * A dev tool: never imported by the app and never bundled.
 *
 *   node tools/voice-bench.mjs --out <dir> [--label before]
 *
 * Writes <dir>/<label>-lines.wav and <dir>/<label>-pairs.wav, and prints the measurements.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { speakable } from '../src/speech/g2p.js';
import { FRAME_MS, track } from '../src/speech/frames.js';
import { RATE, render } from '../src/speech/klatt.js';
import { PLAIN, voiceOf } from '../src/speech/prosody.js';

// The five lines the voice has been judged on since the beginning, kept unchanged.
const LINES = [
  ['Hello. I am Kip.', PLAIN],
  ['Arsenal three, Chelsea one. Shall I check again?', PLAIN],
  ['The weather in Bengaluru is twenty eight degrees.', voiceOf({ mood: 'pleased', energy: 0.85, valence: 0.7 })],
  ['I am rather tired now.', voiceOf({ mood: 'tired', energy: 0.12, valence: -0.3 })],
  ['Pat the dog. Good cat. Big bag.', PLAIN],
];

// Minimal pairs: each pair differs in exactly one consonant, so if the two sound alike that
// consonant is not being made. Voicing, place, and sibilant shape in turn.
const PAIRS = [
  ['pat', 'bat'], ['tie', 'die'], ['coat', 'goat'],
  ['sip', 'ship'], ['fan', 'van'], ['sue', 'zoo'],
];

function wav(chunks) {
  const total = chunks.reduce((n, c) => n + c.length, 0);
  const buf = Buffer.alloc(44 + total * 2);
  buf.write('RIFF', 0); buf.writeUInt32LE(36 + total * 2, 4); buf.write('WAVE', 8);
  buf.write('fmt ', 12); buf.writeUInt32LE(16, 16); buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22); buf.writeUInt32LE(RATE, 24); buf.writeUInt32LE(RATE * 2, 28);
  buf.writeUInt16LE(2, 32); buf.writeUInt16LE(16, 34);
  buf.write('data', 36); buf.writeUInt32LE(total * 2, 40);
  let at = 44;
  for (const chunk of chunks) {
    for (const sample of chunk) {
      buf.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(sample * 32767))), at);
      at += 2;
    }
  }
  return buf;
}

const silence = (seconds) => new Float32Array(Math.round(RATE * seconds));

function say(text, voice) {
  const symbols = speakable(text).slice(0, 220);
  const settings = { ...voice, question: text.trim().endsWith('?') };
  const frames = track(symbols, settings);
  const started = process.hrtime.bigint();
  const pcm = render(frames, settings);
  const ms = Number(process.hrtime.bigint() - started) / 1e6;
  return { pcm, frames, ms };
}

function checksum(pcm) {
  const bits = new Uint32Array(pcm.buffer);
  let h = 2166136261 >>> 0;
  for (const word of bits) {
    h = Math.imul(h ^ (word & 0xffff), 16777619) >>> 0;
    h = Math.imul(h ^ (word >>> 16), 16777619) >>> 0;
  }
  return h.toString(16);
}

function magnitude(pcm, from, size, hz) {
  const bin = Math.round((hz * size) / RATE);
  let re = 0;
  let im = 0;
  for (let i = 0; i < size; i += 1) {
    const window = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / size);
    const angle = (2 * Math.PI * bin * i) / size;
    re += (pcm[from + i] || 0) * window * Math.cos(angle);
    im -= (pcm[from + i] || 0) * window * Math.sin(angle);
  }
  return 20 * Math.log10(Math.max(Math.sqrt(re * re + im * im), 1e-9));
}

const db = (x) => (20 * Math.log10(Math.max(x, 1e-9))).toFixed(1);

function levels(pcm) {
  let peak = 0;
  let sum = 0;
  for (const sample of pcm) {
    peak = Math.max(peak, Math.abs(sample));
    sum += sample * sample;
  }
  return { peak, rms: Math.sqrt(sum / pcm.length) };
}

/** How abruptly the loudest burst in the utterance starts, in milliseconds. */
function attack(frames) {
  let best = 0;
  let rise = 0;
  frames.forEach((frame, i) => {
    const before = frames[i - 1];
    if (!before || frame.af <= before.af) return;
    const step = frame.af - before.af;
    if (step > best) {
      best = step;
      rise = step;
    }
  });
  return { step: rise, ms: rise > 0 ? FRAME_MS : 0 };
}

const options = {};
for (let i = 2; i < process.argv.length; i += 2) options[process.argv[i].replace(/^--/, '')] = process.argv[i + 1];
const out = options.out || '.';
const label = options.label || 'voice';
mkdirSync(out, { recursive: true });

console.log('text'.padEnd(52) + 'secs   render   RTF    peak    rms   checksum');
const lineChunks = [];
let renderMs = 0;
let audioMs = 0;
for (const [text, voice] of LINES) {
  const { pcm, ms } = say(text, voice);
  const { peak, rms } = levels(pcm);
  const seconds = pcm.length / RATE;
  renderMs += ms;
  audioMs += seconds * 1000;
  console.log(text.slice(0, 50).padEnd(52)
    + seconds.toFixed(2).padStart(5)
    + ms.toFixed(0).padStart(8) + 'ms'
    + (ms / (seconds * 1000)).toFixed(3).padStart(7)
    + db(peak).padStart(7) + db(rms).padStart(7)
    + '   ' + checksum(pcm));
  lineChunks.push(pcm, silence(0.7));
}
writeFileSync(join(out, `${label}-lines.wav`), wav(lineChunks));

console.log('\nminimal pairs (each said twice, the two words one after the other)');
const pairChunks = [];
for (const [a, b] of PAIRS) {
  const first = say(a, PLAIN);
  const second = say(b, PLAIN);
  const strength = attack(first.frames);
  console.log('  ' + (a + ' / ' + b).padEnd(14)
    + 'burst step ' + strength.step.toFixed(2)
    + '   frames ' + first.frames.length + '/' + second.frames.length);
  pairChunks.push(first.pcm, silence(0.35), second.pcm, silence(0.35),
    first.pcm, silence(0.35), second.pcm, silence(1.1));
}
writeFileSync(join(out, `${label}-pairs.wav`), wav(pairChunks));

const vowel = (symbol) => render(track([symbol, symbol, symbol], PLAIN), PLAIN);
console.log('\nvowel formant balance (dB relative to F1) and spectral slope');
const targets = { IY: [270, 2290, 3010], EH: [530, 1840, 2480], AA: [730, 1090, 2440], UW: [300, 870, 2240] };
for (const [name, hz] of Object.entries(targets)) {
  const pcm = vowel(name + '1');
  const mid = Math.floor(pcm.length / 2) - 512;
  const at = hz.map((f) => magnitude(pcm, mid, 1024, f));
  const slope = (magnitude(pcm, mid, 1024, 4000) - magnitude(pcm, mid, 1024, 1000)) / 2;
  console.log('  ' + name.padEnd(4)
    + 'F2 ' + (at[1] - at[0]).toFixed(1).padStart(6)
    + '   F3 ' + (at[2] - at[0]).toFixed(1).padStart(6)
    + '   slope ' + slope.toFixed(1).padStart(6) + ' dB/oct');
}

console.log('\ntotal ' + (audioMs / 1000).toFixed(1) + 's of audio in ' + renderMs.toFixed(0)
  + 'ms, real-time factor ' + (renderMs / audioMs).toFixed(3));
console.log('wrote ' + join(out, label + '-lines.wav') + ' and ' + join(out, label + '-pairs.wav'));
