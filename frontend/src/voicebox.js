/**
 * Kip's voice box: his replies played as chords, the way an Eridian talks, built by code
 * with no model and no audio files. The same words always make the same music; mood
 * moves the key, register and pace. An optional "translator" then says the words in
 * English with the browser's own speech.
 *
 * score() is pure (tested in tests/voicebox.test.js); play() and the toggle need a browser.
 */

import { speak, stopVoice } from './speech/voice.js';
import { speakRemote, stopRemote } from './speech/remote.js';
import { PLAIN, voiceOf } from './speech/prosody.js';

const MODES = ['off', 'chords', 'translated'];
const LABELS = { off: 'Voice off', chords: 'Chords', translated: 'Chords + English' };
const STORE = 'kip-voice';

// Scale steps (semitones) and register per mood; unknown moods sound "content".
const MOODS = {
  pleased: { root: 62, scale: [0, 2, 4, 7, 9], pace: 1.15, bright: 1 },
  content: { root: 60, scale: [0, 2, 4, 7, 9], pace: 1, bright: 0.7 },
  curious: { root: 63, scale: [0, 2, 5, 7, 10], pace: 1.1, bright: 0.8 },
  concerned: { root: 55, scale: [0, 3, 5, 7, 10], pace: 0.85, bright: 0.3 },
  determined: { root: 57, scale: [0, 2, 3, 7, 8], pace: 1.25, bright: 0.5 },
  tired: { root: 52, scale: [0, 3, 5, 7, 10], pace: 0.7, bright: 0.2 },
};

const MAX_WORDS = 60; // a long answer gets its opening said; the screen has the rest

function hash(word) {
  let h = 2166136261;
  for (const ch of word) h = Math.imul(h ^ ch.codePointAt(0), 16777619);
  return h >>> 0;
}

const hz = (midi) => 440 * 2 ** ((midi - 69) / 12);

function note(mood, degree) {
  const { scale, root } = mood;
  const octave = Math.floor(degree / scale.length);
  return root + 12 * octave + scale[((degree % scale.length) + scale.length) % scale.length];
}

/**
 * Text -> a list of chords: { at, dur, freqs, gain } in seconds and Hz.
 * Each word is one chord (two or three tones picked by its hash); commas and full stops
 * are rests; a sentence ending in "?" climbs, as Kip's questions do.
 */
export function score(text, moodName = 'content') {
  const mood = MOODS[moodName] || MOODS.content;
  const tokens = String(text || '').toLowerCase().match(/[\p{L}\p{N}']+|[.,!?;:]/gu) || [];
  const chords = [];
  let at = 0;
  let words = 0;
  let sentence = [];
  const close = (mark) => {
    if (mark === '?' && sentence.length) {
      // The question lift: the last chord moves up a fifth and holds.
      const last = sentence[sentence.length - 1];
      last.freqs = last.freqs.map(f => f * 1.5);
      last.dur *= 1.6;
      at += last.dur * 0.6;
    } else if (mark === '!' && sentence.length) {
      sentence[sentence.length - 1].gain = Math.min(1, sentence[sentence.length - 1].gain * 1.3);
    }
    sentence = [];
  };
  for (const token of tokens) {
    if (/^[.!?;:]$/.test(token)) { close(token); at += 0.28 / mood.pace; continue; }
    if (token === ',') { at += 0.14 / mood.pace; continue; }
    if (++words > MAX_WORDS) break;
    const h = hash(token);
    const degree = h % 7;
    const base = note(mood, degree);
    const tones = [base, note(mood, degree + 2)];
    if (token.length > 4 || h & 1) tones.push(note(mood, degree + 4)); // longer words, fuller chords
    const dur = (0.11 + Math.min(token.length, 10) * 0.025) / mood.pace;
    const chord = { at: +at.toFixed(3), dur, freqs: tones.map(hz), gain: 0.6 + ((h >>> 8) % 40) / 100 };
    chords.push(chord);
    sentence.push(chord);
    at += dur * 0.92;
  }
  close('.');
  return chords;
}

let context = null;
let playing = null; // { stop() } for the current utterance
const spoken = new Set();

function audio() {
  const Ctx = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!Ctx) return null;
  context ||= new Ctx();
  if (context.state === 'suspended') context.resume().catch(() => {}); // blocked until a click; the toggle gives one
  return context;
}

/** Play a score; resolves when the last chord has rung out. */
export function play(chords, moodName = 'content') {
  const ctx = audio();
  if (!ctx || !chords.length) return Promise.resolve();
  stop();
  const bright = (MOODS[moodName] || MOODS.content).bright;
  const out = ctx.createGain();
  out.gain.value = 0.18;
  const filter = ctx.createBiquadFilter();
  filter.type = 'lowpass';
  filter.frequency.value = 1200 + bright * 2800;
  out.connect(filter).connect(ctx.destination);
  const start = ctx.currentTime + 0.05;
  const voices = [];
  for (const chord of chords) {
    const t = start + chord.at;
    for (const freq of chord.freqs) {
      // A body (triangle) plus a soft upper partial: tonal, a little hollow, not a beep.
      for (const [type, mult, level] of [['triangle', 1, 1], ['sine', 2, 0.25]]) {
        const osc = ctx.createOscillator();
        const env = ctx.createGain();
        osc.type = type;
        osc.frequency.setValueAtTime(freq * mult, t);
        osc.frequency.linearRampToValueAtTime(freq * mult * 1.006, t + chord.dur); // slight lean
        const peak = (chord.gain * level) / chord.freqs.length;
        env.gain.setValueAtTime(0, t);
        env.gain.linearRampToValueAtTime(peak, t + 0.015);
        env.gain.exponentialRampToValueAtTime(peak * 0.45, t + chord.dur * 0.6);
        env.gain.exponentialRampToValueAtTime(0.0001, t + chord.dur + 0.12);
        osc.connect(env).connect(out);
        osc.start(t);
        osc.stop(t + chord.dur + 0.15);
        voices.push(osc);
      }
    }
  }
  const last = chords[chords.length - 1];
  const length = last.at + last.dur + 0.2;
  return new Promise((resolve) => {
    const timer = setTimeout(done, length * 1000);
    function done() { clearTimeout(timer); if (playing === handle) playing = null; resolve(); }
    const handle = {
      stop() {
        for (const osc of voices) { try { osc.stop(); } catch { /* already stopped */ } }
        out.disconnect();
        done();
      },
    };
    playing = handle;
  });
}

// Kip's real voice is made on the machine he runs on, where a speech model lives, and played
// here. The chord synthesizer in speech/ stays as the fallback for when that is unavailable:
// no model, no network, or a browser that has not signed in. It is a quieter Kip, not a
// broken one. Once the backend has declined, this stops asking for the rest of the reply.
let remoteVoice = true;

function translate(text) {
  if (!text) return Promise.resolve();
  if (!remoteVoice) return speak(text, currentVoice);
  return speakRemote(text, currentMood).catch((problem) => {
    remoteVoice = false;
    console.info('Kip is using the browser voice:', problem.message);
    return speak(text, currentVoice);
  });
}

export function stop() {
  playing?.stop();
  stopRemote();
  stopVoice();
}

let mode = 'off';
let currentMood = 'content';
let currentVoice = PLAIN;

export function voiceMode() { return mode; }

/** How Kip feels now. The chords take the mood label; the voice takes the numbers under it. */
export function setVoiceState(persona) {
  currentMood = persona?.mood || 'content';
  currentVoice = voiceOf(persona);
}

/** Say one of Kip's turns, once, in the current mode. */
export async function say(turn) {
  if (mode === 'off' || !turn || turn.role === 'user' || turn.error) return;
  if (turn.id != null) {
    if (spoken.has(turn.id)) return;
    spoken.add(turn.id);
  }
  const text = turn.spoken_text ?? turn.content ?? turn.text ?? '';
  if (!text.trim()) return;
  const mouth = globalThis.document?.querySelector('.topbar .monogram');
  mouth?.classList.add('speaking');
  try {
    await play(score(text, currentMood), currentMood);
    if (mode === 'translated') await translate(text);
  } finally {
    mouth?.classList.remove('speaking');
  }
}

/** The topbar button: Off -> Chords -> Chords + English. The click also unlocks audio. */
export function initVoiceBox(button) {
  try { if (MODES.includes(localStorage.getItem(STORE))) mode = localStorage.getItem(STORE); } catch { /* private mode */ }
  const show = () => {
    button.dataset.mode = mode;
    button.setAttribute('aria-label', `Kip's voice: ${LABELS[mode]}`);
    button.title = `Kip's voice: ${LABELS[mode]} (click to change)`;
    button.querySelector('.voice-label').textContent = LABELS[mode];
  };
  button.addEventListener('click', () => {
    mode = MODES[(MODES.indexOf(mode) + 1) % MODES.length];
    try { localStorage.setItem(STORE, mode); } catch { /* private mode */ }
    show();
    stop();
    if (mode !== 'off') play(score('Kip here.', currentMood), currentMood); // a hello, and unlocks audio
  });
  globalThis.window?.addEventListener('kip:said', (event) => { say(event.detail); });
  show();
}
