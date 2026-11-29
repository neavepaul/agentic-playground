/**
 * Saying it out loud: text in, sound out of the speakers.
 *
 * Everything that decides what the voice sounds like happens in the pure modules beside this
 * one. All that is left here is handing the finished samples to the browser, and being able
 * to stop them. This is the only file in speech/ that a test cannot run.
 */
import { transcribe } from './g2p.js';
import { track } from './frames.js';
import { RATE, render } from './klatt.js';

const MAX_WORDS = 40;  // a long answer gets its opening said; the screen has the rest

let context = null;
let playing = null;

function audio() {
  const Ctx = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!Ctx) return null;
  context ||= new Ctx();
  if (context.state === 'suspended') context.resume().catch(() => {});
  return context;
}

/** The samples for a line of text, or null when there is nothing to say. */
export function voice(text, options = {}) {
  const words = transcribe(text).slice(0, MAX_WORDS);
  const symbols = words.flatMap((entry) => entry.phonemes);
  if (symbols.length === 0) return null;
  return render(track(symbols, { ...options, question: /\?\s*$/.test(String(text).trim()) }), options);
}

/** Play samples through the speakers. Resolves when they have finished, or at once if muted. */
export function playSamples(samples) {
  const ctx = audio();
  if (!ctx || !samples || samples.length === 0) return Promise.resolve();
  stopVoice();
  const buffer = ctx.createBuffer(1, samples.length, RATE);
  buffer.copyToChannel(samples, 0);
  const source = ctx.createBufferSource();
  const out = ctx.createGain();
  out.gain.value = 0.9;
  source.buffer = buffer;
  source.connect(out).connect(ctx.destination);
  return new Promise((resolve) => {
    const handle = {
      stop() {
        try {
          source.stop();
        } catch {
          /* already finished */
        }
        finish();
      },
    };
    function finish() {
      if (playing === handle) playing = null;
      out.disconnect();
      resolve();
    }
    source.onended = finish;
    playing = handle;
    source.start();
  });
}

/** Say a line in Kip's own voice. Replaces the browser's speech, which differs per machine. */
export function speak(text, options = {}) {
  const samples = voice(text, options);
  return samples ? playSamples(samples) : Promise.resolve();
}

export function stopVoice() {
  playing?.stop();
}
