/**
 * Kip's real voice, made on the machine he runs on and played here.
 *
 * The backend holds a Piper model open and shapes what it produces into Kip's own voice, so
 * this file only has to fetch and play. It asks for one sentence at a time rather than the
 * whole reply: the first sentence starts playing while the rest is still being made, which
 * is most of the difference between a voice that answers and one that pauses to think.
 *
 * Fetching runs one sentence ahead of playback. Stopping aborts whatever is in flight and
 * silences what is sounding, so interrupting Kip is immediate rather than polite.
 *
 * If the backend has no voice model it says so, and voicebox.js falls back to the chord
 * synthesizer in this same folder. A machine without a voice is a quieter Kip, not a broken
 * one, which is why that synthesizer is still here.
 */

const MAX_SENTENCES = 12;   // a long answer gets its opening said; the screen has the rest

let context = null;
let playing = null;
let inFlight = null;

function audio() {
  const Ctx = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!Ctx) return null;
  context ||= new Ctx();
  if (context.state === 'suspended') context.resume().catch(() => {});
  return context;
}

/** Split a reply where a speaker would breathe, keeping the punctuation that says how. */
export function sentences(text) {
  const parts = String(text ?? '')
    .split(/(?<=[.!?])\s+/)
    .map((piece) => piece.trim())
    .filter(Boolean);
  // A sentence longer than a breath is split again at its clauses rather than said in one go.
  const out = [];
  for (const part of parts) {
    if (part.length <= 220) {
      out.push(part);
      continue;
    }
    let rest = part;
    while (rest.length > 220) {
      const at = rest.lastIndexOf(', ', 220);
      const cut = at > 60 ? at + 1 : rest.lastIndexOf(' ', 220);
      if (cut <= 0) break;
      out.push(rest.slice(0, cut).trim());
      rest = rest.slice(cut).trim();
    }
    if (rest) out.push(rest);
  }
  return out.slice(0, MAX_SENTENCES);
}

async function fetchSentence(text, mood, signal) {
  const response = await fetch('/api/speech', {
    method: 'POST',
    credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, mood }),
    signal,
  });
  if (response.status === 401 && typeof window !== 'undefined') {
    window.dispatchEvent(new Event('kip:signed-out'));
  }
  if (!response.ok) {
    const error = new Error(`speech unavailable (HTTP ${response.status})`);
    error.status = response.status;
    throw error;
  }
  const ctx = audio();
  if (!ctx) throw new Error('no audio output');
  return ctx.decodeAudioData(await response.arrayBuffer());
}

function playBuffer(buffer) {
  const ctx = audio();
  if (!ctx) return Promise.resolve();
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
        done();
      },
    };
    function done() {
      if (playing === handle) playing = null;
      out.disconnect();
      resolve();
    }
    source.onended = done;
    playing = handle;
    source.start();
  });
}

/**
 * Say a whole reply in Kip's own voice. Resolves when it has finished, and throws if the
 * backend cannot speak so the caller can fall back.
 */
export async function speakRemote(text, mood = 'content') {
  const lines = sentences(text);
  if (lines.length === 0) return;
  stopRemote();
  const controller = new AbortController();
  inFlight = controller;
  try {
    // Fetch one ahead: the next sentence is being made while this one is sounding.
    let next = fetchSentence(lines[0], mood, controller.signal);
    for (let i = 0; i < lines.length; i += 1) {
      const buffer = await next;
      next = i + 1 < lines.length
        ? fetchSentence(lines[i + 1], mood, controller.signal)
        : null;
      if (controller.signal.aborted) return;
      await playBuffer(buffer);
      if (controller.signal.aborted) return;
    }
    if (next) await next.catch(() => {});
  } finally {
    if (inFlight === controller) inFlight = null;
  }
}

export function stopRemote() {
  inFlight?.abort();
  inFlight = null;
  playing?.stop();
}
