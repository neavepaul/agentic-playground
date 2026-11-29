/**
 * How Kip feels, turned into how he sounds.
 *
 * The persona panel already sends continuous numbers over the socket — valence, energy, and
 * confidence, frustration and intrigue — and the voice box has been throwing all of them away
 * in favour of a six-way mood label. They are much better material than the label: a voice
 * that is a little tired is not the same as one that is very tired, and only the numbers can
 * say which.
 *
 * Nothing here is arbitrary in direction, even where the constants are a judgement call.
 * Energy raises pitch and quickens the pace, because that is what energy does to a voice.
 * A flat mood flattens the tune. Low confidence shortens the reach of a falling line.
 *
 * Pure and browser-free; tested in tests/prosody.test.js.
 */

// Where the six labels sit, for personas that only carry a mood and no numbers.
const BY_MOOD = {
  pleased: { valence: 0.6, energy: 0.7, confidence: 0.7, intrigue: 0.4 },
  content: { valence: 0.3, energy: 0.5, confidence: 0.6, intrigue: 0.3 },
  curious: { valence: 0.2, energy: 0.6, confidence: 0.5, intrigue: 0.8 },
  concerned: { valence: -0.4, energy: 0.4, confidence: 0.3, intrigue: 0.4 },
  determined: { valence: 0.0, energy: 0.8, confidence: 0.8, intrigue: 0.3, frustration: 0.5 },
  tired: { valence: -0.2, energy: 0.15, confidence: 0.4, intrigue: 0.2 },
};

const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const number = (value, fallback) => (Number.isFinite(value) ? value : fallback);

/** The settled voice, used when nothing is known about how Kip feels. */
export const PLAIN = Object.freeze({ f0: 110, pace: 1, accent: 3, brightness: 0.5, pause: 1 });

/**
 * A persona from the server into the handful of numbers the synthesizer needs.
 * Reads the continuous values where they exist and falls back to the mood label where
 * they do not, so an older payload still sounds like something.
 */
export function voiceOf(persona) {
  if (!persona) return { ...PLAIN };
  const byMood = BY_MOOD[persona.mood] || BY_MOOD.content;
  const affect = persona.affect || {};
  const valence = clamp(number(persona.valence, byMood.valence), -1, 1);
  const energy = clamp(number(persona.energy, byMood.energy), 0, 1);
  const confidence = clamp(number(affect.confidence, byMood.confidence ?? 0.5), 0, 1);
  const frustration = clamp(number(affect.frustration, byMood.frustration ?? 0), 0, 1);
  const intrigue = clamp(number(affect.intrigue, byMood.intrigue ?? 0.3), 0, 1);

  return {
    // A livelier voice sits higher, and a happier one higher still, but only by a little.
    f0: 96 + 18 * energy + 8 * valence,
    // Energy hurries the words; frustration clips them further.
    pace: clamp(0.75 + 0.5 * energy + 0.15 * frustration, 0.6, 1.5),
    // How far the pitch lifts on a stressed syllable. A flat mood makes a flat tune.
    accent: 1.5 + 4 * (0.6 * energy + 0.4 * intrigue),
    // Brightness opens the voice up. Gloom and doubt both close it down.
    brightness: clamp(0.25 * (valence + 1) + 0.5 * confidence, 0, 1),
    // A tired voice leaves longer gaps between phrases.
    pause: clamp(0.6 + 0.8 * (1 - energy), 0.6, 1.5),
  };
}
