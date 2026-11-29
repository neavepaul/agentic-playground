/**
 * Numbers and abbreviations into words, so the voice has something it can pronounce.
 *
 * spoken() on the backend already takes out markdown, code and links, but it leaves digits
 * alone: a score arrives as "Arsenal 3, Chelsea 1", a price as "₹61,09,514", a time as
 * "9:15 pm". A synthesizer has no idea what a digit sounds like, so they all become words here.
 *
 * Pure and browser-free; every export is tested in tests/normalize.test.js.
 */

const ONES = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten',
  'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen'];
const TENS = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'];
const SCALES = [[1e9, 'billion'], [1e6, 'million'], [1e3, 'thousand']];
// Kip quotes Indian markets and prices, so ₹ amounts are read the way they are written there.
const INDIAN = [[1e7, 'crore'], [1e5, 'lakh'], [1e3, 'thousand']];
const IRREGULAR_ORDINALS = { one: 'first', two: 'second', three: 'third', five: 'fifth',
  eight: 'eighth', nine: 'ninth', twelve: 'twelfth' };

const LETTERS = { a: 'ay', b: 'bee', c: 'see', d: 'dee', e: 'ee', f: 'eff', g: 'jee', h: 'aitch',
  i: 'eye', j: 'jay', k: 'kay', l: 'ell', m: 'em', n: 'en', o: 'oh', p: 'pee', q: 'cue', r: 'ar',
  s: 'ess', t: 'tee', u: 'you', v: 'vee', w: 'double you', x: 'ex', y: 'why', z: 'zed' };

const CURRENCIES = { '₹': 'rupees', $: 'dollars', '€': 'euros', '£': 'pounds', '¥': 'yen' };

// Said as a word rather than spelled out, even though they are short and capitalised.
const SPOKEN_ACRONYMS = new Set(['nasa', 'aqi', 'isl', 'fifa', 'uefa', 'opec', 'asean', 'nato']);

const ABBREVIATIONS = { vs: 'versus', etc: 'etcetera', approx: 'approximately', km: 'kilometres',
  kg: 'kilograms', cm: 'centimetres', mm: 'millimetres', mph: 'miles per hour', kmh: 'kilometres per hour',
  hr: 'hours', hrs: 'hours', min: 'minutes', mins: 'minutes', sec: 'seconds', secs: 'seconds',
  ok: 'okay' };

const EMOJI = /[\p{Extended_Pictographic}\p{Emoji_Presentation}]/gu;

function underHundred(n) {
  if (n < 20) return ONES[n];
  return n % 10 ? `${TENS[Math.floor(n / 10)]} ${ONES[n % 10]}` : TENS[Math.floor(n / 10)];
}

function underThousand(n) {
  if (n < 100) return underHundred(n);
  const hundreds = `${ONES[Math.floor(n / 100)]} hundred`;
  return n % 100 ? `${hundreds} ${underHundred(n % 100)}` : hundreds;
}

/** A whole number in words. Pass INDIAN for lakh and crore instead of million and billion. */
export function cardinal(value, scales = SCALES) {
  let n = Math.round(Number(value));
  if (!Number.isFinite(n)) return '';
  if (n < 0) return `minus ${cardinal(-n, scales)}`;
  if (n < 1000) return underThousand(n);
  const parts = [];
  for (const [size, name] of scales) {
    if (n >= size) {
      parts.push(`${cardinal(Math.floor(n / size), scales)} ${name}`);
      n %= size;
    }
  }
  if (n) parts.push(underThousand(n));
  return parts.join(' ');
}

/** "3" -> "third". Only the last word changes: "twenty three" -> "twenty third". */
export function ordinal(value) {
  const words = cardinal(value).split(' ');
  const last = words[words.length - 1];
  if (IRREGULAR_ORDINALS[last]) words[words.length - 1] = IRREGULAR_ORDINALS[last];
  else if (last.endsWith('y')) words[words.length - 1] = `${last.slice(0, -1)}ieth`;
  else words[words.length - 1] = `${last}th`;
  return words.join(' ');
}

/** A four-digit year the way it is said: 1984 "nineteen eighty four", 2005 "two thousand five". */
export function year(n) {
  if (n < 1100 || n > 2099) return cardinal(n);
  if (n >= 2000 && n < 2010) return cardinal(n);
  const century = Math.floor(n / 100);
  const rest = n % 100;
  if (rest === 0) return `${cardinal(century)} hundred`;
  if (rest < 10) return `${cardinal(century)} oh ${ONES[rest]}`;
  return `${cardinal(century)} ${underHundred(rest)}`;
}

/** Each letter by name: "NBA" -> "en bee ay". */
export function spell(text) {
  return [...text.toLowerCase()].map((c) => LETTERS[c] ?? c).join(' ');
}

function digits(raw) {
  return Number(raw.replace(/,/g, ''));
}

// A run of digits is a year only when it stands alone and looks like one.
function plainNumber(raw) {
  const n = digits(raw);
  if (!raw.includes(',') && raw.length === 4 && n >= 1100 && n <= 2099) return year(n);
  return cardinal(n);
}

function alphanumeric(token) {
  // "F1" -> "eff one", "T20I" -> "tee twenty eye". Letters are spelled, digit runs are read.
  return (token.match(/[A-Za-z]+|[0-9]+/g) || [])
    .map((part) => (/[0-9]/.test(part) ? cardinal(Number(part)) : spell(part)))
    .join(' ');
}

function word(token) {
  const plain = token.toLowerCase();
  if (ABBREVIATIONS[plain]) return ABBREVIATIONS[plain];
  // Short all-caps that is not a known word gets spelled out; NASA and friends are said.
  if (/^[A-Z]{2,5}$/.test(token) && !SPOKEN_ACRONYMS.has(plain)) return spell(token);
  return token;
}

/** Text with every number, symbol and abbreviation turned into words the voice can say. */
export function normalize(text) {
  let out = String(text ?? '').replace(EMOJI, ' ');
  out = out.replace(/([₹$€£¥])\s*([\d,]+(?:\.\d+)?)/g, (_, symbol, amount) => {
    const scales = symbol === '₹' ? INDIAN : SCALES;
    const [whole, fraction] = amount.replace(/,/g, '').split('.');
    const said = cardinal(Number(whole), scales);
    return fraction ? `${said} point ${spellDigits(fraction)} ${CURRENCIES[symbol]}` : `${said} ${CURRENCIES[symbol]}`;
  });
  out = out.replace(/\b(\d{1,2}):(\d{2})\s*(am|pm|AM|PM)?/g, (_, h, m, suffix) => {
    const minutes = Number(m) === 0 ? "o'clock" : Number(m) < 10 ? `oh ${ONES[Number(m)]}` : underHundred(Number(m));
    const said = `${cardinal(Number(h))} ${minutes}`;
    return suffix ? `${said} ${spell(suffix)}` : said;
  });
  // Only digits either side is a score; "well-known" and "2026-11" are left alone.
  out = out.replace(/\b(\d{1,3})\s*[-–]\s*(\d{1,3})\b/g, (_, a, b) => `${cardinal(Number(a))} ${cardinal(Number(b))}`);
  out = out.replace(/(\d+(?:\.\d+)?)\s*%/g, (_, n) => `${sayDecimal(n)} percent`);
  out = out.replace(/(\d+)\s*°\s*([CF])?/g, (_, n, unit) =>
    `${cardinal(Number(n))} degrees${unit === 'C' ? ' celsius' : unit === 'F' ? ' fahrenheit' : ''}`);
  out = out.replace(/\b(\d+)(st|nd|rd|th)\b/gi, (_, n) => ordinal(Number(n)));
  out = out.replace(/\b\d[\d,]*\.\d+\b/g, (match) => sayDecimal(match));
  out = out.replace(/\b\d[\d,]*\b/g, (match) => plainNumber(match));
  out = out.replace(/\b(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z\d]+\b/g, alphanumeric);
  out = out.replace(/\b[A-Za-z.]+\b/g, (token) => word(token.replace(/\.$/, '')));
  return out.replace(/\s+/g, ' ').trim();
}

function spellDigits(run) {
  return [...run].map((d) => ONES[Number(d)]).join(' ');
}

function sayDecimal(raw) {
  const [whole, fraction] = raw.replace(/,/g, '').split('.');
  return `${cardinal(Number(whole))} point ${spellDigits(fraction)}`;
}
