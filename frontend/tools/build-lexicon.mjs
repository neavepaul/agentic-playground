/**
 * Regenerate src/speech/lexicon-generated.js from CMUdict.
 *
 * The letter-to-sound rules in g2p.js already read most English correctly, so shipping a whole
 * pronunciation dictionary would be mostly dead weight. This keeps only the words where the
 * rules and the dictionary disagree — the rest cost nothing because the rules already get them.
 *
 * A dev tool: never imported by the app and never bundled.
 *
 *   node tools/build-lexicon.mjs --dict path/to/cmudict.dict [--limit 20000] [--words list.txt]
 *
 * --dict   CMUdict in its usual "WORD  P1 P2" form (cmusphinx/cmudict, BSD-style licence).
 * --limit  how many dictionary words to consider, most useful with --words.
 * --words  one word per line, most frequent first; without it the dictionary order is used.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { pronounce } from '../src/speech/g2p.js';
import { LEXICON } from '../src/speech/lexicon.js';

function options(argv) {
  const out = { limit: 20000 };
  for (let i = 0; i < argv.length; i += 2) out[argv[i].replace(/^--/, '')] = argv[i + 1];
  out.limit = Number(out.limit) || 20000;
  return out;
}

/** CMUdict text to a Map of lowercase word -> phoneme string, first pronunciation only. */
function readDictionary(text) {
  const entries = new Map();
  for (const raw of text.split('\n')) {
    // A few entries carry a trailing "# place, danish" note that is not part of the sounds.
    const line = raw.split('#')[0];
    if (!line.trim() || line.startsWith(';;;')) continue;
    const [head, ...rest] = line.trim().split(/\s+/);
    if (!head || rest.length === 0) continue;
    if (head.includes('(')) continue;            // (2) and (3) are alternative readings
    const word = head.toLowerCase();
    if (!/^[a-z]+$/.test(word)) continue;        // no abbreviations, hyphens or apostrophes
    if (!entries.has(word)) entries.set(word, rest.join(' '));
  }
  return entries;
}

function order(entries, opts) {
  if (!opts.words) return [...entries.keys()];
  const wanted = readFileSync(opts.words, 'utf8').split('\n').map((w) => w.trim().toLowerCase());
  return wanted.filter((word) => entries.has(word));
}

function render(exceptions) {
  const lines = [];
  let line = ' ';
  for (const [word, spelling] of exceptions) {
    const piece = ` ${word}: '${spelling}',`;
    if (line.length + piece.length > 98) {
      lines.push(line);
      line = ' ';
    }
    line += piece;
  }
  if (line.trim()) lines.push(line);
  return [
    '/**',
    ' * Words where the rules in g2p.js disagree with CMUdict. Written by tools/build-lexicon.mjs.',
    ' *',
    ' * Do not edit by hand: regenerating overwrites the whole file. Corrections belong in',
    ' * lexicon.js, which is consulted first and never touched by the generator.',
    ' */',
    '',
    'export const GENERATED = {',
    ...lines,
    '};',
    '',
  ].join('\n');
}

const opts = options(process.argv.slice(2));
if (!opts.dict) {
  console.error('Need --dict path/to/cmudict.dict. See the comment at the top of this file.');
  process.exit(1);
}

const dictionary = readDictionary(readFileSync(opts.dict, 'utf8'));
const words = order(dictionary, opts).slice(0, opts.limit);
const exceptions = [];
let agreed = 0;
for (const word of words) {
  if (LEXICON[word]) continue;                   // already corrected by hand
  const expected = dictionary.get(word);
  if (pronounce(word).join(' ') === expected) agreed += 1;
  else exceptions.push([word, expected]);
}

writeFileSync(new URL('../src/speech/lexicon-generated.js', import.meta.url), render(exceptions));
const share = words.length ? Math.round((agreed / words.length) * 100) : 0;
console.log(`${words.length} words considered, rules already correct for ${agreed} (${share}%).`);
console.log(`${exceptions.length} exceptions written to src/speech/lexicon-generated.js.`);
