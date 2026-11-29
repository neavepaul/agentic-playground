import test from 'node:test';
import assert from 'node:assert/strict';
import { normalize, cardinal, ordinal, year, spell } from '../src/speech/normalize.js';

test('whole numbers are read the way they are said', () => {
  assert.equal(cardinal(0), 'zero');
  assert.equal(cardinal(19), 'nineteen');
  assert.equal(cardinal(42), 'forty two');
  assert.equal(cardinal(100), 'one hundred');
  assert.equal(cardinal(514), 'five hundred fourteen');
  assert.equal(cardinal(6109514), 'six million one hundred nine thousand five hundred fourteen');
  assert.equal(cardinal(-7), 'minus seven');
});

test('ordinals change only their last word', () => {
  assert.equal(ordinal(1), 'first');
  assert.equal(ordinal(3), 'third');
  assert.equal(ordinal(12), 'twelfth');
  assert.equal(ordinal(20), 'twentieth');
  assert.equal(ordinal(23), 'twenty third');
  assert.equal(ordinal(4), 'fourth');
});

test('years are said as years, not as counts', () => {
  assert.equal(year(1984), 'nineteen eighty four');
  assert.equal(year(1905), 'nineteen oh five');
  assert.equal(year(1900), 'nineteen hundred');
  assert.equal(year(2005), 'two thousand five');
  assert.equal(year(2026), 'twenty twenty six');
});

test('a score becomes two numbers, and a real sentence survives', () => {
  assert.equal(normalize('Arsenal 3, Chelsea 1'), 'Arsenal three, Chelsea one');
  assert.equal(normalize('It finished 3-1.'), 'It finished three one.');
  assert.equal(normalize('no, not today'), 'no, not today');
});

test('times, prices and temperatures are spoken', () => {
  assert.equal(normalize('9:15 pm'), 'nine fifteen pee em');
  assert.equal(normalize('at 17:00'), "at seventeen o'clock");
  assert.equal(normalize('6:05'), 'six oh five');
  assert.equal(normalize('28°C'), 'twenty eight degrees celsius');
  assert.equal(normalize('up 1.5%'), 'up one point five percent');
});

test('rupees are read in lakh and crore, dollars are not', () => {
  assert.equal(normalize('₹61,09,514'), 'sixty one lakh nine thousand five hundred fourteen rupees');
  assert.equal(normalize('$2,500'), 'two thousand five hundred dollars');
});

test('letters are spelled, known acronyms are said', () => {
  assert.equal(spell('NBA'), 'en bee ay');
  assert.equal(normalize('the F1 race'), 'the eff one race');
  assert.equal(normalize('NBA scores'), 'en bee ay scores');
  assert.equal(normalize('AQI in Delhi'), 'AQI in Delhi');
  assert.equal(normalize('India vs Australia'), 'India versus Australia');
});

test('nothing in, nothing out; emoji are dropped', () => {
  assert.equal(normalize(''), '');
  assert.equal(normalize(null), '');
  assert.equal(normalize('done 🎉 now'), 'done now');
});
