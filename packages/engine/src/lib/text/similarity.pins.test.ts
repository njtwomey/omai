// The Damerau-Levenshtein distances pinned: the distance is an integer, so any change that moves a number is a defect. They were computed
// through closures and optional chaining at every cell and, for the unrestricted form, a Map lookup at every cell; they now run over flat
// integer arrays (three rows for the restricted form) and look up the last row of each element once per row. Each pin is a hash of the
// distances of many pairs: strings of a small alphabet (many transpositions), with surrogate pairs, token lists (strings, numbers with
// NaN, objects compared by identity), empty and equal sequences, in both forms and both orders.
import { afterAll, describe, expect, it } from 'vitest'
import { hashOf } from '../../testing/pins.ts'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { damerauLevenshtein, levenshtein } from './index.ts'

const PINS: Record<string, string> = {
  'letters-2': '43e3fde3b81891e5',
  'letters-3': '8f62370fd766360d',
  'letters-4': '8d3c3c9731451cbd',
  'letters-26': 'dd3e327bad45bed5',
  'strings': 'b7a3624329b29295',
  'long': 'b2b96563125301f5',
  'tokens': '44b3d69bebb36655',
  'numbers': '4313c0edf0369ee7',
  'objects': '6240c8bf645228cd',
}

const unset: string[] = []

/** Compare a hash with the pin taken from the code before the speed fix (an unset pin fails at the end). */
function pin(name: string, actual: string): void {
  const want = PINS[name]
  if (want === undefined) unset.push(`  '${name}': '${actual}',`)
  else expect(actual, name).toBe(want)
}

afterAll(() => {
  if (unset.length > 0) throw new Error(`unset pins\n${unset.join('\n')}`)
})

/** `count` sequences of lengths up to `max` over the first `size` symbols, from one seed. */
function sequences<T>(seed: number, count: number, max: number, symbols: readonly T[], size: number): T[][] {
  const u = toFlat(uniform(key(seed), [count * (max + 1)]))
  return Array.from({ length: count }, (_, c) => {
    const len = Math.floor((u[c * (max + 1)] as number) * (max + 1))
    return Array.from(
      { length: len },
      (_, i) => symbols[Math.floor((u[c * (max + 1) + 1 + (i % max)] as number) * Math.min(size, symbols.length))] as T,
    )
  })
}

/** The distances of every pair of a list under both forms, as one text. */
function distances<T>(items: readonly (readonly T[])[]): string {
  const out: number[] = []
  for (const a of items) {
    for (const b of items) {
      out.push(damerauLevenshtein(a, b), damerauLevenshtein(a, b, { restricted: true }))
    }
  }
  return out.join(',')
}

const LETTERS = [...'abcdefghijklmnopqrstuvwxyz']
const PAIR = String.fromCodePoint(0x1f600)
const ACCENT = String.fromCodePoint(0xe9)
const OBJECTS = [{ id: 1 }, { id: 2 }, { id: 3 }, { id: 4 }]

describe('damerauLevenshtein, bit for bit', () => {
  it('arrays of letters from alphabets of 2, 3, 4 and 26 symbols', () => {
    for (const size of [2, 3, 4, 26]) pin(`letters-${size}`, hashOf(distances(sequences(size, 40, 12, LETTERS, size))))
  })

  it('strings, with accents and surrogate pairs, longer strings, the empty string and equal strings', () => {
    const words = [
      '',
      'a',
      'ab',
      'ba',
      'abc',
      'ca',
      'abcd',
      'badc',
      'kitten',
      'sitting',
      `a${PAIR}b`,
      `${PAIR}ab`,
      `b${PAIR}a`,
      `caf${ACCENT}`,
      'cafe',
      'xyxyxyxy',
      'yxyxyxyx',
    ]
    const out: number[] = []
    for (const a of words)
      for (const b of words) out.push(damerauLevenshtein(a, b), damerauLevenshtein(a, b, { restricted: true }))
    pin('strings', hashOf(out.join(',')))
    const long = sequences(7, 4, 150, LETTERS, 5).map((s) => s.join(''))
    pin('long', hashOf(distances(long.map((s) => [...s]))))
  })

  it('token lists: strings, numbers with NaN and -0, objects by identity', () => {
    pin('tokens', hashOf(distances(sequences(11, 30, 10, ['the', 'cat', 'sat', 'on', 'mat', 'dog'], 6))))
    pin('numbers', hashOf(distances(sequences(12, 30, 10, [0, -0, 1, 2, Number.NaN, 3], 6))))
    pin('objects', hashOf(distances(sequences(13, 30, 10, OBJECTS, 4))))
  })

  it('the documented values, and no more than the edit distance plus transpositions', () => {
    expect([damerauLevenshtein('ca', 'abc'), damerauLevenshtein('ca', 'abc', { restricted: true })]).toEqual([2, 3])
    expect(damerauLevenshtein('abcd', 'badc')).toBe(2)
    expect(damerauLevenshtein('', 'abc')).toBe(3)
    expect(damerauLevenshtein('abc', '')).toBe(3)
    expect(damerauLevenshtein('abc', 'abc')).toBe(0)
    for (const [a, b] of [
      ['kitten', 'sitting'],
      ['abcdef', 'badcfe'],
      ['xyz', 'zyx'],
    ] as const) {
      expect(damerauLevenshtein(a, b)).toBeLessThanOrEqual(levenshtein(a, b))
    }
  })
})
