// The Damerau-Levenshtein distances against independent definitions. The restricted form (optimal string alignment) is the textbook
// two-dimensional table; the unrestricted form (Lowrance and Wagner) is the textbook table with a map of the last row of each element;
// and, for small sequences, the unrestricted distance is also the length of the shortest path of single edits (insert, delete,
// substitute, swap two neighbours) found by breadth-first search, which does not use a table at all. The distance is an integer, so
// every comparison is exact.
import { describe, expect, it } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { damerauLevenshtein, levenshtein } from './index.ts'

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

/** A table of integers, read and written by row and column. */
class Table {
  private readonly cells: number[]
  constructor(
    readonly rows: number,
    readonly cols: number,
    fill: (i: number, j: number) => number,
  ) {
    this.cells = Array.from({ length: rows * cols }, (_, k) => fill(Math.floor(k / cols), k % cols))
  }
  get(i: number, j: number): number {
    return this.cells[i * this.cols + j] ?? 0
  }
  set(i: number, j: number, v: number): void {
    this.cells[i * this.cols + j] = v
  }
}

/** Optimal string alignment: the table of edits where a pair of neighbours may be swapped if neither is edited again. */
function osa<T>(a: readonly T[], b: readonly T[]): number {
  const d = new Table(a.length + 1, b.length + 1, (i, j) => (i === 0 ? j : j === 0 ? i : 0))
  for (let i = 1; i <= a.length; i++)
    for (let j = 1; j <= b.length; j++) {
      d.set(
        i,
        j,
        Math.min(d.get(i - 1, j) + 1, d.get(i, j - 1) + 1, d.get(i - 1, j - 1) + (a[i - 1] === b[j - 1] ? 0 : 1)),
      )
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1])
        d.set(i, j, Math.min(d.get(i, j), d.get(i - 2, j - 2) + 1))
    }
  return d.get(a.length, b.length)
}

/** Lowrance and Wagner: the table with the last row in which each element was seen, so a swap may have edits between its two elements. */
function unrestricted<T>(a: readonly T[], b: readonly T[]): number {
  const inf = a.length + b.length
  const d = new Table(a.length + 2, b.length + 2, () => 0)
  d.set(0, 0, inf)
  for (let j = 0; j <= b.length; j++) {
    d.set(0, j + 1, inf)
    d.set(1, j + 1, j)
  }
  for (let i = 0; i <= a.length; i++) {
    d.set(i + 1, 0, inf)
    d.set(i + 1, 1, i)
  }
  const lastRow = new Map<T, number>()
  for (let i = 1; i <= a.length; i++) {
    let lastCol = 0
    for (let j = 1; j <= b.length; j++) {
      const i1 = lastRow.get(b[j - 1] as T) ?? 0
      const j1 = lastCol
      const cost = a[i - 1] === b[j - 1] ? 0 : 1
      if (cost === 0) lastCol = j
      d.set(
        i + 1,
        j + 1,
        Math.min(
          d.get(i, j) + cost,
          d.get(i + 1, j) + 1,
          d.get(i, j + 1) + 1,
          d.get(i1, j1) + (i - i1 - 1) + 1 + (j - j1 - 1),
        ),
      )
    }
    lastRow.set(a[i - 1] as T, i)
  }
  return d.get(a.length + 1, b.length + 1)
}

/** The length of the shortest path of single edits from a to b: insert, delete, substitute, swap two neighbours. */
function shortestPath(a: string, b: string, alphabet: string): number {
  if (a === b) return 0
  const seen = new Set([a])
  let frontier = [a]
  for (let steps = 1; steps <= a.length + b.length; steps++) {
    const next: string[] = []
    for (const s of frontier) {
      const around: string[] = []
      for (let i = 0; i <= s.length; i++) for (const c of alphabet) around.push(s.slice(0, i) + c + s.slice(i))
      for (let i = 0; i < s.length; i++) {
        around.push(s.slice(0, i) + s.slice(i + 1))
        for (const c of alphabet) if (c !== s[i]) around.push(s.slice(0, i) + c + s.slice(i + 1))
        if (i + 1 < s.length && s[i] !== s[i + 1]) around.push(s.slice(0, i) + s[i + 1] + s[i] + s.slice(i + 2))
      }
      for (const t of around)
        if (!seen.has(t) && t.length <= Math.max(a.length, b.length) + 2) {
          if (t === b) return steps
          seen.add(t)
          next.push(t)
        }
    }
    frontier = next
  }
  return Number.POSITIVE_INFINITY
}

const LETTERS = [...'abcdefghijklmnopqrstuvwxyz']
const PAIR = String.fromCodePoint(0x1f600)
const ACCENT = String.fromCodePoint(0xe9)
const OBJECTS = [{ id: 1 }, { id: 2 }, { id: 3 }, { id: 4 }]

/** Both forms against their references for every ordered pair of a list. */
function expectAllPairs<T>(items: readonly (readonly T[])[], label: string): void {
  for (const a of items)
    for (const b of items) {
      expect(damerauLevenshtein(a, b), `${label} unrestricted`).toBe(unrestricted(a, b))
      expect(damerauLevenshtein(a, b, { restricted: true }), `${label} restricted`).toBe(osa(a, b))
    }
}

describe('damerauLevenshtein is the textbook table', () => {
  it.each([2, 3, 4, 26])('arrays of letters from an alphabet of %i symbols', (size) => {
    expectAllPairs(sequences(size, 40, 12, LETTERS, size), `letters-${size}`)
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
    // A string is its sequence of characters (a surrogate pair is one).
    for (const a of words)
      for (const b of words) {
        expect(damerauLevenshtein(a, b), `${a} ${b}`).toBe(unrestricted([...a], [...b]))
        expect(damerauLevenshtein(a, b, { restricted: true }), `${a} ${b}`).toBe(osa([...a], [...b]))
      }
    expectAllPairs(sequences(7, 4, 150, LETTERS, 5), 'long')
  })

  it('token lists: strings, numbers with -0, objects by identity', () => {
    expectAllPairs(sequences(11, 30, 10, ['the', 'cat', 'sat', 'on', 'mat', 'dog'], 6), 'tokens')
    expectAllPairs(sequences(12, 30, 10, [0, -0, 1, 2, 3], 5), 'numbers')
    expectAllPairs(sequences(13, 30, 10, OBJECTS, 4), 'objects')
    // Zero and negative zero are equal, a NaN is not equal to a NaN (so replacing one by another costs an edit).
    expect(damerauLevenshtein([0, 1], [-0, 1])).toBe(0)
    expect(damerauLevenshtein([Number.NaN], [Number.NaN])).toBe(1)
    expect(damerauLevenshtein([Number.NaN], [Number.NaN], { restricted: true })).toBe(1)
    // Objects match by identity: equal contents are different elements.
    expect(damerauLevenshtein([{ id: 1 }], [{ id: 1 }])).toBe(1)
    expect(damerauLevenshtein([OBJECTS[0], OBJECTS[1]], [OBJECTS[1], OBJECTS[0]])).toBe(1)
  })

  it('the unrestricted distance is the shortest path of single edits, which a table of the restricted form can overshoot', () => {
    const words = sequences(21, 24, 5, [...'abc'], 3).map((s) => s.join(''))
    for (const a of words)
      for (const b of words.slice(0, 8))
        expect(damerauLevenshtein(a, b), `${a} -> ${b}`).toBe(shortestPath(a, b, 'abc'))
    // 'ca' -> 'abc': swap to 'ac', then insert 'b' between: two edits, where the restricted form needs three.
    expect([damerauLevenshtein('ca', 'abc'), damerauLevenshtein('ca', 'abc', { restricted: true })]).toEqual([2, 3])
    expect(shortestPath('ca', 'abc', 'abc')).toBe(2)
  })

  it('is a metric (the unrestricted form), is bounded by the edit distance, and has the documented values', () => {
    const words = sequences(31, 20, 8, [...'abcd'], 4).map((s) => s.join(''))
    for (const a of words) {
      expect(damerauLevenshtein(a, a)).toBe(0)
      for (const b of words) {
        const ab = damerauLevenshtein(a, b)
        expect(ab).toBe(damerauLevenshtein(b, a))
        expect(ab).toBeLessThanOrEqual(damerauLevenshtein(a, b, { restricted: true }))
        expect(damerauLevenshtein(a, b, { restricted: true })).toBeLessThanOrEqual(levenshtein(a, b))
        expect(ab).toBeGreaterThanOrEqual(Math.abs(a.length - b.length))
        for (const c of words.slice(0, 6))
          expect(ab).toBeLessThanOrEqual(damerauLevenshtein(a, c) + damerauLevenshtein(c, b))
      }
    }
    expect(damerauLevenshtein('abcd', 'badc')).toBe(2)
    expect(damerauLevenshtein('', 'abc')).toBe(3)
    expect(damerauLevenshtein('abc', '')).toBe(3)
    expect(damerauLevenshtein('abc', 'abc')).toBe(0)
  })
})
