// BM25 scores against the definition, read straight off the documents: the idf from the document frequencies (Okapi: log((N - n + 0.5) /
// (n + 0.5)) with the negative ones replaced by epsilon times the mean; BM25+: log((N + 1) / n)), the length-normalised saturated term
// frequency of every query term in every document, summed. bm25Scores goes through the postings of the query terms and scores the others
// at once; it must give what scoring every document one by one gives, in the corners too (k1 = 0, b = 1 with an empty document, a
// corpus of empty documents, repeated and unknown query terms, a NaN epsilon). The golden tests hold the scores to rank_bm25.
import { describe, expect, it } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { type Bm25Options, bm25, bm25Scores } from './index.ts'

const TERMS = ['the', 'of', 'cat', 'dog', '1', '42', 'zebra', 'quick', 'lazy', 'fox', 'a', 'b', 'c', 'd', 'e', 'f', 'g']

/** A corpus of `n` documents of up to `length` terms (Zipf-like), with an empty one and a repeated one. */
function corpus(seed: number, n: number, length: number): string[][] {
  const u = toFlat(uniform(key(seed), [n * (length + 1)]))
  const docs: string[][] = []
  for (let d = 0; d < n; d++) {
    const len = Math.floor((u[d * (length + 1)] as number) * (length + 1))
    docs.push(
      Array.from({ length: len }, (_, i) => {
        const v = u[d * (length + 1) + 1 + (i % length)] as number
        return TERMS[Math.floor(v * v * TERMS.length)] as string
      }),
    )
  }
  docs.push([])
  docs.push(docs[0] ?? [])
  return docs
}

const QUERIES: readonly (readonly string[])[] = [
  ['cat'],
  ['cat', 'dog'],
  ['the', 'the', 'zebra'],
  ['1', '42'],
  ['nothing', 'cat'],
  ['nothing'],
  [],
  ['a', 'b', 'a', 'c', 'cat', 'fox', 'g'],
]

const OPTIONS: readonly (readonly [string, Bm25Options])[] = [
  ['okapi', {}],
  ['okapi-params', { k1: 2.2, b: 0.3, epsilon: 0.5 }],
  ['plus', { variant: 'plus' }],
  ['plus-params', { variant: 'plus', k1: 0.8, b: 0.9, delta: 0.5 }],
  ['k0', { k1: 0 }],
  ['b1', { b: 1 }],
  ['plus-b1', { variant: 'plus', b: 1 }],
  ['b0', { b: 0 }],
  ['epsilon-nan', { epsilon: Number.NaN }],
]

/** The score of every document, one by one, from the raw documents. */
function reference(docs: readonly (readonly string[])[], query: readonly string[], o: Bm25Options): number[] {
  const { variant = 'okapi', k1 = 1.5, b = 0.75, epsilon = 0.25, delta = 1 } = o
  const n = docs.length
  const df = new Map<string, number>()
  for (const doc of docs) for (const t of new Set(doc)) df.set(t, (df.get(t) ?? 0) + 1)
  const idf = new Map<string, number>()
  if (variant === 'plus') for (const [t, d] of df) idf.set(t, Math.log((n + 1) / d))
  else {
    const raw = new Map([...df].map(([t, d]) => [t, Math.log((n - d + 0.5) / (d + 0.5))] as const))
    const mean = [...raw.values()].reduce((a, v) => a + v, 0) / raw.size
    for (const [t, v] of raw) idf.set(t, v < 0 ? epsilon * mean : v)
  }
  const average = docs.reduce((a, d) => a + d.length, 0) / n
  return docs.map((doc) => {
    let total = 0
    for (const q of query) {
      const f = doc.filter((t) => t === q).length
      const w = idf.get(q) ?? 0
      const norm = k1 * (1 - b + (b * doc.length) / average)
      total += variant === 'plus' ? w * (delta + (f * (k1 + 1)) / (norm + f)) : (w * (f * (k1 + 1))) / (f + norm)
    }
    return total
  })
}

/** Equal within a relative 1e-12, a NaN matching a NaN and an infinity the same infinity. */
function expectScores(got: readonly number[], want: readonly number[], label: string): void {
  expect(got.length, label).toBe(want.length)
  for (const [i, v] of want.entries()) {
    const x = got[i] as number
    if (Number.isNaN(v)) expect(x, `${label} ${i}`).toBeNaN()
    else if (!Number.isFinite(v)) expect(x, `${label} ${i}`).toBe(v)
    else
      expect(Math.abs(x - v), `${label} ${i}: ${x} against ${v}`).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(v)))
  }
}

describe('bm25Scores is the score of every document, one by one', () => {
  for (const [name, options] of OPTIONS) {
    it(`${name}: every document's score for every query`, () => {
      for (const [label, docs] of [
        ['small', corpus(5, 25, 10)],
        ['large', corpus(6, 300, 40)],
        ['empties', [[], [], []]],
        ['one', [['a', 'b', 'a']]],
        ['negative-idf', [['a'], ['a'], ['a'], ['b']]],
      ] as const) {
        const index = bm25(docs, options)
        for (const q of QUERIES)
          expectScores(bm25Scores(index, q), reference(docs, q, options), `${name}/${label}/${q.join(' ')}`)
      }
    })
  }

  it('a document without any query term scores zero under Okapi, and the same for all of them under BM25+', () => {
    const docs = corpus(5, 25, 10)
    const okapi = bm25Scores(bm25(docs), ['zebra'])
    for (const [i, d] of docs.entries()) if (!d.includes('zebra')) expect(okapi[i]).toBe(0)
    const plus = bm25Scores(bm25(docs, { variant: 'plus' }), ['zebra'])
    const bare = docs.flatMap((d, i) => (d.includes('zebra') ? [] : [plus[i] as number]))
    expect(new Set(bare).size).toBe(1)
  })

  it('the documentation example, by hand: idf(a) = log(2.5 / 1.5) and one term of frequency 1 in a document of 2 of average length 4/3', () => {
    const idf = Math.log(2.5 / 1.5)
    const norm = 1.5 * (1 - 0.75 + (0.75 * 2) / (4 / 3))
    const want = (idf * 1 * 2.5) / (1 + norm)
    const scores = bm25Scores(bm25([['a', 'b'], ['b'], ['c']]), ['a'])
    expect(scores[0] as number).toBeCloseTo(want, 12)
    expect(scores[0] as number).toBeCloseTo(0.4170005091967271, 12)
    expect(scores.slice(1)).toEqual([0, 0])
  })
})
