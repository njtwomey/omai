// BM25 scores of a corpus pinned bit for bit: bm25Scores looked every query term up in every document; it now goes through the
// postings of the query terms. Each pin is a hash of the scores (the sign of a zero and the non-finite numbers kept) for several
// queries under one index: Okapi and BM25+, other parameters, the corners where a document of no query term does not score zero
// (k1 = 0, b = 1 with an empty document, a corpus of empty documents), repeated and unknown query terms.
import { afterAll, describe, expect, it } from 'vitest'
import { hashOf } from '../../testing/pins.ts'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { type Bm25Options, bm25, bm25Scores } from './index.ts'

const PINS: Record<string, string> = {
  'okapi/small': 'f12ae02737e0f245',
  'okapi/large': 'f6b3b484ff9183ca',
  'okapi/empties': '6dedb7bec74073f6',
  'okapi/one': 'addac350a28d6120',
  'okapi/negative-idf': 'ee375384e1791bc6',
  'okapi-params/small': '04dfa5cb1c31d4e5',
  'okapi-params/large': 'bcb128af90121c4f',
  'okapi-params/empties': '6dedb7bec74073f6',
  'okapi-params/one': '7c5e8625d3a027ad',
  'okapi-params/negative-idf': 'ee375384e1791bc6',
  'plus/small': '5744e1583dee5d7a',
  'plus/large': '5d4eb1eed182fc58',
  'plus/empties': '6dedb7bec74073f6',
  'plus/one': '55f6666df2df55af',
  'plus/negative-idf': 'f5fc752531c27a05',
  'plus-params/small': 'ff1766223b70a220',
  'plus-params/large': '97dda6255c02ce8b',
  'plus-params/empties': '6dedb7bec74073f6',
  'plus-params/one': 'c9706f12b5708b56',
  'plus-params/negative-idf': 'f9b9dd8297bb2188',
  'k0/small': 'fbc242ba8ec31134',
  'k0/large': '304e62d34bada6c9',
  'k0/empties': '6dedb7bec74073f6',
  'k0/one': '791c2be6da687cd6',
  'k0/negative-idf': 'a5685675322cd153',
  'b1/small': '9329ec7f85609121',
  'b1/large': 'd4b3f17a139f37fa',
  'b1/empties': '6dedb7bec74073f6',
  'b1/one': 'addac350a28d6120',
  'b1/negative-idf': 'ee375384e1791bc6',
  'plus-b1/small': 'd9ebc58f29f6a919',
  'plus-b1/large': 'f0181ea2ff6e3afa',
  'plus-b1/empties': '6dedb7bec74073f6',
  'plus-b1/one': '55f6666df2df55af',
  'plus-b1/negative-idf': 'f5fc752531c27a05',
  'b0/small': '05ca7cfab6f78bbe',
  'b0/large': '5289187fbc4940bb',
  'b0/empties': '6dedb7bec74073f6',
  'b0/one': 'addac350a28d6120',
  'b0/negative-idf': 'ee375384e1791bc6',
  'epsilon-nan/small': 'd8b6a9b94c0c05d7',
  'epsilon-nan/large': 'abf66eb5a5cda6f3',
  'epsilon-nan/empties': '6dedb7bec74073f6',
  'epsilon-nan/one': '7e0afae6760610a6',
  'epsilon-nan/negative-idf': '74845895ca9a5893',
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

/** Numbers as text with the sign of a zero and the non-finite numbers kept. */
function bits(xs: readonly number[]): string {
  return xs.map((v) => (Object.is(v, -0) ? '-0' : String(v))).join(',')
}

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

describe('bm25Scores, bit for bit', () => {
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
        pin(`${name}/${label}`, hashOf(QUERIES.map((q) => bits(bm25Scores(index, q))).join('\n')))
      }
    })
  }

  it('gives the example of the documentation', () => {
    expect(bm25Scores(bm25([['a', 'b'], ['b'], ['c']]), ['a'])).toEqual([0.4170005091967271, 0, 0])
  })
})
