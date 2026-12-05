// Retrieval scoring pinned bit for bit: scoreDocuments allocated a contribution record for each of the N documents before scoring and
// search scored every document to keep the few that matched; the matching documents are now found from the postings. Each pin is a hash of
// every document's rank-relevant output (score with the sign of a zero and the non-finite numbers kept, and the contributions with their
// keys in order) under one model and query, and of the ranked lists of search. The corpora have Zipf-shaped terms, numeric-looking terms
// (whose keys an object orders first), empty documents, repeated terms and queries with repeated and unknown terms.
import { afterAll, describe, expect, it } from 'vitest'
import { bitExact, hashOf } from '../../testing/pins.ts'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { indexCorpus, type RetrievalModel, scoreDocuments, search } from './index.ts'

const PINS: Record<string, string> = {
  'tfidf/small/scores': 'dc586f1f0f5b8a69',
  'tfidf/small/search': '5e55e2b650381a98',
  'tfidf/small/top3': '5f3b96f6f70578cc',
  'tfidf/large/scores': 'f4e4f757e0dfd1a1',
  'tfidf/large/search': '91d8ffdb2146efc9',
  'tfidf/large/top3': '6d30849f64b08255',
  'tfidf/empty/scores': 'f6e2ff4553f00bd3',
  'tfidf/empty/search': '5ada88851d39c913',
  'tfidf/empty/top3': '5ada88851d39c913',
  'tfidf/one/scores': '80bc3082dbfcda2c',
  'tfidf/one/search': 'a28e6657a7b44e1f',
  'tfidf/one/top3': 'a28e6657a7b44e1f',
  'bm25/small/scores': '80576bc5fde99d09',
  'bm25/small/search': '3ffbad4e23282cbc',
  'bm25/small/top3': '0dd255f3055e5b6d',
  'bm25/large/scores': 'da30d7c4c79058f2',
  'bm25/large/search': 'a8132600693e0c22',
  'bm25/large/top3': '9959dcefc8679213',
  'bm25/empty/scores': 'f6e2ff4553f00bd3',
  'bm25/empty/search': '5ada88851d39c913',
  'bm25/empty/top3': '5ada88851d39c913',
  'bm25/one/scores': 'e8fd4591367763cf',
  'bm25/one/search': '3bc883ba8f08f1c8',
  'bm25/one/top3': '3bc883ba8f08f1c8',
  'bm25-lucene/small/scores': '4a1eec90d6a02152',
  'bm25-lucene/small/search': '00c7b81d8fca0e23',
  'bm25-lucene/small/top3': 'dd5f629e3a2b93f6',
  'bm25-lucene/large/scores': '1c755e94ff23e53e',
  'bm25-lucene/large/search': '49d153e05aa72d8e',
  'bm25-lucene/large/top3': 'e26e3535beeab293',
  'bm25-lucene/empty/scores': 'f6e2ff4553f00bd3',
  'bm25-lucene/empty/search': '5ada88851d39c913',
  'bm25-lucene/empty/top3': '5ada88851d39c913',
  'bm25-lucene/one/scores': '9e5eaf997555f455',
  'bm25-lucene/one/search': '8000a09c52074006',
  'bm25-lucene/one/top3': '8000a09c52074006',
  'bm25-k0/small/scores': '1151a8f1c9c4834b',
  'bm25-k0/small/search': 'bcc1020cdb7a14ca',
  'bm25-k0/small/top3': '10a66b20ce9499a0',
  'bm25-k0/large/scores': 'e2e703811de38923',
  'bm25-k0/large/search': '0368e46bde9e2b87',
  'bm25-k0/large/top3': 'd6784933a5d60c2d',
  'bm25-k0/empty/scores': 'f6e2ff4553f00bd3',
  'bm25-k0/empty/search': '5ada88851d39c913',
  'bm25-k0/empty/top3': '5ada88851d39c913',
  'bm25-k0/one/scores': 'ff8963697a2c1a3d',
  'bm25-k0/one/search': '0cf9f708a04c5aae',
  'bm25-k0/one/top3': '0cf9f708a04c5aae',
  'bm25-b1/small/scores': 'd05c81f9f5f941e3',
  'bm25-b1/small/search': '5a2cad68d067a392',
  'bm25-b1/small/top3': '8b07da4573573a07',
  'bm25-b1/large/scores': '1be1f62d4949174f',
  'bm25-b1/large/search': '97757d2ddea1a8cf',
  'bm25-b1/large/top3': '75518705fc53334b',
  'bm25-b1/empty/scores': 'f6e2ff4553f00bd3',
  'bm25-b1/empty/search': '5ada88851d39c913',
  'bm25-b1/empty/top3': '5ada88851d39c913',
  'bm25-b1/one/scores': 'e8fd4591367763cf',
  'bm25-b1/one/search': '3bc883ba8f08f1c8',
  'bm25-b1/one/top3': '3bc883ba8f08f1c8',
  'bim/small/scores': '75b3d824bd0e8b86',
  'bim/small/search': '19aeec07b138e933',
  'bim/small/top3': '27eacfbb2ebfbac9',
  'bim/large/scores': '7b3727ce6b112a76',
  'bim/large/search': '23fedde00c4c3e42',
  'bim/large/top3': '65351e89b96f3731',
  'bim/empty/scores': 'f6e2ff4553f00bd3',
  'bim/empty/search': '5ada88851d39c913',
  'bim/empty/top3': '5ada88851d39c913',
  'bim/one/scores': 'ff8963697a2c1a3d',
  'bim/one/search': '0cf9f708a04c5aae',
  'bim/one/top3': '0cf9f708a04c5aae',
  'bim-relevant/small/scores': '245715acfb4c28ce',
  'bim-relevant/small/search': '312cdbe7cf3df503',
  'bim-relevant/small/top3': '0685197d03e91d9d',
  'bim-relevant/large/scores': 'f5279292bbaf7ac6',
  'bim-relevant/large/search': 'dc6d574adb4cd86e',
  'bim-relevant/large/top3': '781f2ba99e0538dd',
  'bim-relevant/empty/scores': 'f6e2ff4553f00bd3',
  'bim-relevant/empty/search': '5ada88851d39c913',
  'bim-relevant/empty/top3': '5ada88851d39c913',
  'bim-relevant/one/scores': '0a5ff81789c07abd',
  'bim-relevant/one/search': '040592725f805806',
  'bim-relevant/one/top3': '040592725f805806',
  'ql-dirichlet/small/scores': '9e96ff0e81aaa718',
  'ql-dirichlet/small/search': 'dfb8bbd60bacb650',
  'ql-dirichlet/small/top3': '596f5b36e2d9deb8',
  'ql-dirichlet/large/scores': 'ba94d8151457e711',
  'ql-dirichlet/large/search': 'cd926ff7670a392d',
  'ql-dirichlet/large/top3': 'ec4fa7c53f3bacf3',
  'ql-dirichlet/empty/scores': 'f6e2ff4553f00bd3',
  'ql-dirichlet/empty/search': 'f6e2ff4553f00bd3',
  'ql-dirichlet/empty/top3': 'f6e2ff4553f00bd3',
  'ql-dirichlet/one/scores': 'e399a198987549d8',
  'ql-dirichlet/one/search': 'e399a198987549d8',
  'ql-dirichlet/one/top3': 'e399a198987549d8',
  'ql-jm/small/scores': 'e775ea3c502e6148',
  'ql-jm/small/search': '3b4a6232e54741dc',
  'ql-jm/small/top3': 'af2707f29f73ad5a',
  'ql-jm/large/scores': 'd9f489763ce3fada',
  'ql-jm/large/search': '62fe8eaee86c043a',
  'ql-jm/large/top3': '8ad926318e7a38e1',
  'ql-jm/empty/scores': 'f6e2ff4553f00bd3',
  'ql-jm/empty/search': 'f6e2ff4553f00bd3',
  'ql-jm/empty/top3': 'f6e2ff4553f00bd3',
  'ql-jm/one/scores': 'e399a198987549d8',
  'ql-jm/one/search': 'e399a198987549d8',
  'ql-jm/one/top3': 'e399a198987549d8',
  'ql-absolute/small/scores': '11e23c98dc98ba1a',
  'ql-absolute/small/search': 'e6c92fbaa0c07be6',
  'ql-absolute/small/top3': '9c0b36ef0ab17597',
  'ql-absolute/large/scores': '4bc7553063cfc002',
  'ql-absolute/large/search': '15c77b3c6af6dd1a',
  'ql-absolute/large/top3': '5487c4a91399f8bb',
  'ql-absolute/empty/scores': 'f6e2ff4553f00bd3',
  'ql-absolute/empty/search': 'f6e2ff4553f00bd3',
  'ql-absolute/empty/top3': 'f6e2ff4553f00bd3',
  'ql-absolute/one/scores': 'f17a7522ff15def2',
  'ql-absolute/one/search': 'f17a7522ff15def2',
  'ql-absolute/one/top3': 'f17a7522ff15def2',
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

/** A value as text with the sign of a zero and the non-finite numbers kept. */
function text(value: unknown): string {
  return JSON.stringify(value, (_, x: unknown) => (typeof x === 'number' ? (Object.is(x, -0) ? '-0' : String(x)) : x))
}

const TERMS = [
  'the',
  'of',
  'cat',
  'dog',
  '1',
  '42',
  '7',
  'zebra',
  'quick',
  'lazy',
  'fox',
  'a',
  'b',
  'c',
  'd',
  'e',
  'f',
  'g',
]

/** A corpus of `n` documents of up to `length` terms, with an empty one and a repeated one. */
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

const SMALL = indexCorpus(corpus(3, 30, 12))
const LARGE = indexCorpus(corpus(4, 200, 40))
const EMPTY_ONLY = indexCorpus([[], [], []])
const ONE = indexCorpus([['a', 'b', 'a']])

const QUERIES: readonly (readonly string[])[] = [
  ['cat'],
  ['cat', 'dog'],
  ['the', 'the', 'zebra'],
  ['1', '42'],
  ['nothing', 'cat'],
  ['nothing'],
  [],
  ['7', 'a', '7', 'b', '1'],
]

const MODELS: readonly (readonly [string, RetrievalModel])[] = [
  ['tfidf', { kind: 'tfidf' }],
  ['bm25', { kind: 'bm25' }],
  ['bm25-lucene', { kind: 'bm25', idf: 'lucene', k1: 2, b: 0.4 }],
  ['bm25-k0', { kind: 'bm25', k1: 0 }],
  ['bm25-b1', { kind: 'bm25', b: 1 }],
  ['bim', { kind: 'bim' }],
  ['bim-relevant', { kind: 'bim', relevant: [0, 3, 5] }],
  ['ql-dirichlet', { kind: 'query-likelihood' }],
  ['ql-jm', { kind: 'query-likelihood', smoothing: 'jelinek-mercer', lambda: 0.3 }],
  ['ql-absolute', { kind: 'query-likelihood', smoothing: 'absolute', delta: 0.6 }],
]

describe.skipIf(!bitExact)('scoreDocuments and search, bit for bit', () => {
  for (const [name, model] of MODELS) {
    it(`${name}: every document's score and contributions, and the ranked lists`, () => {
      for (const [label, index] of [
        ['small', SMALL],
        ['large', LARGE],
        ['empty', EMPTY_ONLY],
        ['one', ONE],
      ] as const) {
        pin(`${name}/${label}/scores`, hashOf(QUERIES.map((q) => text(scoreDocuments(index, q, model))).join('\n')))
        pin(`${name}/${label}/search`, hashOf(QUERIES.map((q) => text(search(index, q, model))).join('\n')))
        pin(`${name}/${label}/top3`, hashOf(QUERIES.map((q) => text(search(index, q, model, 3))).join('\n')))
      }
    })
  }

  it('refuses bad parameters', () => {
    expect(() => scoreDocuments(SMALL, ['a'], { kind: 'bm25', k1: -1 })).toThrow(/k1/)
    expect(() => scoreDocuments(SMALL, ['a'], { kind: 'query-likelihood', mu: 0 })).toThrow(/mu/)
  })
})
