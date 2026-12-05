// Retrieval scoring against the textbook formulas, evaluated from the raw documents: the cosine of (1 + log tf) log(N / df) weights, BM25 with
// the Robertson and Lucene idfs, the binary independence model with and without relevance judgements, and query likelihood under
// Dirichlet, Jelinek-Mercer and absolute-discount smoothing. scoreDocuments must give every document's score and the contribution of each
// query term as the formulas do; search must return the documents with a contribution (all of them for query likelihood) by score and then
// document id, and its top k must be the first k of the whole ranking. The golden tests hold BM25 and the others to reference libraries.
import { describe, expect, it } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { indexCorpus, type RetrievalModel, type ScoredDocument, scoreDocuments, search } from './index.ts'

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

const CORPORA: readonly (readonly [string, string[][]])[] = [
  ['small', corpus(3, 30, 12)],
  ['large', corpus(4, 200, 40)],
  ['empty', [[], [], []]],
  ['one', [['a', 'b', 'a']]],
]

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

type Contribution = Record<string, number>

/** What each model gives each document for each query term, straight from the formulas (a term a model gives a document nothing for is absent). */
function reference(
  docs: readonly (readonly string[])[],
  query: readonly string[],
  model: RetrievalModel,
): Contribution[] {
  const N = docs.length
  const tokens = docs.reduce((a, d) => a + d.length, 0)
  const counts = docs.map((d) => {
    const m = new Map<string, number>()
    for (const t of d) m.set(t, (m.get(t) ?? 0) + 1)
    return m
  })
  const df = (t: string): number => counts.filter((m) => m.has(t)).length
  const qtf = new Map<string, number>()
  for (const t of query) qtf.set(t, (qtf.get(t) ?? 0) + 1)
  const out: Contribution[] = docs.map(() => ({}))
  if (model.kind === 'tfidf') {
    const idf = (t: string): number => Math.log(N / df(t))
    const docNorm = counts.map((m) => Math.sqrt([...m].reduce((a, [t, f]) => a + ((1 + Math.log(f)) * idf(t)) ** 2, 0)))
    const weights = new Map<string, number>()
    for (const [t, f] of qtf) if (df(t) > 0) weights.set(t, (1 + Math.log(f)) * idf(t))
    const qnorm = [...weights.values()].reduce((a, w) => a + w * w, 0)
    for (const [t, w] of weights)
      for (const [d, m] of counts.entries())
        if (m.has(t)) {
          const dn = docNorm[d] as number
          ;(out[d] as Contribution)[t] =
            dn === 0 || qnorm === 0 ? 0 : (w * (1 + Math.log(m.get(t) as number)) * idf(t)) / (dn * Math.sqrt(qnorm))
        }
  } else if (model.kind === 'bm25') {
    const { k1 = 1.2, b = 0.75 } = model
    const avg = tokens / N
    for (const [t, f] of qtf) {
      const n = df(t)
      if (n === 0) continue
      const idf = model.idf === 'lucene' ? Math.log(1 + (N - n + 0.5) / (n + 0.5)) : Math.log((N - n + 0.5) / (n + 0.5))
      for (const [d, m] of counts.entries())
        if (m.has(t)) {
          const tf = m.get(t) as number
          const norm = k1 * (1 - b + (b * (docs[d] as string[]).length) / avg)
          ;(out[d] as Contribution)[t] = f * idf * ((tf * (k1 + 1)) / (tf + norm))
        }
    }
  } else if (model.kind === 'bim') {
    const relevant = new Set(model.relevant ?? [])
    const R = relevant.size
    for (const t of qtf.keys()) {
      const n = df(t)
      if (n === 0) continue
      const r = [...relevant].filter((d) => counts[d]?.has(t)).length
      const w = Math.log(((r + 0.5) * (N - n - R + r + 0.5)) / ((n - r + 0.5) * (R - r + 0.5)))
      for (const [d, m] of counts.entries()) if (m.has(t)) (out[d] as Contribution)[t] = w
    }
  } else {
    const smoothing = model.smoothing ?? 'dirichlet'
    const mu = model.mu ?? 2000
    const lambda = model.lambda ?? 0.1
    const delta = model.delta ?? 0.7
    for (const [t, f] of qtf) {
      if (df(t) === 0) continue
      const pc = counts.reduce((a, m) => a + (m.get(t) ?? 0), 0) / tokens
      for (const [d, m] of counts.entries()) {
        const len = (docs[d] as string[]).length
        const tf = m.get(t) ?? 0
        const p =
          smoothing === 'dirichlet'
            ? (tf + mu * pc) / (len + mu)
            : smoothing === 'jelinek-mercer'
              ? (1 - lambda) * (len === 0 ? 0 : tf / len) + lambda * pc
              : len === 0
                ? pc
                : (Math.max(tf - delta, 0) + delta * m.size * pc) / len
        ;(out[d] as Contribution)[t] = f * Math.log(p)
      }
    }
  }
  return out
}

const sum = (c: Contribution): number => Object.values(c).reduce((a, v) => a + v, 0)
const near = (x: number, v: number, label: string): void => {
  if (Number.isNaN(v)) expect(x, label).toBeNaN()
  else if (!Number.isFinite(v)) expect(x, label).toBe(v)
  else expect(Math.abs(x - v), `${label}: ${x} against ${v}`).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(v)))
}

/** The ranking is by score, highest first, and by document id within equal scores. */
function expectRanked(list: readonly ScoredDocument[], label: string): void {
  for (let i = 1; i < list.length; i++) {
    const [a, b] = [list[i - 1] as ScoredDocument, list[i] as ScoredDocument]
    expect(a.score > b.score || (a.score === b.score && a.doc < b.doc), `${label} rank ${i}`).toBe(true)
  }
}

describe('scoreDocuments and search are the textbook formulas', () => {
  for (const [name, model] of MODELS) {
    it(`${name}: every document's score and contributions, and the ranked lists`, () => {
      for (const [label, docs] of CORPORA) {
        const index = indexCorpus(docs)
        for (const q of QUERIES) {
          const where = `${name}/${label}/${q.join(' ')}`
          const want = reference(docs, q, model)
          const scores = scoreDocuments(index, q, model)
          expect(scores.length, where).toBe(docs.length)
          for (const [d, s] of scores.entries()) {
            expect(s.doc).toBe(d)
            const w = want[d] as Contribution
            expect(Object.keys(s.contributions).sort(), `${where} doc ${d} terms`).toEqual(Object.keys(w).sort())
            for (const [t, v] of Object.entries(w)) near(s.contributions[t] as number, v, `${where} doc ${d} ${t}`)
            near(s.score, sum(w), `${where} doc ${d} score`)
          }
          // The documents listed: those with a contribution (all of them under query likelihood).
          const listed = docs.flatMap((_, d) =>
            model.kind === 'query-likelihood' || Object.keys(want[d] as Contribution).length > 0 ? [d] : [],
          )
          const found = search(index, q, model)
          expect(
            found.map((r) => r.doc).sort((a, b) => a - b),
            `${where} listed`,
          ).toEqual(listed)
          expectRanked(found, where)
          for (const r of found) near(r.score, sum(want[r.doc] as Contribution), `${where} ranked ${r.doc}`)
          expect(
            search(index, q, model, 3).map((r) => r.doc),
            `${where} top 3`,
          ).toEqual(found.slice(0, 3).map((r) => r.doc))
        }
      }
    })
  }

  it('a term in every document has no weight under tf-idf and the Robertson idf goes negative for a common term', () => {
    const docs = [['a', 'b'], ['a'], ['a', 'c']]
    const ix = indexCorpus(docs)
    for (const s of scoreDocuments(ix, ['a'], { kind: 'tfidf' })) expect(s.contributions['a']).toBe(0)
    const bm = scoreDocuments(ix, ['a'], { kind: 'bm25' })
    for (const s of bm) expect(s.contributions['a'] as number).toBeLessThan(0)
  })

  it('the documented example: the binary independence weight of a term in one of three documents', () => {
    const ix = indexCorpus([
      ['a', 'b'],
      ['b', 'c'],
      ['c', 'c'],
    ])
    // log((0.5 * (3 - 1 + 0.5)) / ((1 + 0.5) * 0.5)) = log(5 / 3) = 0.51 for the one document holding the term.
    const scores = scoreDocuments(ix, ['a'], { kind: 'bim' })
    expect(scores[0]?.score).toBeCloseTo(Math.log(5 / 3), 12)
    expect(scores.slice(1).map((s) => s.score)).toEqual([0, 0])
  })

  it('refuses bad parameters', () => {
    const small = indexCorpus(CORPORA[0]?.[1] as string[][])
    expect(() => scoreDocuments(small, ['a'], { kind: 'bm25', k1: -1 })).toThrow(/k1/)
    expect(() => scoreDocuments(small, ['a'], { kind: 'query-likelihood', mu: 0 })).toThrow(/mu/)
  })
})
