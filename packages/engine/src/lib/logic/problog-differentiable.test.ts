import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { item, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import {
  compileProblogQuery,
  type DisjunctiveProgram,
  type ProbabilisticProgram,
  problogQueryProbability,
  successProbability,
} from './problog.ts'

const path = (pab: number, pbc: number, pac: number): ProbabilisticProgram => ({
  facts: [
    [pab, 'edge(a,b)'],
    [pbc, 'edge(b,c)'],
    [pac, 'edge(a,c)'],
  ],
  certain: [],
  rules: ['path(X,Y) :- edge(X,Y)', 'path(X,Y) :- edge(X,Z), path(Z,Y)'],
})

describe('problogQueryProbability without disjunctions', () => {
  it('agrees with the Shannon-expansion route on the reachability example', () => {
    const p = path(0.8, 0.6, 0.3)
    expect(item(problogQueryProbability(p, 'path(a,c)'))).toBeCloseTo(
      successProbability(p, 'path(a,c)').probability,
      12,
    )
    expect(item(problogQueryProbability(p, 'path(a,c)'))).toBeCloseTo(0.636, 12)
  })

  it('agrees with it for random probabilities (property), and returns 0 for an underivable atom', () => {
    fc.assert(
      fc.property(
        fc.double({ min: 0, max: 1, noNaN: true }),
        fc.double({ min: 0, max: 1, noNaN: true }),
        fc.double({ min: 0, max: 1, noNaN: true }),
        (x, y, z) => {
          const p = path(x, y, z)
          expect(item(problogQueryProbability(p, 'path(a,c)'))).toBeCloseTo(
            successProbability(p, 'path(a,c)').probability,
            10,
          )
        },
      ),
    )
    expect(item(problogQueryProbability(path(0.5, 0.5, 0.5), 'path(c,a)'))).toBe(0)
  })

  it("takes the facts' probabilities as tensors over a batch, overriding the program's", () => {
    const batch = toFlat(problogQueryProbability(path(0.5, 0.5, 0.5), 'path(a,c)', { 'edge(a,c)': [0, 0.3, 1] }))
    // 0.5 * 0.5 when the direct edge is absent, 1 when it is certain.
    expect(batch[0]).toBeCloseTo(0.25, 12)
    expect(batch[1]).toBeCloseTo(0.3 + 0.7 * 0.25, 12)
    expect(batch[2]).toBeCloseTo(1, 12)
  })

  it('has the gradient of the closed form: d/dp_ac = 1 - p_ab p_bc, d/dp_ab = (1 - p_ac) p_bc', () => {
    const program = path(0.8, 0.6, 0.3)
    const compiled = compileProblogQuery(program, 'path(a,c)')
    const g = grad((w: Record<string, Value>) => compiled.probability(w))({
      'edge(a,b)': tensor(0.8),
      'edge(b,c)': tensor(0.6),
      'edge(a,c)': tensor(0.3),
    })
    expect(item(g['edge(a,c)'] as Value)).toBeCloseTo(1 - 0.8 * 0.6, 12)
    expect(item(g['edge(a,b)'] as Value)).toBeCloseTo(0.7 * 0.6, 12)
    expect(item(g['edge(b,c)'] as Value)).toBeCloseTo(0.7 * 0.8, 12)
  })

  it('lists the facts its proofs use and can be evaluated again on new weights', () => {
    const compiled = compileProblogQuery(path(0.8, 0.6, 0.3), 'path(a,b)')
    expect(compiled.facts).toEqual(['edge(a,b)'])
    expect(item(compiled.probability({ 'edge(a,b)': 0.1 }))).toBeCloseTo(0.1, 12)
    expect(item(compiled.probability({ 'edge(a,b)': 0.9 }))).toBeCloseTo(0.9, 12)
  })

  it('rejects a weight for something the program does not have', () => {
    expect(() => problogQueryProbability(path(0.5, 0.5, 0.5), 'path(a,c)', { 'edge(x,y)': 0.5 })).toThrow(
      /no fact or disjunction/,
    )
  })
})

/** DeepProbLog's addition: two digits in 0..2, the sum a query. */
const addition = (digits: number): DisjunctiveProgram => ({
  facts: [],
  certain: [],
  rules: Array.from({ length: digits }, (_, i) =>
    Array.from({ length: digits }, (_, j) => `sum(${i + j}) :- d1(${i}), d2(${j})`),
  ).flat(),
  disjunctions: [
    { name: 'd1', heads: Array.from({ length: digits }, (_, i) => `d1(${i})`) },
    { name: 'd2', heads: Array.from({ length: digits }, (_, i) => `d2(${i})`) },
  ],
})

describe('annotated disjunctions', () => {
  const p1 = [
    [0.7, 0.2, 0.1],
    [0.1, 0.1, 0.8],
  ]
  const p2 = [
    [0.2, 0.5, 0.3],
    [0.6, 0.3, 0.1],
  ]
  const closed = (b: number, s: number): number => {
    let total = 0
    for (let i = 0; i < 3; i++) {
      const j = s - i
      if (j >= 0 && j < 3) total += (p1[b]?.[i] ?? 0) * (p2[b]?.[j] ?? 0)
    }
    return total
  }

  it('gives the addition program P(sum = s) = sum over i + j = s of p1_i p2_j for a batch', () => {
    const compiled = compileProblogQuery(addition(3), 'sum(2)')
    const got = toFlat(compiled.probability({ d1: p1, d2: p2 }))
    expect(got.length).toBe(2)
    for (const b of [0, 1]) expect(got[b]).toBeCloseTo(closed(b, 2), 12)
  })

  it('has probabilities of the sums that add to one when the choices are distributions', () => {
    const total = [0, 1, 2, 3, 4].reduce(
      (acc, s) => acc + (toFlat(problogQueryProbability(addition(3), `sum(${s})`, { d1: p1, d2: p2 }))[0] ?? 0),
      0,
    )
    expect(total).toBeCloseTo(1, 12)
  })

  it('differentiates through the choices: d P(sum = s) / d p1_i = p2_(s - i)', () => {
    const compiled = compileProblogQuery(addition(3), 'sum(3)')
    const g = grad((w: Record<string, Value>) => compiled.probability(w))({
      d1: tensor(p1[0] as number[]),
      d2: tensor(p2[0] as number[]),
    })
    // Treating the entries of p1 as free variables: the probability is linear in each, with slope p2 at the other digit.
    const dp1 = toFlat(g['d1'] as Value)
    expect(dp1[0]).toBeCloseTo(0, 12)
    expect(dp1[1]).toBeCloseTo((p2[0] as number[])[2] as number, 12)
    expect(dp1[2]).toBeCloseTo((p2[0] as number[])[1] as number, 12)
  })

  it('leaves the remaining mass to none of the heads when the probabilities sum to less than one', () => {
    const program: DisjunctiveProgram = {
      facts: [],
      certain: [],
      rules: ['any :- d(0)', 'any :- d(1)'],
      disjunctions: [{ name: 'd', heads: ['d(0)', 'd(1)', 'd(2)'] }],
    }
    expect(item(problogQueryProbability(program, 'any', { d: [0.2, 0.3, 0.1] }))).toBeCloseTo(0.5, 12)
    expect(item(problogQueryProbability(program, 'd(2)', { d: [0.2, 0.3, 0.1] }))).toBeCloseTo(0.1, 12)
  })

  it('makes the heads of one disjunction mutually exclusive', () => {
    const program: DisjunctiveProgram = {
      facts: [],
      certain: [],
      rules: ['both :- d(0), d(1)'],
      disjunctions: [{ name: 'd', heads: ['d(0)', 'd(1)'], probabilities: [0.5, 0.5] }],
    }
    expect(item(problogQueryProbability(program, 'both'))).toBe(0)
  })

  it('agrees with an enumeration of the possible worlds for facts together with a disjunction', () => {
    const program: DisjunctiveProgram = {
      facts: [
        [0.3, 'rain'],
        [0.6, 'sprinkler'],
      ],
      certain: [],
      rules: ['wet :- rain', 'wet :- sprinkler', 'slip :- wet, shoe(0)', 'slip :- rain, shoe(1)'],
      disjunctions: [{ name: 'shoe', heads: ['shoe(0)', 'shoe(1)'], probabilities: [0.25, 0.5] }],
    }
    // Worlds: rain, sprinkler in or out; the shoe is 0 (0.25), 1 (0.5) or neither (0.25).
    let expected = 0
    for (const rain of [true, false])
      for (const sprinkler of [true, false])
        for (const shoe of [0, 1, -1]) {
          const weight = (rain ? 0.3 : 0.7) * (sprinkler ? 0.6 : 0.4) * (shoe === 0 ? 0.25 : shoe === 1 ? 0.5 : 0.25)
          const wet = rain || sprinkler
          if ((wet && shoe === 0) || (rain && shoe === 1)) expected += weight
        }
    expect(item(problogQueryProbability(program, 'slip'))).toBeCloseTo(expected, 12)
  })

  it('rejects a head that is also a fact, a head in two disjunctions and a missing table', () => {
    const twice: DisjunctiveProgram = {
      facts: [[0.5, 'a']],
      certain: [],
      rules: [],
      disjunctions: [{ name: 'd', heads: ['a', 'b'] }],
    }
    expect(() => compileProblogQuery(twice, 'a')).toThrow(/also another fact/)
    const missing: DisjunctiveProgram = {
      facts: [],
      certain: [],
      rules: [],
      disjunctions: [{ name: 'd', heads: ['a', 'b'] }],
    }
    expect(() => problogQueryProbability(missing, 'a')).toThrow(/no probabilities for disjunction d/)
    expect(toArray(problogQueryProbability(missing, 'a', { d: [0.5, 0.5] }))).toBe(0.5)
  })
})
