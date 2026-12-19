import { describe, expect, it } from 'vitest'
import { permutations } from '../foundations/index.ts'
import { perceptron } from '../linear/index.ts'
import { Generator, key, keyFromPath } from '../random/index.ts'
import { primalOf, type Tensor, type TensorLike, toArray } from '../tensor/index.ts'
import { classifierChain, labelPowerset } from './multilabel.ts'
import { ensembleOfChains, labelsets, rakel } from './multilabel-ensembles.ts'
import { kNeighboursClassifier } from './neighbours.ts'

/** Two clouds of a plane; label 0 follows the cloud, label 1 is its opposite unless flipped, label 2 depends on both. */
function sample(n: number, seed: number): { x: number[][]; y: number[][] } {
  const g = new Generator(keyFromPath(seed, 0))
  const noise = toArray(primalOf(g.normal([n, 2]))) as number[][]
  const flip = toArray(primalOf(g.uniform([n]))) as number[]
  const x = noise.map((row, i) =>
    i % 2 === 0 ? [row[0] ?? 0, row[1] ?? 0] : [(row[0] ?? 0) + 2.5, (row[1] ?? 0) + 2.5],
  )
  const y = x.map((_, i) => {
    const a = i % 2 === 0 ? 1 : 0
    const b = (flip[i] ?? 0) < 0.15 ? a : 1 - a
    return [a, b, a === b ? 1 : 0]
  })
  return { x, y }
}

/** The probabilities of a fitted chain, which has them when its base does. */
const probabilities = (c: { predictProba?: (x: TensorLike) => Tensor }, q: number[][]): number[][] => {
  if (c.predictProba === undefined) throw new Error('the chain has no predictProba')
  return toArray(c.predictProba(q)) as number[][]
}

const base = (): ReturnType<typeof kNeighboursClassifier> => kNeighboursClassifier({ nNeighbors: 5 })
const data = sample(80, 3)
const queries = [
  [0.1, -0.2],
  [2.4, 2.9],
  [1.2, 1.1],
  [-1, 0.5],
]

describe('ensembleOfChains', () => {
  const orders = [
    [0, 1, 2],
    [2, 1, 0],
    [1, 2, 0],
  ]

  it('averages the label probabilities of one classifier chain per order', () => {
    const f = ensembleOfChains({ estimator: base(), orders }).fit(data)
    const chains = orders.map((order) => classifierChain({ estimator: base(), order }).fit(data))
    const mean = queries.map((_, r) =>
      [0, 1, 2].map((l) => chains.reduce((s, c) => s + (probabilities(c, queries)[r]?.[l] ?? 0), 0) / 3),
    )
    const got = toArray(f.predictProba(queries)) as number[][]
    mean.forEach((row, r) => {
      row.forEach((v, l) => {
        expect(got[r]?.[l]).toBeCloseTo(v, 12)
      })
    })
    // One tensor per chain, in the order of the plan, and the chains are the separately fitted ones.
    const each = f.predictProbaChains(queries).map((t) => toArray(t))
    chains.forEach((c, i) => {
      expect(each[i]).toEqual(probabilities(c, queries))
    })
    expect(f.nProblems).toBe(3)
    expect(f.params.plan.orders).toEqual(orders)
  })

  it('predicts the labels whose mean probability reaches the threshold', () => {
    const f = ensembleOfChains({ estimator: base(), orders }).fit(data)
    const proba = toArray(f.predictProba(queries)) as number[][]
    const predicted = toArray(f.predict(queries)) as number[][]
    proba.forEach((row, r) => {
      row.forEach((v, l) => {
        expect(predicted[r]?.[l]).toBe(v >= 0.5 ? 1 : 0)
      })
    })
    const strict = ensembleOfChains({ estimator: base(), orders, threshold: 1 }).fit(data)
    const loose = ensembleOfChains({ estimator: base(), orders, threshold: 0 }).fit(data)
    const count = (t: number[][]): number => t.flat().reduce((a, b) => a + b, 0)
    expect(count(toArray(loose.predict(queries)) as number[][])).toBe(12)
    expect(count(toArray(strict.predict(queries)) as number[][])).toBeLessThanOrEqual(count(predicted))
    expect(f.score(data)).toBeCloseTo(
      (toArray(f.predict(data.x)) as number[][]).filter((row, i) => row.every((v, l) => v === data.y[i]?.[l])).length /
        80,
      12,
    )
  })

  it('draws random orders from the key: permutations, reproducible, different for another key', () => {
    const f = ensembleOfChains({ estimator: base(), nChains: 6, key: key(1) }).fit(data)
    const again = ensembleOfChains({ estimator: base(), nChains: 6, key: key(1) }).fit(data)
    const other = ensembleOfChains({ estimator: base(), nChains: 6, key: key(2) }).fit(data)
    expect(f.params.plan.orders.length).toBe(6)
    for (const order of f.params.plan.orders) expect([...order].sort()).toEqual([0, 1, 2])
    expect(again.params.plan.orders).toEqual(f.params.plan.orders)
    expect(other.params.plan.orders).not.toEqual(f.params.plan.orders)
    // Without a key of its own the ensemble takes the key of the fit.
    const byRun = ensembleOfChains({ estimator: base(), nChains: 4 })
    expect(byRun.fit(data, { key: key(7) }).params.plan.orders).toEqual(
      byRun.fit(data, { key: key(7) }).params.plan.orders,
    )
  })

  it('takes every order of the labels from the library permutations', () => {
    const all = permutations([0, 1, 2])
    expect(all.length).toBe(6)
    const f = ensembleOfChains({ estimator: base(), orders: all }).fit(data)
    expect(f.nProblems).toBe(6)
    const p = toArray(f.predictProba(queries)) as number[][]
    for (const v of p.flat()) expect(v >= 0 && v <= 1).toBe(true)
  })

  it('counts a base without probabilities by its votes', () => {
    const votes = ensembleOfChains({ estimator: perceptron(), orders }).fit(data)
    const p = toArray(votes.predictProba(queries)) as number[][]
    for (const v of p.flat()) expect([0, 1 / 3, 2 / 3, 1].some((c) => Math.abs(c - v) < 1e-12)).toBe(true)
  })

  it('grows one chain per step in a session', () => {
    const est = ensembleOfChains({ estimator: base(), orders })
    const s = est.session(data, { steps: 3, mode: 'eager' })
    expect(s.fittedAt(0).nProblems).toBe(1)
    expect(s.fittedAt(2).nProblems).toBe(3)
  })

  it('refuses an order that is not a permutation, no chains, a bad threshold and no labels', () => {
    expect(() => ensembleOfChains({ estimator: base(), orders: [[0, 1]] }).fit(data)).toThrow(/not a permutation/)
    expect(() => ensembleOfChains({ estimator: base(), orders: [[0, 0, 1]] }).fit(data)).toThrow(/not a permutation/)
    expect(() => ensembleOfChains({ estimator: base(), nChains: 0 }).fit(data)).toThrow(/nChains/)
    expect(() => ensembleOfChains({ estimator: base(), threshold: 2 }).fit(data)).toThrow(/threshold/)
    expect(() => ensembleOfChains({ estimator: base() }).fit({ x: data.x })).toThrow(/label matrix/)
  })
})

describe('labelsets', () => {
  it('cuts subsets of distinct labels from a stream of permutations, covering every label', () => {
    for (const [labels, k, nSets] of [
      [5, 2, 3],
      [8, 3, 6],
      [7, 3, 14],
      [4, 9, 2],
    ] as const) {
      const sets = labelsets(labels, k, nSets, key(4))
      const size = Math.min(k, labels)
      expect(sets.length).toBe(nSets)
      for (const set of sets) {
        expect(set.length).toBe(size)
        expect(new Set(set).size).toBe(size)
        expect([...set].sort((a, b) => a - b)).toEqual(set)
      }
      expect(new Set(sets.flat()).size).toBe(labels)
      // Evenly: each label in about nSets * k / labels subsets.
      const seen = Array.from({ length: labels }, (_, l) => sets.filter((s) => s.includes(l)).length)
      const target = (nSets * size) / labels
      for (const c of seen) expect(Math.abs(c - target)).toBeLessThanOrEqual(2)
    }
  })

  it('is reproducible for a key and refuses what cannot cover the labels', () => {
    expect(labelsets(9, 3, 6, key(2))).toEqual(labelsets(9, 3, 6, key(2)))
    expect(labelsets(9, 3, 6, key(2))).not.toEqual(labelsets(9, 3, 6, key(3)))
    expect(() => labelsets(9, 3, 2, key(0))).toThrow(/cannot cover/)
    expect(() => labelsets(0, 3, 2, key(0))).toThrow(/labels/)
    expect(() => labelsets(5, 0, 2, key(0))).toThrow(/k must/)
  })
})

describe('rakel', () => {
  const sets = [
    [0, 1],
    [1, 2],
    [0, 2],
  ]

  it('is a label powerset on each subset, a label scoring the share of its subsets that predict it', () => {
    const f = rakel({ estimator: base(), sets }).fit(data)
    const predictions = sets.map(
      (set) =>
        toArray(
          labelPowerset({ estimator: base() })
            .fit({ x: data.x, y: data.y.map((row) => set.map((l) => row[l] ?? 0)) })
            .predict(queries),
        ) as number[][],
    )
    const votes = queries.map((_, r) =>
      [0, 1, 2].map((l) => {
        const holding = sets.map((set, s) => ({ at: set.indexOf(l), s })).filter((e) => e.at >= 0)
        const yes = holding.reduce((a, e) => a + (predictions[e.s]?.[r]?.[e.at] ?? 0), 0)
        return yes / holding.length
      }),
    )
    const got = toArray(f.predictProba(queries)) as number[][]
    votes.forEach((row, r) => {
      row.forEach((v, l) => {
        expect(got[r]?.[l]).toBeCloseTo(v, 12)
      })
    })
    expect(toArray(f.coverage)).toEqual([2, 2, 2])
    expect(f.nProblems).toBe(3)
  })

  it('is the label powerset when the one subset is every label', () => {
    const f = rakel({ estimator: base(), sets: [[0, 1, 2]] }).fit(data)
    const whole = labelPowerset({ estimator: base() }).fit(data)
    expect(toArray(f.predict(queries))).toEqual(toArray(whole.predict(queries)))
    expect(toArray(f.predictProba(queries))).toEqual(toArray(whole.predict(queries)))
  })

  it('draws its subsets from the key, twice the labels of them by default, all labels covered', () => {
    const f = rakel({ estimator: base(), key: key(5) }).fit(data)
    expect(f.params.plan.sets.length).toBe(6)
    for (const set of f.params.plan.sets) expect(set.length).toBe(3)
    const again = rakel({ estimator: base(), key: key(5) }).fit(data)
    expect(again.params.plan.sets).toEqual(f.params.plan.sets)
    const small = rakel({ estimator: base(), k: 2, nSets: 3, key: key(5) }).fit(data)
    expect(small.params.plan.sets.map((s) => s.length)).toEqual([2, 2, 2])
    expect(new Set(small.params.plan.sets.flat()).size).toBe(3)
  })

  it('never predicts a label that is in no subset, and scores the subset accuracy', () => {
    const f = rakel({ estimator: base(), sets: [[0, 1]] }).fit(data)
    const p = toArray(f.predictProba(queries)) as number[][]
    for (const row of p) expect(row[2]).toBe(0)
    expect(toArray(f.coverage)).toEqual([1, 1, 0])
    // Label 2 is never predicted, so no row with that label can be exactly right.
    const withoutLabel2 = data.y.filter((row) => row[2] === 0).length / data.y.length
    expect(f.score(data)).toBeLessThanOrEqual(withoutLabel2 + 1e-12)
  })

  it('grows one subset per step in a session', () => {
    const s = rakel({ estimator: base(), sets }).session(data, { steps: 3, mode: 'eager' })
    expect(s.fittedAt(0).nProblems).toBe(1)
    expect(toArray(s.fittedAt(1).coverage)).toEqual([1, 2, 1])
    expect(s.fittedAt(2).nProblems).toBe(3)
  })

  it('refuses sets with a label outside the range or repeated, too few subsets and a bad threshold', () => {
    expect(() => rakel({ estimator: base(), sets: [[0, 3]] }).fit(data)).toThrow(/distinct labels/)
    expect(() => rakel({ estimator: base(), sets: [[1, 1]] }).fit(data)).toThrow(/distinct labels/)
    expect(() => rakel({ estimator: base(), k: 1, nSets: 2 }).fit(data)).toThrow(/cannot cover/)
    expect(() => rakel({ estimator: base(), threshold: -1 }).fit(data)).toThrow(/threshold/)
  })
})
