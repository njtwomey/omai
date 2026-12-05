// The trees grown before the split search was sped up (the ranks of a presort in place of a comparator sort per
// node, candidates built only when kept), pinned bit for bit: every state of the growth, candidates included, hashed.
// The pins were taken from the code before the change; `record: 'all'` is the record every tree kept then.
import { describe, expect, it } from 'vitest'
import { bitExact, trajectoryPin } from '../../testing/pins.ts'
import type { LearnData } from '../learn/estimator.ts'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { type GrowOptions, growTreeAlgorithm, splitProblem, treeData } from './grow.ts'

/**
 * Features with ties (every other column rounded to halves) and, at the given rate, missing values (NaN), a label of
 * three classes, a target and weights, drawn from a key.
 */
function dataset(seed: number, n: number, d: number, missing: number) {
  const u = toFlat(uniform(key(seed), [n, d]))
  const m = toFlat(uniform(key(seed + 1), [n, d]))
  const e = toFlat(uniform(key(seed + 2), [n]))
  const x = Array.from({ length: n }, (_, i) =>
    Array.from({ length: d }, (_, j) => {
      if ((m[i * d + j] ?? 0) < missing) return Number.NaN
      const v = 4 * (u[i * d + j] ?? 0) - 2
      return j % 2 === 0 ? Math.round(2 * v) / 2 : v
    }),
  )
  const z = x.map(([a = 0, b = 0], i) => (Number.isNaN(a) ? 0 : a * a) - (Number.isNaN(b) ? 0 : b) + (e[i] ?? 0) - 0.5)
  return {
    x,
    label: z.map((v) => (v > 0.5 ? 2 : v > -0.5 ? 1 : 0)),
    target: z,
    weights: Array.from(e, (v) => 0.5 + v),
  }
}

const A = dataset(11, 120, 4, 0.08)
const B = dataset(21, 90, 4, 0)

/** Column 2 as category codes. */
const coded = (x: number[][]): number[][] => x.map((row, i) => row.map((v, j) => (j === 2 ? (i * 7) % 5 : v)))

const base = {
  splitter: 'best',
  minSamplesSplit: 2,
  minSamplesLeaf: 1,
  minWeightFractionLeaf: 0,
  maxFeatures: 'all',
  minImpurityDecrease: 0,
} as const

function grown(
  data: LearnData,
  classifier: boolean,
  options: GrowOptions,
  categorical: readonly number[] = [],
): string {
  const td = treeData(data, classifier, 'pins')
  const info = { task: classifier ? 'classification' : 'regression', classes: td.classes, nFeatures: td.x.d } as const
  return trajectoryPin(growTreeAlgorithm(splitProblem(td, options, categorical), options, info), 400)
}

describe.skipIf(!bitExact)('the growth of a tree, pinned', () => {
  it('classification: Gini with ties, missing values and weights; entropy with a category; gain ratio best first', () => {
    expect(
      grown({ x: A.x, y: A.label, weights: A.weights }, true, {
        ...base,
        record: 'all',
        criterion: 'gini',
        maxDepth: 5,
      }),
    ).toBe('37 converged 258b748a959d50f0')
    expect(
      grown({ x: coded(A.x), y: A.label }, true, { ...base, record: 'all', criterion: 'entropy', maxDepth: 4 }, [2]),
    ).toBe('23 converged a9bc95e9f4a64e25')
    expect(
      grown({ x: B.x, y: B.label }, true, { ...base, record: 'all', criterion: 'gain_ratio', maxLeafNodes: 7 }),
    ).toBe('6 converged 7ebad1580da20bc6')
  })

  it('regression: Friedman with missing values and weights, absolute error, Poisson, a category', () => {
    expect(
      grown({ x: A.x, y: A.target, weights: A.weights }, false, {
        ...base,
        record: 'all',
        criterion: 'friedman_mse',
        maxDepth: 5,
      }),
    ).toBe('51 converged 999b901c21a49778')
    expect(
      grown({ x: A.x, y: A.target }, false, { ...base, record: 'all', criterion: 'absolute_error', maxDepth: 3 }),
    ).toBe('15 converged 02de25428cf344c2')
    const counts = B.target.map((v) => Math.exp(v / 2))
    expect(
      grown({ x: B.x, y: counts }, false, {
        ...base,
        record: 'all',
        criterion: 'poisson',
        maxDepth: 4,
        growth: 'breadth',
      }),
    ).toBe('31 converged d77817db78498119')
    expect(
      grown(
        { x: coded(A.x), y: A.target },
        false,
        { ...base, record: 'all', criterion: 'squared_error', maxDepth: 4, minSamplesLeaf: 3 },
        [2],
      ),
    ).toBe('23 converged d99dc56034947baa')
  })

  it('the random splitter on two features a split, the best five candidates, and none', () => {
    expect(
      grown({ x: A.x, y: A.label }, true, {
        ...base,
        record: 'all',
        criterion: 'gini',
        splitter: 'random',
        maxFeatures: 2,
        maxDepth: 6,
      }),
    ).toBe('35 converged fe3ee786f7c8c038')
    expect(grown({ x: A.x, y: A.target }, false, { ...base, record: 5, criterion: 'squared_error', maxDepth: 4 })).toBe(
      '31 converged cda74e8e5eee6d7a',
    )
    expect(grown({ x: A.x, y: A.label }, true, { ...base, record: 0, criterion: 'gini' })).toBe(
      '47 converged 17aa0a592a878879',
    )
  })
})
