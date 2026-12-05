// Boosting and forests fitted before the split search and the histograms were sped up, pinned bit for bit: a hash of
// the fitted parameters and one of the predictions. The pins were taken from the code before the change.
import { describe, expect, it } from 'vitest'
import { bitExact, hashOf } from '../../testing/pins.ts'
import type { Fitted } from '../learn/estimator.ts'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { stateToJson } from '../trace/index.ts'
import { randomForestRegressor } from './forest.ts'
import { gradientBoostingClassifier, gradientBoostingRegressor } from './gradient-boosting.ts'
import { histGradientBoostingClassifier, histGradientBoostingRegressor } from './histogram-boosting.ts'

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

const k = key(5)

/** The hashes of the parameters and of the predictions (probabilities for a classifier) on `x`. */
function pin(f: Fitted, x: number[][]): string {
  const out = Array.from(toFlat(f.predictProba?.(x) ?? (f.predict?.(x) as never)))
  return `${hashOf(JSON.stringify(stateToJson(f.params)))} ${hashOf(JSON.stringify(stateToJson(out)))}`
}

describe.skipIf(!bitExact)('tree ensembles, pinned', () => {
  it('gradient boosting and a random forest', () => {
    const gb = gradientBoostingRegressor({ nEstimators: 6, maxDepth: 3 }).fit({ x: A.x, y: A.target }, { key: k })
    expect(pin(gb, B.x)).toBe('018e6f561425fdf0 4593145c4d79701a')
    const sub = gradientBoostingClassifier({ nEstimators: 4, maxDepth: 2, subsample: 0.7 })
    expect(pin(sub.fit({ x: A.x, y: A.label }, { key: k }), B.x)).toBe('afa538d9f603a48b 9b347acf9b494065')
    const rf = randomForestRegressor({ nEstimators: 5, maxDepth: 5 }).fit({ x: A.x, y: A.target }, { key: k })
    expect(pin(rf, B.x)).toBe('1ee539a541b7193d 6310d4005cc8ef00')
  })

  it('histogram boosting with missing values and weights, few bins, and Poisson with early stopping', () => {
    const r = histGradientBoostingRegressor({ nEstimators: 8, minSamplesLeaf: 4 })
    expect(pin(r.fit({ x: A.x, y: A.target, weights: A.weights }, { key: k }), A.x)).toBe(
      'b02ae44b2537666f 440bfea3a98228c5',
    )
    const c = histGradientBoostingClassifier({ nEstimators: 5, minSamplesLeaf: 3, maxBins: 8, l2: 0.5 })
    expect(pin(c.fit({ x: A.x, y: A.label }, { key: k }), A.x)).toBe('99bf77ea5ae49378 a70e9b86e8563832')
    const p = histGradientBoostingRegressor({
      nEstimators: 8,
      minSamplesLeaf: 4,
      loss: 'poisson',
      validationFraction: 0.2,
      nIterNoChange: 2,
    })
    const counts = B.target.map((v) => Math.exp(v / 2))
    expect(pin(p.fit({ x: B.x, y: counts }, { key: k }), B.x)).toBe('bb7de28b427a8017 d8e6ffb900399ca5')
  })
})
