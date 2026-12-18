import { learnGolden, num } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { toFlat } from '../tensor/index.ts'
import { additiveClassifier, additiveDistribution, additiveRegressor } from './neural.ts'

// An additive network with fixed-knot P-spline terms, trained to convergence, is the minimiser of n times its mean loss plus
// lambda times the squared second differences of the coefficients; the oracle minimises that objective directly in numpy
// and scipy (the P-spline basis of Eilers and Marx from scipy's B-splines).
const cosine = (steps: number) => ({ kind: 'cosine', steps, endRatio: 0.001 })
const flat = (t: Tensor): number[] => Array.from(toFlat(t))
const centred = (v: readonly number[]): number[] => {
  const m = v.reduce((a, b) => a + b, 0) / v.length
  return v.map((u) => u - m)
}
const base = (lambda: number, epochs: number) => ({
  interiorKnots: 4,
  boundary: 'extended' as const,
  lambda,
  epochs,
  learningRate: 0.05,
  schedule: cosine(epochs),
})

learnGolden('additive networks against the penalised models they minimise', 'gam/neural', {
  regressor: ([x, y], p) => {
    const fit = additiveRegressor
      .with(base(num(p, 'lam'), 800))
      .fit({ x: x as Tensor, y: y as Tensor }, { key: key(2) })
    const terms = flat(fit.predictTerms?.(x as Tensor) as Tensor)
    const d = terms.length / ((x as Tensor).shape[0] ?? 1)
    return {
      fitted: flat(fit.predict?.(x as Tensor) as Tensor),
      terms: Array.from({ length: terms.length / d }, (_, i) => [
        ...Array.from({ length: d }, (__, j) => terms[i * d + j] ?? 0),
      ]).map((row, i, rows) => row.map((_, j) => centred(rows.map((r) => r[j] ?? 0))[i] ?? 0)),
      edf: Object.values(fit.edfTerms ?? {}),
    }
  },
  classifier: ([x, y], p) => {
    const fit = additiveClassifier
      .with(base(num(p, 'lam'), 1500))
      .fit({ x: x as Tensor, y: y as Tensor }, { key: key(2) })
    return { proba: fit.predictProba?.(x as Tensor) as Tensor }
  },
  distribution: ([x, y], p) => {
    const fit = additiveDistribution
      .with({ ...base(num(p, 'lam'), 1500), family: 'normal' })
      .fit({ x: x as Tensor, y: y as Tensor }, { key: key(2) })
    return { parameters: fit.predictParameters?.(x as Tensor) as Tensor }
  },
})
