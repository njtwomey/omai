import { describe, expect, it } from 'vitest'
import { expectClose } from '../../testing/close.ts'
import { createContext, defaultContext, setDefaultContext } from '../context/index.ts'
import { inv } from '../numerics/linalg/index.ts'
import { key, normal } from '../random/index.ts'
import {
  add,
  concat,
  div,
  eye,
  linspace,
  matmul,
  mul,
  ones,
  reshape,
  sin,
  tensor,
  toFlat,
  transpose,
  type Value,
} from '../tensor/index.ts'
import { metricSeries } from '../trace/index.ts'
import { bayesByBackpropClassifier, bayesByBackpropRegressor } from './bayes-by-backprop.ts'

// The benchmark of probprog/models/neural-network.ts: a noisy sine with a gap in the middle of the inputs (sixteen points).
const xs = concat([linspace(-2, -0.5, 8), linspace(0.5, 2, 8)], 0)
const gapData = {
  x: reshape(xs, [16, 1]) as Value,
  y: add(sin(mul(xs, 1.5)), mul(normal(key(1), [16]), 0.15)),
}
const testInputs = reshape(tensor([-3, -1.25, 0, 1.25, 3]), [5, 1]) as Value

describe('Bayes by Backprop regression on a noisy sine with a gap', () => {
  const estimator = bayesByBackpropRegressor({
    hidden: [3],
    activation: 'tanh',
    noise: 0.15,
    epochs: 400,
    learningRate: 0.02,
    initialScale: 0.1,
  })
  const fit = estimator.fit(gapData, { key: key(2) })

  it('trains in a few hundred steps: the loss falls and the ELBO rises', () => {
    const loss = metricSeries(fit.run, 'train/loss').values
    expect(loss.length).toBe(400)
    const early = loss.slice(0, 20).reduce((a, b) => a + b, 0) / 20
    const late = loss.slice(-20).reduce((a, b) => a + b, 0) / 20
    expect(late).toBeLessThan(0.5 * early)
    const s = estimator.session(gapData, { key: key(2) })
    s.advance()
    const before = s.probe(0, 'bnn/elbo') as number
    const after = s.probe(400, 'bnn/elbo') as number
    expect(after).toBeGreaterThan(before + 20)
    // the closed-form KL of the probe is the fitted value's
    expect(s.probe(400, 'bnn/kl') as number).toBeCloseTo(fit.kl(), 10)
    expect(s.probe(400, 'bnn/kl') as number).toBeGreaterThan(0)
    expect(s.probe(400, 'bnn/noise')).toBe(0.15)
    expect(s.probe(0, 'bnn/posteriorScale') as number).toBeCloseTo(0.1, 6)
  })

  it('has a predictive standard deviation larger in the gap than at the data, by a margin', () => {
    const p = fit.predictive(testInputs, { samples: 400, key: key(3) })
    const sd = toFlat(p.epistemic).map(Math.sqrt)
    const [far1, near1, gap, near2, far2] = sd as [number, number, number, number, number]
    // the posterior mean is close to the curve at the data and in the gap
    const mean = toFlat(p.mean)
    expect(Math.abs((mean[1] as number) - Math.sin(1.5 * -1.25))).toBeLessThan(0.3)
    expect(Math.abs((mean[3] as number) - Math.sin(1.5 * 1.25))).toBeLessThan(0.3)
    expect(Math.abs(mean[2] as number)).toBeLessThan(0.4)
    // measured on this key: 0.17 in the gap against 0.09 and 0.10 at the data
    expect(gap).toBeGreaterThan(1.25 * Math.max(near1, near2))
    expect(far1).toBeGreaterThan(0)
    expect(far2).toBeGreaterThan(0)
    // total variance = epistemic + aleatoric, the aleatoric part being the known noise
    expectClose(p.aleatoric, mul(ones([5, 1]), 0.15 ** 2), 1e-12)
    expectClose(p.variance, add(p.epistemic, p.aleatoric), 1e-12)
  })

  it('predicts by the posterior mean and records the predictive on a grid for a view to play', () => {
    expect(fit.predict(testInputs).shape).toEqual([5])
    const s = estimator.session(gapData, { key: key(2) })
    s.advance()
    const grid = s.probe(400, 'bnn/predictive') as { x: number[]; mean: number[]; sd: number[]; epistemicSd: number[] }
    expect(grid.x.length).toBe(60)
    expect(grid.sd.length).toBe(60)
    const at = (v: number): number => grid.x.findIndex((g) => g >= v)
    expect(grid.epistemicSd[at(0)] as number).toBeGreaterThan(grid.epistemicSd[at(1.25)] as number)
  })

  it('has the three forward estimators as a hyperparameter slot', () => {
    for (const kind of ['weight', 'local', 'flipout']) {
      const small = estimator.with({ epochs: 30, estimator: { kind } }).fit(gapData, { key: key(4) })
      const p = small.predictive(testInputs, { samples: 6 })
      expect(toFlat(p.mean).every(Number.isFinite)).toBe(true)
    }
  })
})

describe('Bayes by Backprop with a learned noise', () => {
  it('learns the observation noise from its initial value towards the noise of the data', () => {
    const fit = bayesByBackpropRegressor({
      hidden: [3],
      epochs: 400,
      learningRate: 0.02,
      initialScale: 0.1,
      initialNoise: 0.8,
    }).fit(gapData, { key: key(2) })
    const sd = toFlat(fit.predictive(testInputs, { samples: 8 }).aleatoric).map(Math.sqrt)
    expect(sd[0] as number).toBeLessThan(0.8)
    expect(sd[0] as number).toBeGreaterThan(0.1)
    expect(fit.predict(testInputs).shape).toEqual([5])
  })
})

describe('Bayes by Backprop with no hidden layer is Bayesian linear regression', () => {
  const N = 30
  const NOISE = 0.5
  const PRIOR = 2
  const x = normal(key(1), [N, 2])
  const phi = concat([x, ones([N, 1])], 1)
  const y = add(matmul(phi, tensor([1.5, -2, 0.7])), mul(normal(key(2), [N]), NOISE))
  const precision = add(div(matmul(transpose(phi), phi), NOISE ** 2), mul(eye(3), 1 / PRIOR ** 2))
  const exactMean = toFlat(matmul(inv(precision), div(matmul(transpose(phi), y), NOISE ** 2)))
  const exactSd = toFlat(matmul(precision, eye(3)))
    .filter((_, i) => i % 4 === 0)
    .map((p) => 1 / Math.sqrt(p))

  it('reaches the exact posterior mean and the diagonal-precision standard deviations', () => {
    const fit = bayesByBackpropRegressor({
      hidden: [],
      noise: NOISE,
      priorScale: PRIOR,
      initialScale: 0.3,
      learningRate: 0.05,
      schedule: { kind: 'inverseTime', decayRate: 1 / 300 },
      epochs: 6000,
    }).fit({ x, y }, { key: key(5) })
    const q = fit.posterior()
    const mu = [...toFlat(q['0.weight_mean'] as Value), ...toFlat(q['0.bias_mean'] as Value)]
    const sd = [...toFlat(q['0.weight_scale'] as Value), ...toFlat(q['0.bias_scale'] as Value)]
    for (const [i, m] of mu.entries())
      expect(Math.abs(m - (exactMean[i] as number)) / (exactSd[i] as number), `mean ${i}`).toBeLessThan(0.2)
    for (const [i, s] of sd.entries()) expect(Math.abs(s / (exactSd[i] as number) - 1), `sd ${i}`).toBeLessThan(0.08)
  })

  it('anneals the weight of the KL term linearly over the warm-up', () => {
    const s = bayesByBackpropRegressor({ hidden: [], noise: NOISE, epochs: 5, klWarmup: 10, klWeight: 0.8 }).session(
      { x, y },
      { key: key(5) },
    )
    s.advance()
    expect(s.probe(0, 'bnn/klWeight')).toBe(0)
    expect(s.probe(5, 'bnn/klWeight') as number).toBeCloseTo(0.4, 12)
  })
})

describe('Bayes by Backprop classification', () => {
  const n = 60
  const cluster = normal(key(7), [n, 2], { scale: 0.6 })
  const labels = tensor(Array.from({ length: n }, (_, i) => (i % 2 === 0 ? 0 : 1)))
  const centre = tensor(Array.from({ length: n }, (_, i) => (i % 2 === 0 ? [-1.5, 0] : [1.5, 0])))
  const data = { x: add(cluster, centre), y: labels }
  const fit = bayesByBackpropClassifier({ hidden: [8], epochs: 250, learningRate: 0.03, initialScale: 0.1 }).fit(data, {
    key: key(8),
  })

  it('separates two clusters and predicts the labels given, with probabilities that sum to one', () => {
    expect(fit.classes).toEqual([0, 1])
    const predicted = toFlat(fit.predict(data.x))
    const accuracy = predicted.filter((p, i) => p === toFlat(labels)[i]).length / n
    expect(accuracy).toBeGreaterThan(0.9)
    const proba = fit.predictProba?.(
      tensor([
        [-1.5, 0],
        [1.5, 0],
        [0, 4],
      ]),
    ) as Value
    const rows = toFlat(proba)
    for (let i = 0; i < 3; i++) expect((rows[2 * i] as number) + (rows[2 * i + 1] as number)).toBeCloseTo(1, 12)
    expect(rows[0] as number).toBeGreaterThan(0.8)
    expect(rows[3] as number).toBeGreaterThan(0.8)
  })

  it('reports the entropy of the mean and the mutual information between the label and the weights', () => {
    const p = fit.predictive(
      tensor([
        [-1.5, 0],
        [0, 0],
        [6, 6],
      ]),
      { samples: 100 },
    )
    expect(p.entropy?.shape).toEqual([3])
    for (const v of toFlat(p.mutualInformation as Value)) expect(v).toBeGreaterThanOrEqual(-1e-12)
    // the boundary between the clusters is more uncertain than the centre of one
    expect(toFlat(p.entropy as Value)[1] as number).toBeGreaterThan(toFlat(p.entropy as Value)[0] as number)
  })

  it('revives from its parameters with the same predictions', () => {
    const { estimator } = fit
    expect(estimator).toBe('bayes-by-backprop-classifier')
    const again = bayesByBackpropClassifier({ hidden: [8], epochs: 250, learningRate: 0.03, initialScale: 0.1 }).revive(
      fit.params,
    )
    expectClose(again.predict(data.x), fit.predict(data.x), 0)
  })
})

// A keyed fit does not read the default context (known issue of the December 2026 review): its predictive, and the
// exposition made from it at fit time, are the same whatever the default context's seed.
describe('Bayes by Backprop and the default context', () => {
  it('predicts the same under two default contexts', () => {
    const x = [[-1], [-0.5], [0.5], [1], [-1.2], [1.2]]
    const y = [0, 0, 1, 1, 0, 1]
    const fitUnder = (seed: number): readonly number[] => {
      const before = setDefaultContext(createContext({ seed }))
      try {
        const f = bayesByBackpropClassifier({ hidden: [4], epochs: 5, predictSamples: 5 }).fit(
          { x, y },
          { key: key(1) },
        )
        return Array.from(toFlat(f.predictProba?.(x) as Value))
      } finally {
        setDefaultContext(before)
      }
    }
    expect(fitUnder(11)).toEqual(fitUnder(12))
    expect(defaultContext()).toBeDefined()
  })
})
