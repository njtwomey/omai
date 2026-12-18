import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { add, div, mul, sub, tanh, tensor, toFlat, type Value, zeros } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { gaussianMixtureTruth, linearSchedule } from './diffusion-models.ts'
import { gaussianNoiseModel, scoreDistillationAlgorithm, scoreDistillationGradient } from './score-distillation.ts'

const schedule = linearSchedule()
const first = (x: Value): number => toFlat(x)[0] as number

describe('scoreDistillationGradient', () => {
  // A model that knows every sample is c: its noise estimate is (x_t - alpha c) / sigma.
  const knowing = (c: number) => (xt: Value, t: number) => div(sub(xt, schedule.alpha(t) * c), schedule.sigma(t))

  it('is alpha sigma (x - c) for a model that knows the clean sample, whatever noise is drawn', () => {
    for (const seed of [0, 1, 2]) {
      const { gradient } = scoreDistillationGradient(knowing(1), schedule, [[0.5]], key(seed), { t: 0.4 })
      expect(first(gradient)).toBeCloseTo(schedule.alpha(0.4) * schedule.sigma(0.4) * (0.5 - 1), 12)
    }
  })

  it('without the baseline keeps the injected noise in the estimate, which only adds variance', () => {
    const gradients = [0, 1, 2, 3].map((seed) =>
      first(scoreDistillationGradient(knowing(1), schedule, [[0.5]], key(seed), { t: 0.4, baseline: false }).gradient),
    )
    expect(new Set(gradients).size).toBeGreaterThan(1)
  })

  it('carries the residual back through the renderer', () => {
    const plain = scoreDistillationGradient(knowing(1), schedule, [[0.5]], key(0), { t: 0.4 })
    const bounded = scoreDistillationGradient(knowing(1), schedule, [[0.5]], key(0), { t: 0.4, render: tanh })
    // For tanh the image is tanh(0.5), so the residual differs, and the Jacobian 1 - tanh^2 scales it.
    const x = Math.tanh(0.5)
    const expected = schedule.alpha(0.4) * schedule.sigma(0.4) * (x - 1) * (1 - x * x)
    expect(first(bounded.gradient)).toBeCloseTo(expected, 12)
    expect(first(plain.images)).toBeCloseTo(0.5, 12)
  })

  it('weights by sigma squared, sigma or nothing', () => {
    const at = (weighting: 'sigma-squared' | 'sigma' | 'constant'): number =>
      first(scoreDistillationGradient(knowing(1), schedule, [[0.5]], key(0), { t: 0.4, weighting }).gradient)
    const sigma = schedule.sigma(0.4)
    expect(at('sigma-squared') / at('constant')).toBeCloseTo(sigma * sigma, 12)
    expect(at('sigma') / at('constant')).toBeCloseTo(sigma, 12)
  })

  it('refuses parameters that are not a matrix', () => {
    expect(() => scoreDistillationGradient(knowing(1), schedule, [0.5, 1], key(0))).toThrow(/\[n, p\]/)
  })
})

describe('gaussianNoiseModel', () => {
  it('is the exact noise predictor of a Gaussian: it agrees with the mixture truth of one component', () => {
    const truth = gaussianMixtureTruth({ means: [[0.4, -0.2]], stds: 0.3 })
    // Four points with the population mean (0.4, -0.2) and the covariance 0.3^2 I.
    const spread = 0.3
    const images = tensor([
      [0.4 + spread, -0.2 + spread],
      [0.4 - spread, -0.2 - spread],
      [0.4 + spread, -0.2 - spread],
      [0.4 - spread, -0.2 + spread],
    ])
    const fitted = gaussianNoiseModel(schedule, images)
    const exact = truth.model(schedule, 'epsilon')
    const x = tensor([
      [0.1, 0.5],
      [-0.7, 0.2],
    ])
    for (const t of [0.1, 0.5, 0.9]) {
      const a = toFlat(fitted(x, t))
      const b = toFlat(exact(x, t))
      for (const [i, v] of a.entries()) expect(v).toBeCloseTo(b[i] as number, 6)
    }
  })
})

describe('scoreDistillationAlgorithm', () => {
  const truth = gaussianMixtureTruth({ means: [[0.5, -0.5]], stds: 0.3 })
  const model = truth.model(schedule, 'epsilon')
  const start = add(mul(normal(key(0), [32, 2]), 0.5), tensor([-0.5, 0.5]))
  const run = (options: Parameters<typeof scoreDistillationAlgorithm>[3]) =>
    runAlgorithm(
      scoreDistillationAlgorithm(model, schedule, start, { steps: 250, reference: [[0.5, -0.5]], ...options }),
      {
        maxSteps: 250,
      },
    )

  it('pulls every particle to the mode of the model, and the spread of the cloud collapses', () => {
    const result = run({})
    expect(result.status).toBe('completed')
    expect(result.state.distance).toBeLessThan(0.1)
    expect(result.state.spread).toBeLessThan(0.1)
  })

  it('keeps a spread like that of the model in the variational form', () => {
    const result = run({ variational: true })
    // A Gaussian of standard deviation 0.3 in two dimensions has a root mean square distance of 0.3 sqrt(2) = 0.42.
    expect(result.state.spread).toBeGreaterThan(0.3)
    expect(result.state.spread).toBeLessThan(0.55)
    expect(Math.abs(result.state.distance - 0.42)).toBeLessThan(0.15)
  })

  it('works through a bounded renderer, and the images stay inside it', () => {
    const result = run({ render: tanh })
    expect(result.state.distance).toBeLessThan(0.15)
    expect(Math.max(...toFlat(result.state.images).map(Math.abs))).toBeLessThan(1)
  })

  it('ends diverged when the model gives something that is not a number', () => {
    const lost = (x: Value): Value => mul(zeros(x.shape), Number.NaN)
    const result = runAlgorithm(scoreDistillationAlgorithm(lost, schedule, start, { steps: 5 }), { maxSteps: 5 })
    expect(result.status).toBe('diverged')
  })

  it('refuses a start that is not a matrix', () => {
    expect(() => scoreDistillationAlgorithm(model, schedule, [0, 1])).toThrow(/\[n, p\]/)
  })
})
