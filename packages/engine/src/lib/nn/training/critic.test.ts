import { describe, expect, it } from 'vitest'
import { endOf } from '../../../testing/runs.ts'
import { cdist } from '../../numerics/geometry/index.ts'
import { adam, emd, sgd } from '../../optim/index.ts'
import { key, normal } from '../../random/index.ts'
import { add, full, item, mean, mul, sub, tensor, toArray } from '../../tensor/index.ts'
import { metricSeries, recorder, runAlgorithm } from '../../trace/index.ts'
import { mlp } from '../module/index.ts'
import { Linear } from '../module/layers.ts'
import { SpectralNorm } from '../module/parametrisation.ts'
import { criticAlgorithm, fitCritic } from './critic.ts'

// Four generated points at (-1, 0) and four real ones at (1, 0): the exact Wasserstein-1 distance is 2.
const real = tensor([
  [1, 0],
  [1, 0],
  [1, 0],
  [1, 0],
])
const fake = tensor([
  [-1, 0],
  [-1, 0],
  [-1, 0],
  [-1, 0],
])
const exact = emd(toArray(full([4], 0.25)), toArray(full([4], 0.25)), toArray(cdist(real, fake, 'euclidean'))).cost

describe('fitCritic', () => {
  it('a linear critic under the gradient penalty settles at slope 1.1 and estimates 1.1 times the exact distance', () => {
    // With f(x) = w . x + b the loss is -2 w_x + 10 (|w| - 1)^2, minimised at w = (1.1, 0): slope 1.1, estimate 2.2.
    const fit = fitCritic(new Linear(2, 1, { key: key(0) }), real, fake, {
      steps: 300,
      optimizer: adam({ learningRate: 0.05, b1: 0, b2: 0.9 }),
      key: key(1),
    })
    expect(exact).toBeCloseTo(2, 12)
    expect(fit.estimate.at(-1)).toBeCloseTo(1.1 * exact, 1)
    expect(fit.slope.at(-1)).toBeCloseTo(1.1, 1)
  })

  it('logs the estimate at each interval and the loss at every update', () => {
    const fit = fitCritic(new Linear(2, 1, { key: key(0) }), real, fake, { steps: 20, every: 5 })
    expect(fit.at).toEqual([4, 9, 14, 19])
    expect(fit.estimate).toHaveLength(4)
    expect(fit.losses).toHaveLength(20)
  })

  it('returns the fitted critic: its scores give the last estimate', () => {
    const fit = fitCritic(new Linear(2, 1, { key: key(0) }), real, fake, { steps: 12, every: 4 })
    const gap = item(sub(mean(fit.score(real)), mean(fit.score(fake))))
    expect(gap).toBeCloseTo(fit.estimate.at(-1) as number, 12)
    expect(fit.score(real).shape).toEqual([4])
  })

  it('with the non-saturating objective and no penalty it separates the samples and lowers its loss', () => {
    const fit = fitCritic(new Linear(2, 1, { key: key(0) }), real, fake, {
      objective: 'non-saturating',
      steps: 60,
      optimizer: sgd({ learningRate: 0.2 }),
    })
    expect(fit.losses.at(-1) as number).toBeLessThan(0.5 * (fit.losses[0] as number))
    expect(fit.estimate.at(-1) as number).toBeGreaterThan(0)
  })

  it('a spectrally normalised linear critic never estimates more than the exact distance', () => {
    const fit = fitCritic(new SpectralNorm(new Linear(2, 1, { key: key(0) }), { key: key(2) }), real, fake, {
      steps: 80,
      gradientPenalty: 0,
      optimizer: adam({ learningRate: 0.05, b1: 0, b2: 0.9 }),
    })
    expect(Math.max(...fit.estimate)).toBeLessThanOrEqual(exact * 1.02)
    expect(fit.estimate.at(-1) as number).toBeGreaterThan(1)
  })

  it('is a trackable algorithm with the estimate, the slope and the player on the tape', () => {
    const rec = recorder()
    runAlgorithm(criticAlgorithm(new Linear(2, 1, { key: key(0) }), real, fake, { steps: 6, every: 3 }), {
      maxSteps: 6,
      seed: 0,
      tracer: rec,
    })
    expect(metricSeries(rec.run(), 'critic/estimate').values).toHaveLength(2)
    expect(metricSeries(rec.run(), 'critic/slope').values).toHaveLength(2)
    expect(metricSeries(rec.run(), 'player/critic/loss').values).toHaveLength(6)
  })

  it('trains a critic of four ReLU units under the gradient penalty with finite losses', () => {
    // The input gradient of such a critic is zero at an interpolate where its units are all off; the norm there has the
    // subgradient 0, so the penalty's gradient in the critic's parameters is finite and the run does not diverge.
    const rec = recorder()
    const result = runAlgorithm(
      criticAlgorithm(mlp([2, 4, 1], { key: key(4) }), normal(key(5), [8, 2]), add(normal(key(6), [8, 2]), 2), {
        steps: 6,
        every: 2,
        batchSize: 8,
      }),
      { maxSteps: 6, seed: 0, tracer: rec },
    )
    expect(result.status).toBe('completed')
    const losses = metricSeries(rec.run(), 'player/critic/loss').values
    expect(losses).toHaveLength(6)
    expect(losses.every(Number.isFinite)).toBe(true)
  })

  it('ends a run on non-finite real samples diverged', () => {
    const run = endOf(
      criticAlgorithm(
        mlp([2, 16, 1], { key: key(4) }),
        mul(normal(key(5), [8, 2]), Number.NaN),
        add(normal(key(6), [8, 2]), 2),
        {
          steps: 6,
          every: 2,
          batchSize: 8,
        },
      ),
      6,
    )
    expect(run).toMatchObject({ status: 'diverged', steps: 1 })
    expect(run.reason).toContain('not finite')
  })

  it('rejects a number of steps that is not a count', () => {
    expect(() => criticAlgorithm(new Linear(2, 1, { key: key(0) }), real, fake, { steps: 0 })).toThrow(/steps/)
  })
})
