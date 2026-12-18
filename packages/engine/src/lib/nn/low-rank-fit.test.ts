import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { haarOrthogonal, svd } from '../numerics/linalg/index.ts'
import { key } from '../random/index.ts'
import {
  arange,
  matmul,
  mul,
  pow,
  reshape,
  sin,
  type Tensor,
  tensor,
  toArray,
  toFlat,
  transpose,
  zeros,
} from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { lowRankFit, lowRankFitAlgorithm } from './low-rank-fit.ts'

/** A matrix with the singular values given and random singular vectors. */
const withSpectrum = (sigma: Tensor, seed: number): Tensor => {
  const n = sigma.shape[0] ?? 0
  return matmul(mul(haarOrthogonal(key(seed), n), sigma), transpose(haarOrthogonal(key(seed + 1), n))) as Tensor
}

const diagonal = tensor([
  [3, 0, 0],
  [0, 2, 0],
  [0, 0, 1],
])
const decaying = withSpectrum(tensor([1, 0.5, 1 / 3, 0.25, 0.2, 1 / 6, 1 / 7, 0.125]), 1)

describe('lowRankFit', () => {
  it('has the Eckart-Young floor: half the squared singular values beyond the rank', () => {
    expect(lowRankFit(diagonal, { rank: 1, steps: 0 }).floor).toBeCloseTo(2.5, 12)
    expect(lowRankFit(diagonal, { rank: 2, steps: 0 }).floor).toBeCloseTo(0.5, 12)
    expect(lowRankFit(diagonal, { rank: 3, steps: 0 }).floor).toBe(0)
    expect(toFlat(lowRankFit(diagonal, { rank: 1, steps: 0 }).targetSpectrum)).toEqual([3, 2, 1])
  })

  it('starts LoRA at nothing and PiSSA at the best rank-r approximation, which gradient descent leaves where it is', () => {
    const lora = lowRankFit(diagonal, { rank: 2, steps: 1 })
    expect(toFlat(lora.losses)[0]).toBeCloseTo(0.5 * (9 + 4 + 1), 12)
    const pissa = lowRankFit(diagonal, { rank: 2, init: 'pissa', optimiser: 'sgd', steps: 20 })
    for (const loss of toFlat(pissa.losses)) expect(loss).toBeCloseTo(0.5, 12)
    // The product is the truncated decomposition: diag(3, 2, 0).
    const product = toArray(mul(matmul(pissa.factors.b, pissa.factors.a), pissa.scale)) as number[][]
    expect(product[0]?.[0]).toBeCloseTo(3, 10)
    expect(product[1]?.[1]).toBeCloseTo(2, 10)
    expect(product[2]?.[2]).toBeCloseTo(0, 10)
  })

  it('reaches the floor from LoRA, with the singular values of the product the largest ones of the target', () => {
    const fit = lowRankFit(decaying, { rank: 2, alpha: 4, steps: 300, learningRate: 0.01, every: 100 })
    const losses = toFlat(fit.losses)
    expect(losses).toHaveLength(301)
    expect(losses[300]).toBeLessThan(fit.floor + 1e-3)
    expect(losses[300]).toBeGreaterThanOrEqual(fit.floor - 1e-9)
    expect(fit.checkpoints.map((c) => c.step)).toEqual([0, 100, 200, 300])
    const last = fit.checkpoints[3]?.spectrum as Tensor
    const target = toFlat(fit.targetSpectrum)
    toFlat(last).forEach((v, i) => {
      expect(v).toBeCloseTo(target[i] ?? Number.NaN, 2)
    })
  })

  it('records the spectrum of the product as the full decomposition of the scaled factors gives it', () => {
    const fit = lowRankFit(decaying, { rank: 3, alpha: 2, scale: 'inverse-sqrt', steps: 25, every: 25 })
    const direct = toFlat(svd(mul(matmul(fit.factors.b, fit.factors.a), fit.scale)).s).slice(0, 3)
    const recorded = toFlat(fit.checkpoints[fit.checkpoints.length - 1]?.spectrum as Tensor)
    recorded.forEach((v, i) => {
      expect(v).toBeCloseTo(direct[i] ?? Number.NaN, 10)
    })
  })

  it('learns slowly at a high rank under alpha over r, and not under alpha over the square root of r', () => {
    const wide = withSpectrum(pow(arange(1, 17), -0.5) as Tensor, 1)
    const gap = (scale: 'inverse' | 'inverse-sqrt'): number => {
      const fit = lowRankFit(wide, {
        rank: 16,
        scale,
        alpha: 2,
        optimiser: 'sgd',
        learningRate: 0.5,
        steps: 60,
        every: 60,
      })
      return (toFlat(fit.losses)[60] ?? Number.NaN) - fit.floor
    }
    expect(gap('inverse-sqrt') * 10).toBeLessThan(gap('inverse'))
  })

  it('refuses a rank out of range, a target that is not a matrix, factors of the wrong shape and settings out of range', () => {
    const code = (f: () => unknown): string | undefined => {
      try {
        f()
      } catch (e) {
        return e instanceof OmaiError ? e.code : 'other'
      }
      return undefined
    }
    expect(code(() => lowRankFit(diagonal, { rank: 0 }))).toBe('value')
    expect(code(() => lowRankFit(diagonal, { rank: 4 }))).toBe('value')
    expect(code(() => lowRankFit(diagonal, { rank: 1, alpha: 0 }))).toBe('value')
    expect(code(() => lowRankFit(diagonal, { rank: 1, learningRate: -1 }))).toBe('value')
    expect(code(() => lowRankFit(diagonal, { rank: 1, every: 0 }))).toBe('value')
    expect(code(() => lowRankFit([1, 2, 3], { rank: 1 }))).toBe('shape')
    expect(code(() => lowRankFit(diagonal, { rank: 1, init: { a: [[1, 2]], b: [[1], [2], [3]] } }))).toBe('shape')
  })
})

describe('lowRankFitAlgorithm', () => {
  it('takes the same steps as the function and records the loss, the gap above the floor and the spectrum', () => {
    const options = {
      rank: 2,
      alpha: 4,
      steps: 12,
      every: 4,
      init: { a: reshape(mul(sin(arange(16)), 0.1), [2, 8]), b: zeros([8, 2]) },
    } as const
    const fit = lowRankFit(decaying, options)
    const run = runAlgorithm(lowRankFitAlgorithm(decaying, options), { maxSteps: 12 })
    expect(run.status).toBe('completed')
    expect(run.state.iteration).toBe(12)
    expect(run.state.loss).toBeCloseTo(toFlat(fit.losses)[12] ?? Number.NaN, 12)
    toFlat(run.state.a).forEach((v, i) => {
      expect(v).toBeCloseTo(toFlat(fit.factors.a)[i] ?? Number.NaN, 12)
    })
    // The spectrum is recorded every fourth step and at the last.
    expect(run.state.recorded).toBe(12)
  })
})
