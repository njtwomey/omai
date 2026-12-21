import { describe, expect, it } from 'vitest'
import { generate, type TruthRecord } from '../data/index.ts'
import { key } from '../random/index.ts'
import { greater, less, mean, reshape, type Tensor, toFlat, type Value } from '../tensor/index.ts'
import { quantileModelOutputs } from './quantile-outputs.ts'

const made = (seed: number, knobs: Record<string, number | string> = {}) =>
  generate(quantileModelOutputs, { key: key(seed), knobs: { n: 20000, levels: 9, ...knobs } })

const extraOf = (out: ReturnType<typeof made>, name: string): Tensor =>
  ((out.truth.extra ?? {}) as TruthRecord)[name] as Tensor

/** The share of the outcomes below the predicted quantile of each level. */
const empirical = (out: ReturnType<typeof made>): number[] =>
  toFlat(mean(less(reshape(out.data.y, [out.data.y.shape[0] ?? 0, 1]), out.data.x), 0))

describe('quantileModelOutputs', () => {
  it('has the predicted quantiles as features, the outcomes as targets, and the covariates as a latent', () => {
    const out = made(0, { n: 50, levels: 5 })
    expect(out.data.x.shape).toEqual([50, 5])
    expect(out.data.y.shape).toEqual([50])
    expect(((out.truth.latents ?? {})['covariate'] as Tensor).shape).toEqual([50, 1])
    expect(out.data.featureNames).toEqual(['q0.167', 'q0.333', 'q0.5', 'q0.667', 'q0.833'])
  })

  it('has quantiles that increase with the level, whatever the width and bias', () => {
    const out = made(1, { n: 200, width: 0.4, bias: 1 })
    const q = toFlat(out.data.x)
    for (let i = 0; i < 200; i++)
      for (let j = 1; j < 9; j++) expect(q[i * 9 + j] as number).toBeGreaterThan(q[i * 9 + j - 1] as number)
  })

  it('covers each level at that level when the model is right, for every noise', () => {
    for (const noise of ['gaussian', 'laplace', 'student-t', 'gumbel']) {
      const out = made(2, { noise, width: 1, bias: 0 })
      const levels = toFlat(extraOf(out, 'levels'))
      const coverage = toFlat(extraOf(out, 'coverage'))
      empirical(out).forEach((share, j) => {
        expect(coverage[j]).toBeCloseTo(levels[j] as number, 12)
        expect(Math.abs(share - (levels[j] as number))).toBeLessThan(0.012)
      })
      const predicted = toFlat(out.data.x)
      const truth = toFlat(extraOf(out, 'trueQuantiles'))
      for (const [i, v] of predicted.entries()) expect(v).toBeCloseTo(truth[i] as number, 10)
    }
  })

  it('has the coverage the truth states when the model is too narrow, too wide or shifted', () => {
    const cases = [{ width: 0.5 }, { width: 2 }, { width: 1, bias: 0.7 }, { width: 0.8, bias: -0.5, noise: 'laplace' }]
    for (const knobs of cases) {
      const out = made(3, knobs)
      const coverage = toFlat(extraOf(out, 'coverage'))
      for (const [j, share] of empirical(out).entries())
        expect(Math.abs(share - (coverage[j] as number))).toBeLessThan(0.012)
    }
  })

  it('is overconfident (the outer levels pulled in) when narrow and underconfident when wide', () => {
    const narrow = toFlat(extraOf(made(4, { width: 0.5 }), 'coverage'))
    const wide = toFlat(extraOf(made(4, { width: 2 }), 'coverage'))
    expect(narrow[0] as number).toBeGreaterThan(0.1)
    expect(narrow[8] as number).toBeLessThan(0.9)
    expect(wide[0] as number).toBeLessThan(0.1)
    expect(wide[8] as number).toBeGreaterThan(0.9)
  })

  it('has the central interval between the outer levels cover what the truth says, less than nominal when narrow', () => {
    const out = made(5, { width: 0.5 })
    const x = toFlat(out.data.x)
    const y = toFlat(out.data.y)
    const coverage = toFlat(extraOf(out, 'coverage'))
    let inside = 0
    for (let i = 0; i < y.length; i++) {
      const v = y[i] as number
      if (v > (x[i * 9] as number) && v < (x[i * 9 + 8] as number)) inside++
    }
    expect(Math.abs(inside / y.length - ((coverage[8] as number) - (coverage[0] as number)))).toBeLessThan(0.012)
    expect(inside / y.length).toBeLessThan(0.8)
  })

  it('gives the level to ask of the model so that its quantile covers a target', () => {
    const out = made(6, { width: 0.5, bias: 0.3 })
    const recalibrated = out.truth.extra?.['recalibrated'] as (t: number) => Value
    const quantileAt = out.truth.extra?.['quantileAt'] as (x: Value, level: number) => Value
    const covariate = out.truth.latents?.['covariate'] as Tensor
    for (const target of [0.1, 0.5, 0.9]) {
      const asked = toFlat(recalibrated(target))[0] as number
      const above = toFlat(mean(greater(out.data.y, quantileAt(covariate, asked)), 0))[0] as number
      expect(Math.abs(above - (1 - target))).toBeLessThan(0.012)
    }
    expect(toFlat(quantileAt(covariate, 0.5)).length).toBe(20000)
  })

  it('is the same for the same key and different for another', () => {
    expect(toFlat(made(7, { n: 30 }).data.x)).toEqual(toFlat(made(7, { n: 30 }).data.x))
    expect(toFlat(made(7, { n: 30 }).data.x)).not.toEqual(toFlat(made(8, { n: 30 }).data.x))
  })
})
