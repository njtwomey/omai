import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { arRegimes } from './ar-regimes.ts'

const made = (seed: number, knobs: Record<string, number> = {}) =>
  generate(arRegimes, { key: key(seed), knobs: { n: 20000, meanGap: 200, order: 2, ...knobs } })

const extra = (truth: { extra?: Readonly<Record<string, unknown>> }, name: string): Tensor =>
  (truth.extra ?? {})[name] as Tensor

describe('arRegimes', () => {
  it('has the shapes asked and every regime in a long series', () => {
    const { data, truth } = made(1)
    expect(data.x.shape).toEqual([20000, 1])
    expect(new Set(toFlat(data.y)).size).toBe(2)
    expect(toFlat(truth.clusters as Tensor)).toEqual(toFlat(data.y))
    expect(data.classes).toEqual(['regime0', 'regime1'])
  })

  it('makes every step from the ones before by the regime, coefficients, level and innovation of the truth', () => {
    const { data, truth } = made(2, { regimes: 3, order: 3, n: 3000, meanGap: 20 })
    const x = toFlat(data.x)
    const states = toFlat(data.y)
    const shocks = toFlat((truth.latents ?? {})['innovations'] as Tensor)
    const coefficients = toArray(extra(truth, 'coefficients')) as number[][]
    const levels = toFlat(extra(truth, 'levels'))
    for (let t = 3; t < x.length; t++) {
      const s = states[t] as number
      const phi = coefficients[s] as number[]
      const intercept = (levels[s] as number) * (1 - phi.reduce((a, b) => a + b, 0))
      const predicted = intercept + phi.reduce((a, c, i) => a + c * (x[t - 1 - i] as number), 0) + (shocks[t] as number)
      expect(x[t]).toBeCloseTo(predicted, 9)
    }
  })

  it('has coefficients that least squares recovers inside each regime', () => {
    const { data, truth } = made(3, { n: 60000, meanGap: 300, noise: 1, minRatio: 1, minJump: 0.5 })
    const x = toFlat(data.x)
    const states = toFlat(data.y)
    const coefficients = toArray(extra(truth, 'coefficients')) as number[][]
    const levels = toFlat(extra(truth, 'levels'))
    for (let r = 0; r < 2; r++) {
      // Rows whose two lags are in the same regime, regressed on the centred lags, give the coefficients.
      let a11 = 0
      let a12 = 0
      let a22 = 0
      let b1 = 0
      let b2 = 0
      for (let t = 2; t < x.length; t++) {
        if (states[t] !== r || states[t - 1] !== r || states[t - 2] !== r) continue
        const [y, l1, l2] = [
          (x[t] as number) - (levels[r] as number),
          (x[t - 1] as number) - (levels[r] as number),
          (x[t - 2] as number) - (levels[r] as number),
        ]
        a11 += l1 * l1
        a12 += l1 * l2
        a22 += l2 * l2
        b1 += l1 * y
        b2 += l2 * y
      }
      const det = a11 * a22 - a12 * a12
      expect((b1 * a22 - b2 * a12) / det).toBeCloseTo((coefficients[r] as number[])[0] as number, 1)
      expect((a11 * b2 - a12 * b1) / det).toBeCloseTo((coefficients[r] as number[])[1] as number, 1)
    }
  })

  it('stays about meanGap steps in a regime and lists the changepoints', () => {
    const { data, truth } = made(4, { n: 100000, meanGap: 50 })
    const states = toFlat(data.y)
    const changes = truth.changepoints ?? []
    expect(changes.length).toBe(states.filter((s, t) => t > 0 && s !== states[t - 1]).length)
    expect(100000 / (changes.length + 1)).toBeGreaterThan(45)
    expect(100000 / (changes.length + 1)).toBeLessThan(55)
    const transition = toArray(extra(truth, 'transition')) as number[][]
    expect(transition[0]?.[0]).toBeCloseTo(1 - 1 / 50, 12)
    expect(transition[0]?.[1]).toBeCloseTo(1 / 50, 12)
  })

  it('keeps the levels minJump noises apart and the scales a factor minRatio apart', () => {
    for (let seed = 0; seed < 12; seed++) {
      const { truth } = made(10 + seed, { n: 50, regimes: 4, minJump: 3, minRatio: 2.5, noise: 0.7 })
      const levels = toFlat(extra(truth, 'levels')).sort((a, b) => a - b)
      const scales = toFlat(extra(truth, 'scales')).sort((a, b) => a - b)
      for (let i = 1; i < 4; i++) {
        expect((levels[i] as number) - (levels[i - 1] as number)).toBeGreaterThanOrEqual(3 * 0.7 - 1e-9)
        expect((scales[i] as number) / (scales[i - 1] as number)).toBeGreaterThanOrEqual(2.5 - 1e-9)
      }
      expect(scales[0]).toBeCloseTo(0.7, 12)
    }
  })

  it('has regimes that are stationary: the series does not run away', () => {
    const { data } = made(5, { n: 100000, order: 4, regimes: 4, minJump: 0, minRatio: 1 })
    expect(Math.max(...toFlat(data.x).map(Math.abs))).toBeLessThan(200)
  })

  it('is the same for the same key', () => {
    expect(toFlat(made(6).data.x)).toEqual(toFlat(made(6).data.x))
    expect(toFlat(made(7).data.x)).not.toEqual(toFlat(made(6).data.x))
  })
})
