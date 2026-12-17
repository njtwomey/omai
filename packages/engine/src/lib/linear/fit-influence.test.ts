/** When a linear fit reports its rows' residuals, leverage and influence, and when it has none to report. */

import { describe, expect, it } from 'vitest'
import { arange, cos, mul, sin, stack, type Tensor, toFlat } from '../tensor/index.ts'
import { exportRun, parseRun, readChannel } from '../trace/index.ts'
import { GLM_FIT } from './channels.ts'
import { linearModel } from './model.ts'
import { negativeBinomialRegression } from './negative-binomial.ts'

const i = arange(30)
const x = stack([sin(mul(i, 1.3)), cos(mul(i, 0.7))], 1)
const y = Float64Array.from(toFlat(i), (v) => Math.round(2 + Math.sin(v * 1.3) + (v % 3)))
const all = { 'fit/residuals': true, 'fit/leverage': true, 'fit/influence': true } as const

/** The numbers of a channel that holds a tensor, and none of one that holds null. */
const values = (t: Tensor | null | undefined): number[] => (t ? toFlat(t) : [])
const total = (t: Tensor | null | undefined): number => values(t).reduce((a, b) => a + b, 0)

describe('the diagnostics of a linear fit', () => {
  it('reports residuals that add to zero and leverages that add to the number of coefficients', () => {
    const { observed } = linearModel().withObservables({ fit: all }).fit({ x, y })
    expect(total(observed['fit/residuals'])).toBeCloseTo(0, 10)
    expect(total(observed['fit/leverage'])).toBeCloseTo(3, 10)
    expect(values(observed['fit/influence']?.studentised)).toHaveLength(30)
  })

  it.each([
    ['a penalty', { alpha: 0.1 }],
    ['a sign constraint', { positive: true }],
    ['a feature left out', { penaltyFactor: [1, Number.POSITIVE_INFINITY] }],
  ])('keeps the residuals and reports no leverage under %s', (_name, hyper) => {
    const { observed } = linearModel(hyper).withObservables({ fit: all }).fit({ x, y })
    expect(values(observed['fit/residuals'])).toHaveLength(30)
    expect(observed['fit/leverage']).toBeNull()
    expect(observed['fit/influence']).toBeNull()
  })

  it('reports them for a negative binomial fit', () => {
    const { observed } = negativeBinomialRegression({ alpha: 0.5 }).withObservables({ fit: all }).fit({ x, y })
    expect(total(observed['fit/leverage'])).toBeCloseTo(3, 8)
  })

  it('marks a row that alone decides a coefficient, and keeps that through a saved tape', () => {
    const alone = [[1], [0], [0], [0]]
    const { observed, run } = linearModel()
      .withObservables({ fit: all })
      .fit({ x: alone, y: [5, 1, 2, 3] })
    expect(values(observed['fit/leverage'])[0]).toBeCloseTo(1, 12)
    expect(Number.isFinite(values(observed['fit/influence']?.cooksDistance)[0])).toBe(false)
    const saved = parseRun(exportRun(run))
    for (const name of ['fit/residuals', 'fit/leverage', 'fit/influence'] as const)
      expect(readChannel(saved, GLM_FIT, name), name).toEqual(observed[name])
  })
})
