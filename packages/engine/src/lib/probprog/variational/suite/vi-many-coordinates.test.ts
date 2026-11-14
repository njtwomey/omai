// The cells of the targets with thirty and fifty coordinates that two gaps of the suite were about (Pathfinder's history, the budget
// of the plain estimators), as the cells measure them.
import { describe, expect, it } from 'vitest'
import { type ViCell, viCell } from './vi-matrix.ts'
import { type ViSetting, viSettings } from './vi-settings.ts'
import { viTarget } from './vi-target-list.ts'

const setting = (name: string): ViSetting => {
  const s = viSettings('default').find((x) => x.name === name)
  if (s === undefined) throw new Error(`no setting ${name}`)
  return s
}

/** The cell of a target as the suite declares it, or at the plain budget of 1. */
const cell = (target: string, name: string, plain = false): ViCell => {
  const t = viTarget(target)
  return viCell(plain ? { ...t, budget: 1 } : t, setting(name))
}

describe('Pathfinder on many coordinates', () => {
  it('agrees on the fifty-dimensional Gaussian with the history that holds the coordinates', () => {
    const c = cell('gaussian-50d-autoregressive', 'method:pathfinder')
    expect(c.verdict).toBe('agrees')
    expect(c.sdRatioMin).toBeGreaterThan(0.5)
  })
})

describe('the budget of the plain estimators on thirty coordinates', () => {
  it('is declared from the measurement: three times the steps for the logistic regression, twice for the volatility model, none for the Gaussian', () => {
    expect(viTarget('logistic-thirty-features').budget).toBe(3)
    expect(viTarget('stochastic-volatility').budget).toBe(2)
    expect(viTarget('gaussian-50d-autoregressive').budget).toBeUndefined()
  })

  it('settles the defaults of svi() on the logistic regression, which stopped short at the plain budget', () => {
    const plain = cell('logistic-thirty-features', 'default', true)
    expect(plain.verdict).toBe('unconverged')
    expect(plain.steps).toBe(400)
    const scaled = cell('logistic-thirty-features', 'default')
    expect([scaled.verdict, scaled.steps]).toEqual(['agrees', 1200])
  })

  // 8 s alone, 14 s under load: the claim is the contrast of two budgets, 400 steps that end wrong and 800 that agree, so it is two
  // autodiff fits of the 30-step volatility model at those lengths (2.8 s and 5.1 s) that cannot be made smaller without changing the
  // budgets it is about; the cost is the per-step tensor work of a reverse-mode gradient (the tape sort and the backward sweep are
  // 10% of it, with no waste found).
  it('gives the low-rank guide the steps it needs on the volatility model', { timeout: 60_000 }, () => {
    expect(cell('stochastic-volatility', 'autoLowRankMultivariateNormal/trace', true).verdict).toBe('wrong')
    const scaled = cell('stochastic-volatility', 'autoLowRankMultivariateNormal/trace')
    expect([scaled.verdict, scaled.steps]).toEqual(['agrees', 800])
  })
})
