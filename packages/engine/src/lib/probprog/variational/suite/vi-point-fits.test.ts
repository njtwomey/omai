// The matrix cells of the point fits and of plain SGD that a gap of the suite was about (the Laplace and point-mass fits in the
// neck of a funnel), as the cells measure them: the run's own status, the verdict, and the reason the library
// gives.
import { describe, expect, it } from 'vitest'
import { type ViCell, viCell } from './vi-matrix.ts'
import { type ViSetting, viSettings } from './vi-settings.ts'
import { viTarget } from './vi-target-list.ts'

const setting = (name: string): ViSetting => {
  const s = viSettings('default').find((x) => x.name === name)
  if (s === undefined) throw new Error(`no setting ${name}`)
  return s
}

const cell = (target: string, name: string, change: Partial<ViSetting> = {}): ViCell =>
  viCell(viTarget(target), { ...setting(name), ...change })

describe('Laplace and MAP at the neck of a funnel', () => {
  it('end diverged with the reason, declared by the targets whose posterior is a centred hierarchy', () => {
    for (const target of ['eight-schools-centred', 'neal-funnel-centred', 'radon-counties']) {
      const c = cell(target, 'method:laplace')
      expect(c.status, target).toBe('diverged')
      expect(c.verdict, target).toBe('differs as declared')
      expect(c.reason, target).toMatch(/the library says: laplace: the posterior mode is degenerate/)
      expect(c.reason, target).toMatch(/non-centred parameterisation, or a sampler/)
      expect(c.meanError, target).toBeUndefined()
    }
  })

  it('end the point-mass guide diverged on the centred eight schools, declared', () => {
    const c = cell('eight-schools-centred', 'autoDelta/trace')
    expect(c.status).toBe('diverged')
    expect(c.verdict).toBe('differs as declared')
    expect(c.reason).toMatch(/no mode to find/)
  })

  it('leave the non-centred forms as they were: a Gaussian that agrees on the funnel, the joint mode declared on eight schools', () => {
    const funnel = cell('neal-funnel-non-centred', 'method:laplace')
    expect([funnel.verdict, funnel.status]).toEqual(['agrees', 'converged'])
    const schools = cell('eight-schools-non-centred', 'method:laplace')
    expect([schools.verdict, schools.status]).toEqual(['differs as declared', 'converged'])
    expect(schools.reason).toMatch(/joint density/)
  })

  it('give the fits that went wrong for lack of budget the budget they need: fifty coordinates and the volatility model', () => {
    for (const target of ['gaussian-50d-autoregressive', 'stochastic-volatility']) {
      const c = cell(target, 'method:laplace')
      expect([c.verdict, c.status], target).toEqual(['agrees', 'converged'])
      expect(c.sdRatioMin, target).toBeGreaterThan(0.5)
      // at 50 steps the optimiser was still climbing: the point estimate, which now says so
      const short = cell(target, 'method:laplace', { steps: 50 })
      expect([short.verdict, short.status], target).toEqual(['unconverged', 'stopped'])
    }
  })
})
