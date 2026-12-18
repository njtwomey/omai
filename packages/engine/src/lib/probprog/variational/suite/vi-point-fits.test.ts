// The matrix cells of the point fits and of plain SGD that two gaps of the suite were about (the Laplace and point-mass fits in the
// neck of a funnel, SGD at a fixed rate), as the cells measure them: the run's own status, the verdict, and the reason the library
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
    for (const target of ['eight-schools-centred', 'neal-funnel-centred']) {
      const c = cell(target, 'method:laplace')
      expect(c.status, target).toBe('diverged')
      expect(c.verdict, target).toBe('differs as declared')
      expect(c.reason, target).toMatch(/the library says: laplace: the posterior mode is degenerate/)
      expect(c.reason, target).toMatch(/non-centred parameterisation, or a sampler/)
      expect(c.meanError, target).toBeUndefined()
    }
  })

  it('end with no mean either on radon-counties, deep in the funnel neck: flagged diverged or failed, depending on the last bits', () => {
    const c = cell('radon-counties', 'method:laplace')
    expect(['diverged', 'failed']).toContain(c.status)
    // either way no quantity was compared with the reference, and the cell does not call it a success: flagged diverged and
    // declared, or failed with no quantities to compare
    expect(['differs as declared', 'diverged']).toContain(c.verdict)
    expect(c.quantities).toBe(0)
  })

  it('end the point-mass guide diverged on the centred eight schools, declared', () => {
    const c = cell('eight-schools-centred', 'autoDelta/trace')
    expect(c.status).toBe('diverged')
    expect(c.verdict).toBe('differs as declared')
    expect(c.reason).toMatch(/no mode to find/)
  })

  // 6.7 s the first time: this is the first test of the file to read the reference of the eight schools (a 61 by 61 grid and a
  // 300-point table of normal CDFs over its 3 721 cells for each of the 8 schools), which the centred and non-centred targets share and
  // every later cell reads from the cache. The cells that the library flags as diverged (the test above) no longer make it, and the
  // reference is needed here: the verdict is the comparison with it.
  it('leave the non-centred forms as they were: a Gaussian that agrees on the funnel, the joint mode declared on eight schools', {
    timeout: 30_000,
  }, () => {
    const funnel = cell('neal-funnel-non-centred', 'method:laplace')
    expect([funnel.verdict, funnel.status]).toEqual(['agrees', 'converged'])
    const schools = cell('eight-schools-non-centred', 'method:laplace')
    // Since D1 the initial-parameter search starts elsewhere: the run reaches the same mode (the mean error agrees to eight
    // digits) but its line search stalls at a gradient of 3.8e-8, short of Laplace's gradTol of 1e-10 relative to the start,
    // so it ends `completed` (pass-1 review, finding F18: that tolerance is tighter than a line search resolves here).
    expect([schools.verdict, schools.status]).toEqual(['differs as declared', 'completed'])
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

describe('plain SGD at a fixed rate', () => {
  it('is flagged diverged within a few steps where the gradient is large, and declared', () => {
    for (const target of ['poisson-regression', 'bayesian-neural-network']) {
      const c = cell(target, 'autoNormal/trace@sgd')
      expect([c.verdict, c.status], target).toEqual(['differs as declared', 'diverged'])
      expect(c.steps, target).toBeLessThan(10)
      expect(c.reason, target).toMatch(/no step size of its own/)
    }
  })

  it('is slow where the problem is stiff, and declared with the size of the miss', () => {
    const c = cell('gaussian-mixture-ordered', 'autoNormal/trace@sgd')
    expect(c.verdict).toBe('differs as declared')
    expect(c.meanError).toBeGreaterThan(1.5)
    // the adaptive optimiser at the same rate needs no such tuning
    expect(cell('gaussian-mixture-ordered', 'autoNormal/trace').verdict).toBe('agrees')
  })
})
