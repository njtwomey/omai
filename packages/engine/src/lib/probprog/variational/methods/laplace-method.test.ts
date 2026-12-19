// The Laplace method at a mode that is not a point of the posterior: the log density of a centred hierarchy is unbounded as its
// scale goes to 0, so MAP and Laplace are ill-posed there. The run ends `diverged` with the reason and the point it reached,
// instead of a normal of covariance 1e-30 under a status that says it went well; the non-centred forms are unaffected.
import { describe, expect, it } from 'vitest'
import { normal } from '../../../dists/index.ts'
import { key } from '../../../random/index.ts'
import { defaults } from '../../../space/index.ts'
import { toFlat } from '../../../tensor/index.ts'
import { type Config, decodeState, encodeState, recorder, runAlgorithm, session } from '../../../trace/index.ts'
import { potentialEnergy } from '../../density.ts'
import { funnelCentred, funnelNonCentred } from '../../models/geometry.ts'
import { eightSchoolsCentred, eightSchoolsNonCentred } from '../../models/schools.ts'
import { observe, sample } from '../../primitives.ts'
import { degeneratePosterior, degenerateReason, diagnoseMode, laplaceAt } from '../engines/laplace.ts'
import { laplaceMethod } from './laplace-method.ts'

const STEPS = 1002

const run = (model: Parameters<typeof laplaceMethod>[0], steps = STEPS, seed = 0) => {
  const method = laplaceMethod(model)
  const s = session(method, { config: {}, steps, mode: 'eager', seed })
  return { method, s, posterior: method.posterior?.(s.state, s.config) }
}

describe('the reason of a run that ends converged above the gradient tolerance', () => {
  // A posterior this sharp has a gradient that rounding keeps above the default tolerance of 1e-10, and no step lowers
  // the objective any further.
  const data = Array.from({ length: 2000 }, (_, i) => 3 + 0.001 * Math.sin(i))
  const sharp = () => {
    const mu = sample('mu', normal(0, 10))
    observe('y', normal(mu, 0.001), data)
  }

  it('says that no step lowers the objective, not that the gradient test was met', () => {
    const method = laplaceMethod(sharp)
    const rec = recorder()
    const run = runAlgorithm(method.make(defaults(method.config) as Config, key(0)), {
      maxSteps: STEPS,
      seed: 0,
      tracer: rec,
    })
    expect(run.status).toBe('converged')
    const end = rec.run().events.find((e) => e.type === 'end')
    expect(end?.type === 'end' && end.reason).toMatch(/^no step lowers the objective any further/)
  })
})

describe('the Laplace method at a degenerate mode', () => {
  it('ends diverged on the centred eight schools, with the reason, the mode and no draws', () => {
    const { s, posterior } = run(eightSchoolsCentred.methodModel())
    expect(s.status).toBe('diverged')
    expect(posterior?.status).toBe('diverged')
    const d = posterior?.diagnostics ?? {}
    expect(String(d['reason'])).toMatch(/mode is degenerate/)
    expect(String(d['reason'])).toMatch(/log density increases without bound/)
    expect(String(d['reason'])).toMatch(/non-centred parameterisation, or a sampler/)
    expect(d['degenerateMode']).toBe(true)
    expect(String(d['boundary'])).toMatch(/tau \(unconstrained -1[34]\./)
    // the point it reached is still there to read
    expect((d['mode'] as ArrayLike<number>).length).toBe(10)
    expect(posterior?.sites).toEqual([])
    expect(() => posterior?.sample(key(0), 3)).toThrow()
  })

  it("ends diverged at the neck of Neal's funnel, where the curvature is singular and no coordinate is on a boundary", () => {
    const { s, posterior } = run(funnelCentred.methodModel())
    expect(s.status).toBe('diverged')
    expect(String(posterior?.diagnostics['reason'])).toMatch(/ill-conditioned/)
    expect(posterior?.diagnostics['boundary']).toEqual([])
  })

  it('leaves the non-centred forms as they were: converged, a Gaussian with the right spread', () => {
    // Seeds 0 and 1: from seed 0's start on the non-centred eight schools the line search stalls at the mode (log density
    // -40.0565 as seed 1's, gradient 3.8e-8, above the tolerance 1e-10); a Newton step from there would gain less than
    // the rounding of the log density, so the run is the mode to double precision and ends converged with that reason.
    for (const [model, seed] of [
      [eightSchoolsNonCentred, 0],
      [eightSchoolsNonCentred, 1],
      [funnelNonCentred, 1],
    ] as const) {
      const { s, posterior } = run(model.methodModel(), STEPS, seed)
      expect(s.status).toBe('converged')
      expect(posterior?.status).toBe('converged')
      expect(posterior?.diagnostics['degenerateMode']).toBe(false)
      expect(Object.keys(posterior?.sample(key(0), 5) ?? {}).length).toBeGreaterThan(0)
    }
    // the funnel's log-scale v is N(0, 9): the Laplace fit of the non-centred form is exact for it
    const post = run(funnelNonCentred.methodModel()).posterior
    const variance = toFlat(post?.variance('v') as never)[0] as number
    expect(variance).toBeCloseTo(9, 3)
  })

  it('serialises the verdict: a degenerate state read back is still degenerate', () => {
    const { method, s } = run(eightSchoolsCentred.methodModel())
    const algorithm = method.make(s.config, key(0))
    const back = decodeState(algorithm, encodeState(algorithm, s.state) as never)
    expect(back?.degenerate).toBe(true)
    expect(algorithm.done?.(back as never, 0)).toBe('diverged')
  })

  it('reports a run that the step budget ended before the Hessian as a partial point estimate, not as a fit', () => {
    // the non-centred eight schools needs 32 steps: at 4 the optimiser is still climbing
    const { s, posterior } = run(eightSchoolsNonCentred.methodModel(), 4)
    expect(s.status).toBe('completed')
    expect(posterior?.status).toBe('stopped')
    expect(posterior?.diagnostics['partial']).toBe(true)
  })
})

describe('the degenerate posterior of a fit', () => {
  it('carries the status, the reason and the mode, with no sites and no covariance', () => {
    const um = potentialEnergy(() => {
      const m = sample('m', normal(0, 1))
      observe('y', normal(m, 1), 2)
    }, undefined)
    const fit = laplaceAt(um, [1], { logDensity: -1.5, gradNorm: 0, iterations: 7, converged: false })
    const diagnosis = { ...diagnoseMode(um, fit), degenerate: true, messages: ['a spike'] }
    const posterior = degeneratePosterior(fit, diagnosis)
    expect(posterior.status).toBe('diverged')
    expect(posterior.sites).toEqual([])
    expect(posterior.diagnostics['reason']).toBe(degenerateReason(diagnosis))
    expect(String(posterior.diagnostics['reason'])).toMatch(/a spike/)
    expect(posterior.diagnostics['iterations']).toBe(7)
    expect(posterior.diagnostics['mode']).toEqual([1])
    expect(degenerateReason({ ...diagnosis, degenerate: false })).toBe('')
  })
})
