import { describe, expect, it } from 'vitest'
import { normal } from '../../../dists/index.ts'
import { item, tensor } from '../../../tensor/index.ts'
import { session } from '../../../trace/index.ts'
import { observe, sample } from '../../primitives.ts'
import { stlSpec } from './svi-extra-methods.ts'
import { mixtureSviMethod } from './svi-guide-methods.ts'
import { sviMethod } from './svi-method.ts'
import { naturalGradientSviMethod } from './svi-natural-method.ts'
import { variationalMethod } from './variational-method.ts'
import { boundOf, diagnoseFit, failedPosterior, fitStatus } from './variational-posterior.ts'

// m ~ N(0, 1), y = 2 | m ~ N(m, 1): the posterior is N(1, 1/2) and log p(y) = log N(2; 0, 2).
const model = (): void => {
  const m = sample('m', normal(0, 1))
  observe('y', normal(m, 1), 2)
}
const LOG_EVIDENCE = -0.5 * Math.log(4 * Math.PI) - 1
const fit = (config: Record<string, unknown>, steps = 1200) => {
  const method = sviMethod(model)
  const s = session(method, { steps, mode: 'eager', config: { learningRate: 0.05, ...config } })
  return { method, s }
}

describe('fitStatus', () => {
  const ok = { params: { a: tensor(0) }, elbo: -1, smoothed: -1, previous: -1.5 }

  it('maps the state: a finite run is completed, a non-finite bound or parameter is diverged', () => {
    expect(fitStatus(ok).status).toBe('completed')
    expect(fitStatus({ ...ok, elbo: Number.NEGATIVE_INFINITY }).status).toBe('diverged')
    expect(fitStatus({ ...ok, params: { a: tensor(Number.NaN) } }).status).toBe('diverged')
    expect(fitStatus({ ...ok, elbo: Number.NaN, smoothed: Number.NaN }).reason).toMatch(/no step/)
  })

  it('says converged exactly when the smoothed bound moved by less than the tolerance', () => {
    expect(fitStatus({ ...ok, smoothed: -1.0001, previous: -1 }, 1e-3).status).toBe('converged')
    expect(fitStatus({ ...ok, smoothed: -1.1, previous: -1 }, 1e-3).status).toBe('completed')
    expect(fitStatus({ ...ok, smoothed: -1, previous: -1 }, 0).status).toBe('completed')
  })

  it('takes the driver’s own verdict and reason where it gives one', () => {
    expect(fitStatus({ ...ok, status: 'budget' }).status).toBe('completed')
    expect(fitStatus({ ...ok, status: 'diverged', reason: 'the gradient exploded' })).toEqual({
      status: 'diverged',
      reason: 'the gradient exploded',
    })
    expect(fitStatus({ ...ok, status: 'stopped' }).status).toBe('stopped')
    expect(fitStatus({ ...ok, status: 'converged' }).status).toBe('converged')
  })
})

describe('boundOf', () => {
  it('reads the registry: a point mass has no bound, the mixture guide (since wave 2b) and the estimators have theirs', () => {
    expect(boundOf('autoNormal', 'traceElbo', {})).toBe('lower')
    expect(boundOf('autoDelta', 'traceElbo', {})).toBe('none')
    expect(boundOf('autoMixtureNormal', 'traceEnumElbo', {})).toBe('lower')
    expect(boundOf('autoNormal', 'stlElbo', {})).toBe('surrogate')
    expect(boundOf('autoNormal', 'renyiElbo', { alpha: -1 })).toBe('none')
    expect(boundOf('autoNormal', 'cuboElbo', {})).toBe('upper')
    expect(boundOf('custom', 'traceElbo', {})).toBe('lower')
    expect(boundOf('autoNormal', 'unknownElbo', {})).toBe('none')
  })
})

describe('the posterior of a variational method', () => {
  it('says what happened: status, reason, the averaged bound and the evidence it is a bound on, without the importance checks', () => {
    const { method, s } = fit({})
    const post = method.posterior?.(s.state, s.config) ?? failedPosterior('svi', 'none')
    expect(post.status).toBe('completed')
    expect(post.diagnostics['statusReason']).toMatch(/step budget/)
    expect(post.diagnostics['bound']).toBe('lower')
    const final = post.diagnostics['finalElbo'] as number
    expect(Math.abs(final - LOG_EVIDENCE)).toBeLessThan(0.1)
    expect(post.logEvidence?.value).toBe(final)
    expect(post.logEvidence?.method).toMatch(/lower bound/)
    expect(post.diagnostics['fit']).toBeUndefined()
    // The fields of the old posterior are what they were.
    expect(typeof post.diagnostics['elbo']).toBe('number')
    expect(post.diagnostics['guide']).toBe('autoNormal')
  })

  it('has no logEvidence for a guide whose number is not a bound, and says so', () => {
    const { method, s } = fit({ guide: 'autoDelta' }, 200)
    const post = method.posterior?.(s.state, s.config) ?? failedPosterior('svi', 'none')
    expect(post.diagnostics['bound']).toBe('none')
    expect(post.logEvidence).toBeUndefined()
  })

  it('says diverged for a state whose bound is not finite', () => {
    const { method, s } = fit({}, 20)
    const post = method.posterior?.({ ...s.state, elbo: Number.NEGATIVE_INFINITY }, s.config)
    expect(post?.status).toBe('diverged')
    expect(post?.diagnostics['statusReason']).toMatch(/not finite/)
  })

  it('says converged when the tolerance is met', () => {
    const { method, s } = fit({ tol: 1e-2 }, 3000)
    const post = method.posterior?.(s.state, s.config)
    expect(s.status).toBe('converged')
    expect(post?.status).toBe('converged')
  })

  it('computes the importance checks with the diagnose knob, and sets logEvidence to the importance-weighted estimate', () => {
    const { method, s } = fit({ diagnose: true, diagnoseDraws: 500 })
    const post = method.posterior?.(s.state, s.config) ?? failedPosterior('svi', 'none')
    const check = post.diagnostics['fit'] as Record<string, unknown>
    expect(check['khatLevel']).toBe('good')
    expect(check['flagged']).toBe(false)
    expect(check['verdict']).toMatch(/matches the posterior well/)
    expect(Math.abs((post.logEvidence?.value ?? 0) - LOG_EVIDENCE)).toBeLessThan(0.02)
    expect(post.logEvidence?.method).toMatch(/importance-weighted/)
    // The posterior still reads as a posterior.
    expect(Math.abs(item(post.mean('m')) - 1)).toBeLessThan(0.1)
    expect(post.status).toBe('completed')
  })

  it('computes the same checks on request, and the posterior without the knob is unchanged by it', () => {
    const { method, s } = fit({})
    const plain = method.posterior?.(s.state, s.config) ?? failedPosterior('svi', 'none')
    const knob = fit({ diagnose: true, diagnoseDraws: 300 })
    const viaKnob = knob.method.posterior?.(knob.s.state, knob.s.config) ?? failedPosterior('svi', 'none')
    const asked = diagnoseFit(plain, { draws: 300 })
    expect(asked.diagnostics['fit']).toEqual(viaKnob.diagnostics['fit'])
    expect(plain.diagnostics['fit']).toBeUndefined()
    expect(diagnoseFit(asked, { draws: 300 }).diagnostics['fit']).toEqual(asked.diagnostics['fit'])
  })

  it('flags a guide that is too narrow for its posterior (a fit stopped far from the optimum)', () => {
    const { method, s } = fit({ diagnose: true, diagnoseDraws: 600 }, 1)
    const post = method.posterior?.(s.state, s.config) ?? failedPosterior('svi', 'none')
    const check = post.diagnostics['fit'] as Record<string, unknown>
    expect(check['flagged']).toBe(true)
    expect(check['verdict']).toMatch(/not a reliable approximation/)
    expect(post.logEvidence?.method).toMatch(/importance-weighted/)
  })

  it('is on every kind built from the shared factory and on the natural-gradient method', () => {
    const stl = variationalMethod(model, stlSpec)
    const a = session(stl, {
      steps: 600,
      mode: 'eager',
      config: { learningRate: 0.05, diagnose: true, diagnoseDraws: 200 },
    })
    expect(stl.posterior?.(a.state, a.config).diagnostics['bound']).toBe('surrogate')
    expect(stl.posterior?.(a.state, a.config).logEvidence?.method).toMatch(/importance-weighted/)
    const nat = naturalGradientSviMethod(model)
    const b = session(nat, {
      steps: 60,
      mode: 'eager',
      config: { numParticles: 16, diagnose: true, diagnoseDraws: 200 },
    })
    const post = nat.posterior?.(b.state, b.config) ?? failedPosterior('svi', 'none')
    expect((post.diagnostics['fit'] as Record<string, unknown>)['khatLevel']).toBeDefined()
    // Sixty steps are too few for the driver to call the ELBO settled (it needs four windows of estimates): the budget ran out
    // before it could be called converged, which is `stopped` (gap 6, wave 2c).
    expect(post.status).toBe('stopped')
    expect(post.diagnostics['statusReason']).toMatch(/before the ELBO had stopped rising/)
  })

  it('finds the bound of the mixture guide valid, as the audit did not (gap 1, fixed in wave 2b), by comparing it with the importance-weighted evidence', () => {
    const method = mixtureSviMethod(model)
    const s = session(method, {
      steps: 1500,
      mode: 'eager',
      config: { learningRate: 0.05, numParticles: 4, diagnose: true, diagnoseDraws: 2000 },
    })
    const post = method.posterior?.(s.state, s.config) ?? failedPosterior('svi', 'none')
    const check = post.diagnostics['fit'] as Record<string, unknown>
    expect(post.diagnostics['bound']).toBe('lower')
    expect(Math.abs((post.logEvidence?.value ?? 0) - LOG_EVIDENCE)).toBeLessThan(0.1)
    expect(check['boundViolated']).toBe(false)
    expect(check['verdict']).not.toMatch(/not a lower bound/)
  })

  it('does not call a valid bound a violation', () => {
    const { method, s } = fit({ diagnose: true, diagnoseDraws: 1000 })
    const check = (method.posterior?.(s.state, s.config) ?? failedPosterior('svi', 'none')).diagnostics[
      'fit'
    ] as Record<string, unknown>
    expect(check['boundViolated']).toBe(false)
  })

  it('refuses a posterior that no variational method built', () => {
    expect(() => diagnoseFit(failedPosterior('svi', 'x'))).toThrow(/not built by a variational method/)
  })
})
