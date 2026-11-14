// The natural-gradient step with a Gaussian guide on models that are not conjugate to it (gap 3 of the audit): a step of size one
// is exact only on a conjugate model, and elsewhere used to grow the scales without bound (mean errors from 253 to 1e16
// reference standard deviations, status completed). The step is now a line search on the sampled ELBO, and a run that goes wrong
// ends diverged.
import { describe, expect, it } from 'vitest'
import { MODELS } from '../../../../testing/probprog.ts'
import { normal } from '../../../dists/index.ts'
import { key } from '../../../random/index.ts'
import { item, type Value } from '../../../tensor/index.ts'
import { runAlgorithm, session } from '../../../trace/index.ts'
import { conjugateInference } from '../../engines/conjugate.ts'
import { benchmarkModel } from '../../models/index.ts'
import { type Model, observe, plate, sample } from '../../primitives.ts'
import { agree, fromPosterior } from '../../validation/index.ts'
import { type ElboEstimator, traceElbo } from '../estimators/elbo.ts'
import { naturalGradientSviMethod } from '../methods/svi-natural-method.ts'
import { sviSignals } from './svi.ts'
import { gaussianNaturalGradientAlgorithm } from './svi-natural.ts'

const gammaPoisson = MODELS['gammaPoisson'] as Model

const fit = (model: Model, config: Record<string, unknown>, steps = 400) => {
  const method = naturalGradientSviMethod(model)
  const s = session(method, { steps, mode: 'eager', seed: 0, config: { numParticles: 8, forgetting: 0.6, ...config } })
  return { method, s }
}

describe('the natural step on a model that is not conjugate to a Gaussian guide', () => {
  it('lands on the gamma-Poisson posterior instead of growing the scales to 1e16', () => {
    const exact = conjugateInference(gammaPoisson, undefined)
    const { method, s } = fit(gammaPoisson, {})
    const post = method.posterior?.(s.state, s.config)
    const mean = item(post?.mean('rate') as Value)
    expect(Math.abs(mean / item(exact.mean('rate')) - 1)).toBeLessThan(0.1)
    expect(Number.isFinite(item(post?.variance('rate') as Value))).toBe(true)
    expect(s.status).toBe('completed')
  })

  it('is the line search that does it: with it off the same run diverges or is wrong', () => {
    const off = fit(gammaPoisson, { lineSearch: 0 })
    const post = off.method.posterior?.(off.s.state, off.s.config)
    const exact = conjugateInference(gammaPoisson, undefined)
    const mean = post?.status === 'failed' ? Number.NaN : item(post?.mean('rate') as Value)
    expect(off.s.status === 'diverged' || !(Math.abs(mean / item(exact.mean('rate')) - 1) < 0.1)).toBe(true)
  })

  // One test per model (each fit takes 1 to 2 s), against the references of quality 'fast'. The full ones (1.3, 2.0 and 3.1 s) give the same worst errors to 1e-6 reference sd
  // (0.00767, 1.99214 and 0.34987).
  it.each([
    ['gaussian-mixture-ordered', 0.5],
    ['poisson-regression', 3],
    ['radon', 1],
  ] as const)('fits %s to within %s reference standard deviations', (name, bound) => {
    const bm = benchmarkModel(name)
    const method = naturalGradientSviMethod(bm.program())
    const s = session(method, { steps: 400, mode: 'eager', seed: 0, config: { numParticles: 8, forgetting: 0.6 } })
    const post = method.posterior?.(s.state, s.config)
    const draws = fromPosterior('x', post as never, { key: key(100), numDraws: 2000 })
    const approx = { ...draws, draws: { ...draws.draws, ...(bm.summarise?.(draws.draws) ?? {}) } }
    const truth = bm.truth(undefined, 'fast')
    const quantities = Object.keys(truth.marginals).filter(
      (q) => (approx.draws as Record<string, unknown>)[q] !== undefined,
    )
    const table = agree([approx], {
      oracle: Object.fromEntries(quantities.map((q) => [q, truth.marginals[q] as never])),
      quantities,
      quantilePoints: 200,
    })
    const worst = Math.max(...table.rows.map((r) => Math.abs(r.meanError)))
    expect(worst, name).toBeLessThan(bound)
  })

  it('still reaches the exact posterior of a conjugate Gaussian model', () => {
    const conjugate: Model = () => {
      const m = sample('m', normal(0, 1))
      observe('y', normal(m, 1), 2)
    }
    const { method, s } = fit(conjugate, { numParticles: 16 }, 60)
    expect(Math.abs(item(method.posterior?.(s.state, s.config)?.mean('m') as Value) - 1)).toBeLessThan(0.1)
  })

  it('records the step sizes the line search chose, a refusal as rate zero, and counts the steps it cut', () => {
    const run = runAlgorithm(gaussianNaturalGradientAlgorithm(gammaPoisson, undefined, { forgetting: 0.6 }), {
      seed: 0,
      maxSteps: 60,
    })
    expect(run.state.cut).toBeGreaterThan(0)
    expect(run.state.rate).toBeGreaterThanOrEqual(0)
    expect(run.state.failure).toBeNull()
  })
})

describe('the natural-gradient run ends diverged and waits before it stops', () => {
  const toy: Model = () => {
    const m = sample('m', normal(0, 1))
    plate('n', 5, () => observe('y', normal(m, 0.5), [1.2, 0.8, 1.1, 0.9, 1.0]))
  }

  it('ends diverged, rolled back, when the estimator throws after the run has started', () => {
    const inner: ElboEstimator = traceElbo({ numParticles: 4 })
    let calls = 0
    const flaky: ElboEstimator = {
      name: 'flaky',
      init: () => inner.init(),
      estimate: (k, m, g, d, p, st) => {
        calls += 1
        if (calls >= 7) throw new Error('normal: scale must be positive (got 0)')
        return inner.estimate(k, m, g, d, p, st)
      },
    }
    const run = runAlgorithm(gaussianNaturalGradientAlgorithm(toy, undefined, { elbo: flaky }), {
      seed: 1,
      maxSteps: 50,
    })
    expect(run.status).toBe('diverged')
    expect(run.state.failure).toContain('scale must be positive')
    expect(run.state.params.tensors.every((v) => Number.isFinite(item(v)))).toBe(true)
  })

  it('does not stop before minSteps, and then stops converged', () => {
    const run = runAlgorithm(gaussianNaturalGradientAlgorithm(toy, undefined, { tol: 1e-2, forgetting: 0.7 }), {
      seed: 1,
      maxSteps: 1500,
    })
    expect(run.status).toBe('converged')
    expect(run.steps).toBeGreaterThanOrEqual(100)
  })

  it('reads its signals the way svi does: status, reason, whether it settled, the final smoothed ELBO', () => {
    const run = runAlgorithm(gaussianNaturalGradientAlgorithm(toy, undefined, { forgetting: 0.7 }), {
      seed: 1,
      maxSteps: 600,
    })
    const signals = sviSignals(run.state, run.status)
    expect(signals).toMatchObject({
      status: 'completed',
      reason: 'budget',
      settled: true,
      restarts: 0,
      start: 0,
      failure: null,
    })
    expect(Number.isFinite(signals.smoothedElbo)).toBe(true)
    const short = runAlgorithm(gaussianNaturalGradientAlgorithm(toy, undefined), { seed: 1, maxSteps: 20 })
    expect(sviSignals(short.state, short.status).status).toBe('stopped')
  })
})
