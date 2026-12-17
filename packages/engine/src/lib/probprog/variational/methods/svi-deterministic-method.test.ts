// Deterministic ADVI as a method: it finds the Gaussian optimum of a Gaussian target exactly (with matched draws), logs the tape it
// declares (the objective, the standard error, the fresh-draw ELBO and the bias at the end), corrects the covariance on request, says what
// its number is, and meets the acceptance criteria of a method.
import { describe, expect, it } from 'vitest'
import { expectCancelAndContinue, expectResumeEqual, expectSnapshotCadence } from '../../../../testing/methods.ts'
import { bernoulli, multivariateNormal, normal } from '../../../dists/index.ts'
import { key } from '../../../random/index.ts'
import { defaults } from '../../../space/index.ts'
import { item, mul, tensor, toFlat } from '../../../tensor/index.ts'
import { type Config, Log, recorder, runAlgorithm, session } from '../../../trace/index.ts'
import { analyse } from '../../analysis.ts'
import type { ModelAnalysis } from '../../inference/_support.ts'
import type { InferenceMethod } from '../../inference/method.ts'
import { methodKinds } from '../../inference/models.ts'
import { type Model, observe, sample } from '../../primitives.ts'
import { deterministicSviMethod } from './svi-deterministic-method.ts'
import { variationalKinds } from './svi-kinds.ts'

// A posterior this sharp has a gradient that rounding keeps above the default tolerance of 1e-8, and no step lowers the
// objective any further.
const SHARP = Array.from({ length: 2000 }, (_, i) => 3 + 0.001 * Math.sin(i))
const sharp: Model = () => {
  const mu = sample('mu', normal(0, 10))
  observe('y', normal(mu, 0.001), SHARP)
}
const RHO = 0.9
const correlated: Model = () => {
  sample(
    'x',
    multivariateNormal(tensor([0, 0]), {
      covariance: tensor([
        [1, RHO],
        [RHO, 1],
      ]),
    }),
  )
}
const conjugate: Model = () => {
  const m = sample('m', normal(0, 1))
  observe('y', normal(m, 1), 2)
}
type Any = InferenceMethod<unknown, Config, string, ModelAnalysis>

const run = (model: Model, config: Partial<Config>, steps = 400) => {
  const method = deterministicSviMethod(model)
  const s = session(method, { config: config as Config, steps, mode: 'eager', seed: 1 })
  const post = method.posterior?.(s.state, s.config)
  if (post === undefined) throw new Error('no posterior')
  return { s, post, method }
}

describe('the method', () => {
  it('finds the posterior of a conjugate normal to rounding, with matched draws, and ends converged', () => {
    const { s, post } = run(conjugate, { draws: 30, matchMoments: 'yes', gradTol: 1e-11 })
    expect(s.status).toBe('converged')
    expect(item(post.mean('m'))).toBeCloseTo(1, 8)
    expect(Math.sqrt(item(post.variance('m')))).toBeCloseTo(Math.SQRT1_2, 8)
    expect(post.status).toBe('converged')
  })

  it('has the mean-field sd sqrt(1 - rho^2) on a correlated Gaussian and the exact covariance after the linear-response correction', () => {
    const plain = run(correlated, { draws: 30, matchMoments: 'yes', gradTol: 1e-11 })
    expect(Math.sqrt(toFlat(plain.post.variance('x') as never)[0] as number)).toBeCloseTo(Math.sqrt(1 - RHO * RHO), 6)
    const corrected = run(correlated, { draws: 30, matchMoments: 'yes', gradTol: 1e-11, linearResponse: 'yes' })
    expect(toFlat(corrected.post.variance('x') as never).every((v) => Math.abs(v - 1) < 1e-6)).toBe(true)
    expect(corrected.post.diagnostics['covariance']).toBe('linear response')
  })

  it('takes the full-rank guide from the registry and recovers the covariance', () => {
    const { post } = run(correlated, {
      guide: 'autoMultivariateNormal',
      draws: 30,
      matchMoments: 'yes',
      gradTol: 1e-11,
    })
    expect(toFlat(post.variance('x') as never).every((v) => Math.abs(v - 1) < 1e-6)).toBe(true)
  })

  it('puts the objective, the gradient norm, the standard error, the fresh-draw ELBO and the bias on the tape', () => {
    const s = session(deterministicSviMethod(conjugate), {
      config: { draws: 10, linearResponse: 'yes' } as Config,
      steps: 400,
      mode: 'eager',
      logs: { 'svi/elbo': Log(), 'svi/gradNorm': Log(), 'dadvi/*': Log() },
    })
    const names = new Set(s.run().events.flatMap((e) => (e.type === 'metric' ? [e.name] : [])))
    for (const p of [
      'svi/elbo',
      'svi/gradNorm',
      'dadvi/iteration',
      'dadvi/standardError',
      'dadvi/freshElbo',
      'dadvi/bias',
      'dadvi/linearResponse',
    ])
      expect(names.has(p), p).toBe(true)
  })

  it('says that its number is the sample-average ELBO of the fixed draws and not a bound', () => {
    const s = session(deterministicSviMethod(conjugate), { steps: 1, mode: 'eager' })
    const text = s.contract['svi/elbo']?.description ?? ''
    expect(text).toMatch(/not a bound/)
    expect(text).toMatch(/fixed draws/)
  })
})

describe('the kind', () => {
  it('is in the table of method kinds, and reads the Gaussian guides of the registry', () => {
    expect(typeof (methodKinds as Record<string, unknown>)['svi-deterministic']).toBe('function')
    expect(variationalKinds['svi-deterministic']).toEqual({
      guides: ['autoNormal', 'autoMultivariateNormal'],
      estimators: [],
      inits: [],
    })
  })

  it('says why it does not apply to a model with no continuous latent', () => {
    const discrete: Model = () => {
      const c = sample('c', bernoulli({ probs: 0.4 }))
      observe('y', normal(mul(c, 3), 1), 1.3)
    }
    const refused = deterministicSviMethod(discrete).check?.(analyse(discrete, undefined))
    expect(refused?.applies).toBe(false)
    expect(refused?.reason).toMatch(/no continuous/)
  })
})

describe('the acceptance criteria of a method', () => {
  const config = { draws: 12, maxIterations: 60 }
  const method = deterministicSviMethod(correlated) as unknown as Any
  it('a state restored through JSON continues to the same result', () => {
    expectResumeEqual(method, { config, steps: 40, at: 7 })
  })
  it('snapshots once per second of clock time and cancels between steps', () => {
    const snaps = expectSnapshotCadence(method, { config, steps: 400, budgetMs: 6000, everyMs: 1000, tick: 400 })
    expect(snaps.length).toBeGreaterThanOrEqual(2)
    expectCancelAndContinue(method, { config, steps: 400, cancelAfterSlices: 1 })
  })
})

describe('the reason of a run that ends converged above the gradient tolerance', () => {
  it('says that no step lowers the objective, not that the gradient test was met', () => {
    const method = deterministicSviMethod(sharp)
    const rec = recorder()
    const alg = method.make(defaults(method.config) as Config, key(0))
    expect(runAlgorithm(alg, { maxSteps: 400, seed: 0, tracer: rec }).status).toBe('converged')
    const end = rec.run().events.find((e) => e.type === 'end')
    expect(end?.type === 'end' && end.reason).toMatch(/^no step lowers the objective any further/)
  })
})
