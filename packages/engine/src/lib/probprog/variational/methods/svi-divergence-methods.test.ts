// The methods on the forward-KL family: each finds the posterior of the conjugate normal (the optimum of every one of these objectives is
// the posterior when the guide contains it), logs the tape it declares, says honestly what its objective is, and meets the acceptance
// criteria of a method.
import { describe, expect, it } from 'vitest'
import { expectCancelAndContinue, expectResumeEqual, expectSnapshotCadence } from '../../../../testing/methods.ts'
import { MODELS } from '../../../../testing/probprog.ts'
import { bernoulli, normal } from '../../../dists/index.ts'
import { item, mul } from '../../../tensor/index.ts'
import { type Config, Log, session } from '../../../trace/index.ts'
import { analyse } from '../../analysis.ts'
import { conjugateInference } from '../../engines/conjugate.ts'
import type { ModelAnalysis } from '../../inference/_support.ts'
import type { InferenceMethod } from '../../inference/method.ts'
import { methodKinds } from '../../inference/models.ts'
import { type Model, observe, sample } from '../../primitives.ts'
import {
  cuboSviMethod,
  fDivergenceSviMethod,
  forwardKlSviMethod,
  tailAdaptiveSviMethod,
} from './svi-divergence-methods.ts'

const normalMean = MODELS['normalMean'] as Model
const exact = conjugateInference(normalMean, undefined)
const m0 = item(exact.mean('mu'))
const sd0 = Math.sqrt(item(exact.variance('mu')))

type Any = InferenceMethod<unknown, Config, string, ModelAnalysis>

describe('the methods find the conjugate posterior', () => {
  it('each objective, from a guide that contains the posterior and starts broad (the mass-covering ones need that)', {
    timeout: 120_000,
  }, () => {
    for (const [name, method, config] of [
      ['forward KL', forwardKlSviMethod(normalMean), { numParticles: 32, learningRate: 0.02, average: 300 }],
      [
        'reverse KL by f-VI',
        fDivergenceSviMethod(normalMean),
        { generator: 'reverseKl', learningRate: 0.03, initScale: 1 },
      ],
      [
        'Hellinger',
        fDivergenceSviMethod(normalMean),
        { generator: 'hellinger', numParticles: 16, learningRate: 0.03, initScale: 1, average: 300 },
      ],
      [
        'CUBO',
        cuboSviMethod(normalMean),
        { order: 2, numParticles: 24, learningRate: 0.02, initScale: 1, average: 300 },
      ],
      [
        'tail-adaptive',
        tailAdaptiveSviMethod(normalMean),
        { numParticles: 32, learningRate: 0.05, initScale: 1, average: 300 },
      ],
    ] as const) {
      const s = session(method as unknown as Any, { config: config as Config, steps: 1200, seed: 3, mode: 'eager' })
      const post = method.posterior?.(s.state as never, s.config)
      expect(Math.abs(item(post?.mean('mu') as never) - m0), name).toBeLessThan(0.15)
      expect(Math.abs(Math.sqrt(item(post?.variance('mu') as never)) / sd0 - 1), name).toBeLessThan(0.3)
    }
  })
})

describe('the kinds', () => {
  it('are in the table of method kinds under their names', () => {
    for (const k of ['svi-forward-kl', 'svi-cubo', 'svi-f-divergence', 'svi-tail-adaptive'])
      expect(typeof (methodKinds as Record<string, unknown>)[k], k).toBe('function')
  })

  it('say honestly what the objective is, from the bound the entry declares', () => {
    const described = (m: Any, config: Partial<Config> = {}): string =>
      session(m, { steps: 1, mode: 'eager', config: config as Config }).contract['svi/elbo']?.description ?? ''
    expect(described(forwardKlSviMethod(normalMean) as unknown as Any)).toMatch(/not a bound on the log evidence/)
    expect(described(fDivergenceSviMethod(normalMean) as unknown as Any)).toMatch(/not a bound on the log evidence/)
    expect(described(cuboSviMethod(normalMean) as unknown as Any)).toMatch(/upper bound on the log evidence/)
    expect(described(cuboSviMethod(normalMean) as unknown as Any)).toMatch(/minus that estimate/)
    expect(described(cuboSviMethod(normalMean) as unknown as Any)).toMatch(/svi\/loss is the estimate of the bound/)
    expect(described(tailAdaptiveSviMethod(normalMean) as unknown as Any)).toMatch(
      /surrogate loss, whose value is svi\/surrogate/,
    )
  })

  it('give the CUBO posterior the bound itself as its evidence: svi/elbo is minus the bound, so the sign is changed', () => {
    const method = cuboSviMethod(normalMean)
    const config = { numParticles: 24, learningRate: 0.02, initScale: 1, average: 300 } as unknown as Config
    const s = session(method as unknown as Any, { config, steps: 600, seed: 5, mode: 'eager' })
    const post = method.posterior?.(s.state as never, s.config)
    const final = post?.diagnostics['finalElbo'] as number
    const evidence = post?.logEvidence
    expect(post?.diagnostics['bound']).toBe('upper')
    expect(evidence?.value).toBeCloseTo(-final, 12)
    expect(evidence?.method).toMatch(/upper bound/)
    // The evidence of the conjugate model: an upper bound is above it up to the bias of the K-sample estimate, and near it at the fit.
    const logZ = exact.logEvidence?.value ?? Number.NaN
    expect(evidence?.value).toBeGreaterThan(logZ - 0.2)
    expect(evidence?.value).toBeLessThan(logZ + 0.5)
  })

  it('put the weights diagnostics and the gradient norm on the tape', () => {
    for (const [method, config, path] of [
      [forwardKlSviMethod(normalMean), { numParticles: 8 }, 'svi/diag/klForward'],
      [cuboSviMethod(normalMean), {}, 'svi/diag/cubo'],
      [fDivergenceSviMethod(normalMean), { generator: 'chiSquare' }, 'svi/diag/divergence'],
      [tailAdaptiveSviMethod(normalMean), { numParticles: 32 }, 'svi/diag/khat'],
    ] as const) {
      const s = session(method as unknown as Any, {
        config: config as Config,
        steps: 5,
        mode: 'eager',
        logs: { 'svi/elbo': Log(), 'svi/gradNorm': Log(), 'svi/diag/*': Log() },
      })
      const names = new Set(s.run().events.flatMap((e) => (e.type === 'metric' ? [e.name] : [])))
      for (const p of ['svi/elbo', 'svi/gradNorm', 'svi/diag/ess', path])
        expect(names.has(p), `${method.name} ${p}`).toBe(true)
    }
  })

  it('offer only the guides that have a density, and the reparameterised ones for the pathwise objectives', () => {
    const guideOptions = (m: Any): readonly string[] => {
      const space = (m.config as unknown as { spaces: Record<string, { options?: readonly string[] }> }).spaces['guide']
      return space?.options ?? []
    }
    expect(guideOptions(forwardKlSviMethod(normalMean) as unknown as Any)).not.toContain('autoDelta')
    expect(guideOptions(cuboSviMethod(normalMean) as unknown as Any)).not.toContain('autoDelta')
    expect(guideOptions(cuboSviMethod(normalMean) as unknown as Any)).toContain('autoMultivariateNormal')
  })
})

describe('the acceptance criteria of a method', () => {
  const small = [
    ['forward-kl', forwardKlSviMethod(normalMean), { numParticles: 4, learningRate: 0.05 }, 40, 17],
    ['cubo', cuboSviMethod(normalMean), { numParticles: 4, learningRate: 0.05 }, 40, 13],
    ['f-divergence', fDivergenceSviMethod(normalMean), { numParticles: 4, learningRate: 0.05 }, 40, 11],
    [
      'tail-adaptive',
      tailAdaptiveSviMethod(normalMean),
      { weights: 'rank', numParticles: 6, learningRate: 0.05 },
      40,
      19,
    ],
  ] as const
  for (const [name, method, config, steps, at] of small) {
    it(`${name}: a state restored through JSON continues to the same result`, () => {
      expectResumeEqual(method as unknown as Any, { config, steps, at })
    })
  }
  it('snapshots once per second of clock time and cancels between steps', () => {
    for (const [, method, config] of small) {
      const snaps = expectSnapshotCadence(method as unknown as Any, {
        config,
        steps: 400,
        budgetMs: 6000,
        everyMs: 1000,
        tick: 400,
      })
      expect(snaps.length).toBeGreaterThanOrEqual(2)
      expectCancelAndContinue(method as unknown as Any, { config, steps: 400, cancelAfterSlices: 1 })
    }
  })
  it('says why it does not apply to a model with no continuous latent', () => {
    const discreteOnly = analyse(
      (() => {
        const c = sample('c', bernoulli({ probs: 0.4 }))
        observe('y', normal(mul(c, 3), 1), 1.3)
      }) as Model,
      undefined,
    )
    const refused = forwardKlSviMethod(normalMean).check?.(discreteOnly)
    expect(refused?.applies).toBe(false)
    expect(refused?.reason).toMatch(/no continuous/)
  })
})

describe('a CUBO run that runs off', () => {
  // From a guide narrower than the posterior the bound is infinite and the fit drifts off: the smoothed bound falls below the
  // best smoothed ELBO of the run (seed 1 of the probe of five; the plain self-normalised gradient instead collapses onto a
  // point, which the scale floor also sees). Since the tail test (below) the run ends at step 100, before the sandwich fires.
  it('ends diverged with its reason once the guide narrows below the posterior, and a sound run does not', {
    timeout: 120_000,
  }, () => {
    const method = cuboSviMethod(normalMean)
    const off = session(method, { config: { initScale: 0.1 }, seed: 1, steps: 1000, mode: 'eager' })
    expect(off.status).toBe('diverged')
    const ended = off.run().events.find((e) => e.type === 'end')
    expect(ended !== undefined && 'reason' in ended ? ended.reason : '').toMatch(/narrowed below the posterior/)
    expect(method.posterior?.(off.state, off.config).status).toBe('diverged')
    const sound = session(method, { seed: 3, steps: 1000, mode: 'eager' })
    expect(sound.status).not.toBe('diverged')
  })

  // From the same narrow start, seed 3 kept its scale and drifted slowly: its smoothed bound fell below the run's best ELBO by
  // 0.37 nats in 1000 steps, inside the sandwich's margin, and it completed with a mean of -0.94 against 0.44 and a tenth of the
  // posterior's spread. The tail of its importance ratios (k-hat 0.83) and the spread its weights give (three times the guide's)
  // end it at step 100.
  it('ends diverged when the guide starts narrower than the posterior and drifts too slowly for the sandwich', {
    timeout: 120_000,
  }, () => {
    const method = cuboSviMethod(normalMean)
    const narrow = session(method, { config: { initScale: 0.1 }, seed: 3, steps: 1000, mode: 'eager' })
    expect(narrow.status).toBe('diverged')
    const ended = narrow.run().events.find((e) => e.type === 'end')
    expect(ended !== undefined && 'reason' in ended ? ended.reason : '').toMatch(/Pareto k-hat .* above 0\.7/)
    expect(method.posterior?.(narrow.state, narrow.config).status).toBe('diverged')
  })

  // The settings off the defaults that ran away with the plain self-normalised gradient (a rate of 0.05: two seeds of five;
  // four particles: five of five) fit once the step scales with the weights.
  it('does not run away at a rate of 0.05 or with four particles, on five seeds', { timeout: 120_000 }, () => {
    for (const config of [{ learningRate: 0.05 }, { numParticles: 4 }])
      for (const seed of [1, 2, 3, 4, 5]) {
        const method = cuboSviMethod(normalMean)
        const s = session(method, { config, seed, steps: 1000, mode: 'eager' })
        const post = method.posterior?.(s.state, s.config)
        const label = `${JSON.stringify(config)} seed ${seed}`
        expect(s.status, label).toBe('completed')
        expect(Math.abs(item(post?.mean('mu') as never) - m0), label).toBeLessThan(0.5)
        expect(Math.sqrt(item(post?.variance('mu') as never)) / sd0, label).toBeGreaterThan(0.8)
      }
  })
})
