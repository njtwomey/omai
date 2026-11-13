// The methods for discrete latents: each fits a binary latent with a closed-form posterior through its own session, logs the
// tape it declares, says why it does not apply (the relaxed ones name the operation that reads a discrete value as an index or
// through a step), and meets the common acceptance criteria of a method (resume equals uninterrupted, a snapshot per second,
// cancel within a step).
import { describe, expect, it } from 'vitest'
import { expectCancelAndContinue, expectResumeEqual, expectSnapshotCadence } from '../../../../testing/methods.ts'
import { bernoulli, normal } from '../../../dists/index.ts'
import { greater, item, mul, primalOf, take, tensor, toFlat, type Value, where } from '../../../tensor/index.ts'
import { type Config, Log, session } from '../../../trace/index.ts'
import { analyse } from '../../analysis.ts'
import type { ModelAnalysis } from '../../inference/_support.ts'
import type { InferenceMethod } from '../../inference/method.ts'
import { methodKinds } from '../../inference/models.ts'
import { type Model, observe, sample } from '../../primitives.ts'
import { exactMarginals, mixtureProgram, REFERENCE } from '../estimators/_discrete-reference.ts'
import {
  discreteSviMethod,
  relaxedSviMethod,
  straightThroughSviMethod,
  vimcoSviMethod,
} from './svi-discrete-methods.ts'
import { variationalSpecs } from './svi-kinds.ts'

// A binary latent with one observation: P(c = 1 | y) is known, so the fitted guide can be checked.
const Y = 1.3
const lpdf = (x: number, m: number): number => -0.5 * Math.log(2 * Math.PI) - 0.5 * (x - m) ** 2
const post1 = (0.4 * Math.exp(lpdf(Y, 3))) / (0.4 * Math.exp(lpdf(Y, 3)) + 0.6 * Math.exp(lpdf(Y, 0)))
const binary: Model = () => {
  const c = sample('c', bernoulli({ probs: 0.4 }))
  observe('y', normal(mul(c, 3), 1), Y)
}
const gathers: Model = () => {
  const c = sample('c', bernoulli({ probs: 0.4 }))
  observe('y', normal(take(tensor([0, 3]), c), 1), Y)
}
const steps: Model = () => {
  const c = sample('c', bernoulli({ probs: 0.4 }))
  observe('y', normal(where(greater(c, 0.5), 3, 0), 1), Y)
}
const integerMixture = mixtureProgram(REFERENCE, 'categorical')
const oneHotMixture = mixtureProgram(REFERENCE, 'oneHot')

const fitted = <S>(
  method: InferenceMethod<S, Config, string, ModelAnalysis>,
  config: Partial<Config>,
  n: number,
): number => {
  const s = session(method, { config, steps: n, seed: 3, mode: 'eager' })
  const post = method.posterior?.(s.state, s.config)
  if (post === undefined) throw new Error('no posterior')
  return item(post.mean('c'))
}

describe('the kinds', () => {
  it('are in the table of method kinds and the table of specs, on the discrete guide alone', () => {
    for (const kind of ['svi-discrete', 'svi-vimco', 'svi-relaxed', 'svi-straight-through']) {
      expect(Object.keys(methodKinds), kind).toContain(kind)
      expect(Object.keys(variationalSpecs), kind).toContain(kind)
      const m = (methodKinds[kind] as (m: Model) => InferenceMethod<unknown, Config, string, ModelAnalysis>)(binary)
      const guide = m.config.spaces['guide']
      expect(guide?.kind === 'choice' ? guide.options : [], kind).toEqual(['autoDiscrete'])
    }
  })
})

describe('the methods fit a binary latent to its posterior', () => {
  it('summing over the cells (the guide is exact, its gradient has no noise)', () => {
    expect(Math.abs(fitted(discreteSviMethod(binary), { learningRate: 0.1 }, 600) - post1)).toBeLessThan(0.02)
  })

  it('with the score function and its baseline', () => {
    const m = discreteSviMethod(binary)
    expect(Math.abs(fitted(m, { estimator: 'score', learningRate: 0.05, numParticles: 4 }, 1500) - post1)).toBeLessThan(
      0.08,
    )
  })

  it('with VIMCO, whose bound is tighter than the ELBO and whose fit is the same up to its noise', () => {
    expect(
      Math.abs(fitted(vimcoSviMethod(binary), { learningRate: 0.05, numParticles: 5 }, 1500) - post1),
    ).toBeLessThan(0.1)
  })

  it('with the straight-through estimator, a biased gradient that points the right way', () => {
    const p = fitted(
      straightThroughSviMethod(binary),
      { learningRate: 0.05, numParticles: 8, temperatureEnd: 0.5 },
      1000,
    )
    expect(Math.abs(p - post1)).toBeLessThan(0.15)
  })

  it('with the Concrete relaxation, which fits the relaxed model: near the posterior, not at it', () => {
    const p = fitted(relaxedSviMethod(binary), { learningRate: 0.05, numParticles: 8, temperatureEnd: 0.5 }, 1000)
    expect(Math.abs(p - post1)).toBeLessThan(0.2)
  })
})

describe('the tape', () => {
  const names = (
    method: InferenceMethod<never, Config, string, ModelAnalysis>,
    config: Partial<Config> = {},
  ): Set<string> => {
    const s = session(method as never, {
      config,
      steps: 4,
      mode: 'eager',
      logs: { 'svi/diag/*': Log(), 'svi/elbo': Log() },
    })
    return new Set(s.run().events.flatMap((e) => (e.type === 'metric' ? [e.name] : [])))
  }

  it('says how the discrete sites were handled, and what the relaxed ones were run at', () => {
    const d = names(discreteSviMethod(integerMixture) as never)
    expect(d.has('svi/diag/enumerated')).toBe(true)
    expect(d.has('svi/diag/cells')).toBe(true)
    const scored = names(discreteSviMethod(integerMixture) as never, { maxCells: 5 })
    expect(scored.has('svi/diag/enumerated')).toBe(true)
    expect(scored.has('svi/diag/cells')).toBe(false)
    expect(scored.has('svi/diag/baseline.z')).toBe(true)
    expect(names(vimcoSviMethod(binary) as never).has('svi/diag/ess')).toBe(true)
    expect(names(relaxedSviMethod(binary) as never).has('svi/diag/temperature')).toBe(true)
    expect(names(straightThroughSviMethod(binary) as never).has('svi/diag/temperature')).toBe(true)
  })

  it('has an ELBO described by what the estimator declares: a bound, or not a bound for the relaxed model', () => {
    const description = (method: InferenceMethod<never, Config, string, ModelAnalysis>): string => {
      const s = session(method as never, { steps: 1, mode: 'eager' })
      const spec = (
        method as unknown as { contract: (c: Config) => { paths: Record<string, { description?: string }> } }
      ).contract?.(s.config)
      return JSON.stringify(spec ?? {})
    }
    expect(description(relaxedSviMethod(binary) as never)).toMatch(/not a bound on the log evidence/)
    expect(description(vimcoSviMethod(binary) as never)).toMatch(/lower bound/)
    expect(description(straightThroughSviMethod(binary) as never)).toMatch(/lower bound/)
  })
})

describe('what each method says about a model', () => {
  it('applies to a model whose only latents are discrete, which the other SVI methods refuse', () => {
    const a = analyse(binary, undefined)
    for (const make of [discreteSviMethod, vimcoSviMethod, relaxedSviMethod, straightThroughSviMethod])
      expect(make(binary).check?.(a)?.applies, make.name).toBe(true)
  })

  it('refuses the relaxation of an integer categorical, naming the site and what to use instead', () => {
    const v = relaxedSviMethod(integerMixture).check?.(analyse(integerMixture, undefined))
    expect(v?.applies).toBe(false)
    expect(v?.reason).toMatch(/discrete site z is a categorical/)
    expect(v?.hint).toMatch(/oneHotCategorical.*score function, VIMCO or enumeration/)
    // The score-function methods have no such condition.
    expect(discreteSviMethod(integerMixture).check?.(analyse(integerMixture, undefined))?.applies).toBe(true)
    expect(vimcoSviMethod(integerMixture).check?.(analyse(integerMixture, undefined))?.applies).toBe(true)
  })

  it('refuses a Bernoulli that the model uses as an index, in both relaxations, naming the operation', () => {
    for (const make of [relaxedSviMethod, straightThroughSviMethod]) {
      const v = make(gathers).check?.(analyse(gathers, undefined))
      expect(v?.applies, make.name).toBe(false)
      expect(v?.reason, make.name).toMatch(/reads the value of c as an index \(take\)/)
    }
    expect(() => session(relaxedSviMethod(gathers), { steps: 2, mode: 'eager' })).toThrow(/as an index \(take\)/)
  })

  it('refuses a step for the relaxation, whose value would fall on the wrong side of it, and accepts it for the straight-through form', () => {
    const concrete = relaxedSviMethod(steps).check?.(analyse(steps, undefined))
    expect(concrete?.applies).toBe(false)
    expect(concrete?.reason).toMatch(/through a step \(gt\)/)
    expect(straightThroughSviMethod(steps).check?.(analyse(steps, undefined))?.applies).toBe(true)
  })

  it('accepts a one-hot categorical contracted with a vector, the form a mixture takes to be relaxed', () => {
    const v = relaxedSviMethod(oneHotMixture).check?.(analyse(oneHotMixture, undefined))
    expect(v?.applies).toBe(true)
    expect(v?.reason).toMatch(/smooth function/)
  })

  it('says there is nothing to relax in a model with no discrete latent', () => {
    const continuous: Model = () => {
      const m = sample('m', normal(0, 1))
      observe('y', normal(m, 1), 0)
    }
    expect(relaxedSviMethod(continuous).check?.(analyse(continuous, undefined))?.reason).toMatch(/no discrete latent/)
  })

  it("applies with a guide written by hand, which is the caller's own", () => {
    const guide: Model = () => {
      sample('c', bernoulli({ logits: 0 }))
    }
    expect(discreteSviMethod(binary, { guide }).check?.(analyse(binary, undefined))?.applies).toBe(true)
  })
})

describe('the fit of a mixture in the methods, against the exact marginals', () => {
  it("summing over the 27 joint states recovers the posterior mean of each row's component", () => {
    const m = discreteSviMethod(integerMixture)
    const s = session(m, { config: { learningRate: 0.15 }, steps: 700, seed: 1, mode: 'eager' })
    const fitted = toFlat(primalOf(m.posterior?.(s.state, s.config)?.mean('z') as Value))
    const p = toFlat(primalOf(exactMarginals(REFERENCE)))
    for (let i = 0; i < 3; i++)
      expect(
        Math.abs((fitted[i] as number) - ((p[3 * i + 1] as number) + 2 * (p[3 * i + 2] as number))),
        `row ${i}`,
      ).toBeLessThan(0.05)
  })
})

describe('the acceptance criteria of a method', () => {
  type Any = InferenceMethod<unknown, Config, string, ModelAnalysis>
  const small = [
    ['discrete', discreteSviMethod(integerMixture), { learningRate: 0.1 }, 30, 13],
    [
      'discrete-score',
      discreteSviMethod(integerMixture),
      { learningRate: 0.1, estimator: 'score', baseline: 'learned', numParticles: 2 },
      30,
      17,
    ],
    ['vimco', vimcoSviMethod(binary), { learningRate: 0.05, numParticles: 3 }, 30, 11],
    ['relaxed', relaxedSviMethod(oneHotMixture), { learningRate: 0.05, numParticles: 2 }, 30, 19],
    ['straight-through', straightThroughSviMethod(binary), { learningRate: 0.05, numParticles: 2 }, 30, 23],
  ] as const
  for (const [name, method, config, n, at] of small) {
    it(`${name}: a state restored through JSON continues to the same result`, () => {
      expectResumeEqual(method as unknown as Any, { config, steps: n, at })
    })
  }
  it('snapshots once per second of clock time and cancels between steps', () => {
    for (const [, method, config] of small) {
      const snaps = expectSnapshotCadence(method as unknown as Any, {
        config,
        steps: 300,
        budgetMs: 6000,
        everyMs: 1000,
        tick: 400,
      })
      expect(snaps.length).toBeGreaterThanOrEqual(2)
      expectCancelAndContinue(method as unknown as Any, { config, steps: 300, cancelAfterSlices: 1 })
    }
  })
})
