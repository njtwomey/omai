// The boosted method: a kind of the method table that grows a mixture one component per step, with the ELBO of the mixture, the
// newest weight and the component count on the tape, a posterior that has both modes of a bimodal density after two steps, and the
// acceptance criteria of a method (resume equals uninterrupted, a verdict from `check`).
import { describe, expect, it } from 'vitest'
import { expectResumeEqual } from '../../../../testing/methods.ts'
import { MODELS } from '../../../../testing/probprog.ts'
import { compose, normal } from '../../../dists/index.ts'
import { key } from '../../../random/index.ts'
import { primalOf, toFlat, type Value } from '../../../tensor/index.ts'
import { type Config, Log, session } from '../../../trace/index.ts'
import { analyse } from '../../analysis.ts'
import type { ModelAnalysis } from '../../inference/_support.ts'
import type { InferenceMethod } from '../../inference/method.ts'
import { methodKinds } from '../../inference/models.ts'
import { type Model, sample } from '../../primitives.ts'
import { boostedSviMethod } from './svi-boosted-method.ts'

const bimodal: Model = () => {
  sample('z', compose.mixtureSameFamily({ probs: [0.5, 0.5] }, normal([-3, 3], 0.5)))
}

describe('svi-boosted', () => {
  it('is a kind of the method table', () => {
    expect(Object.keys(methodKinds)).toContain('svi-boosted')
    expect(Object.keys(boostedSviMethod(bimodal).config.spaces)).toEqual(
      expect.arrayContaining(['components', 'stepSchedule', 'inner']),
    )
  })

  it('grows a mixture one component per step, with both modes after two, and puts the mixture on the tape', () => {
    const method = boostedSviMethod(bimodal)
    const s = session(method, {
      config: { components: 2, inner: 400, elboDraws: 1000 } as Partial<Config>,
      steps: 5,
      seed: 1,
      mode: 'eager',
      logs: { 'boost/elbo': Log(), 'boost/weight': Log(), 'boost/components': Log() },
    })
    expect(s.status).toBe('converged')
    const events = s
      .run()
      .events.flatMap((e) => (e.type === 'metric' ? [{ name: e.name, value: e.value as number }] : []))
    const of = (name: string) => events.filter((e) => e.name === name).map((e) => e.value)
    expect(of('boost/components')).toEqual([1, 2])
    expect(of('boost/elbo').length).toBe(2)
    expect(
      (of('boost/elbo')[1] ?? Number.NEGATIVE_INFINITY) > (of('boost/elbo')[0] ?? Number.POSITIVE_INFINITY) + 0.5,
    ).toBe(true)
    const post = method.posterior?.(s.state, s.config)
    const z = toFlat(primalOf(post?.sample(key(3), 4000)['z'] as Value))
    const above = z.filter((v) => v > 0).length / z.length
    expect(Math.abs(above - 0.5)).toBeLessThan(0.06)
    // The posterior reports the mixture's bound, which is below the evidence of a normalised density (0).
    expect(post?.logEvidence?.value ?? Number.NaN).toBeLessThan(0.05)
  })

  it('continues from a state restored through JSON to the same result', () => {
    expectResumeEqual(boostedSviMethod(bimodal) as unknown as InferenceMethod<unknown, Config, string, ModelAnalysis>, {
      config: { components: 3, inner: 30, elboDraws: 50, candidates: 12 },
      steps: 3,
      at: 1,
    })
  })

  it('says why it does not apply', () => {
    const verdict = boostedSviMethod(bimodal).check?.(analyse(MODELS['dirichletCategorical'] as Model, undefined))
    expect(verdict?.reason.length).toBeGreaterThan(5)
    expect(boostedSviMethod(bimodal).check?.(analyse(bimodal, undefined))?.applies).toBe(true)
  })
})
