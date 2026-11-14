// The semi-implicit method: a kind of the method table, a fit of the conjugate posterior, the bound on the tape, and the
// acceptance criteria of a method (resume equals uninterrupted, a verdict from `check`).
import { describe, expect, it } from 'vitest'
import { expectResumeEqual } from '../../../../testing/methods.ts'
import { MODELS } from '../../../../testing/probprog.ts'
import { item } from '../../../tensor/index.ts'
import { type Config, Log, session } from '../../../trace/index.ts'
import { conjugateInference } from '../../engines/conjugate.ts'
import type { ModelAnalysis } from '../../inference/_support.ts'
import type { InferenceMethod } from '../../inference/method.ts'
import { methodKinds } from '../../inference/models.ts'
import type { Model } from '../../primitives.ts'
import { semiImplicitSviMethod } from './svi-semi-implicit-method.ts'

const normalMean = MODELS['normalMean'] as Model
const exact = conjugateInference(normalMean, undefined)

describe('svi-semi-implicit', () => {
  it('is a kind of the method table, with the knobs of the guide and the bound declared', () => {
    expect(Object.keys(methodKinds)).toContain('svi-semi-implicit')
    const method = semiImplicitSviMethod(normalMean)
    expect(Object.keys(method.config.spaces)).toEqual(
      expect.arrayContaining(['guide', 'mixing', 'inner', 'mixingScale']),
    )
    expect(method.config.spaces['guide']).toMatchObject({ options: ['autoSemiImplicit'] })
  })

  it('fits the conjugate posterior, with the K-sample bound below the log evidence on the tape', {
    timeout: 60_000,
  }, () => {
    const method = semiImplicitSviMethod(normalMean)
    const s = session(method, {
      config: { learningRate: 0.03, numParticles: 8, inner: 30 } as Partial<Config>,
      steps: 2500,
      seed: 3,
      mode: 'eager',
      logs: { 'svi/elbo': Log() },
    })
    const post = method.posterior?.(s.state, s.config)
    expect(Math.abs(item(post?.mean('mu') as never) - item(exact.mean('mu')))).toBeLessThan(0.2)
    expect(Math.abs(item(post?.stddev('mu') as never) / item(exact.stddev('mu')) - 1)).toBeLessThan(0.4)
    const elbos = s
      .run()
      .events.flatMap((e) => (e.type === 'metric' && e.name === 'svi/elbo' ? [e.value as number] : []))
    const last = elbos.slice(-200).reduce((a, b) => a + b, 0) / 200
    expect(last).toBeLessThan((exact.logEvidence?.value ?? Number.NaN) + 0.05)
  })

  it('continues from a state restored through JSON to the same result', () => {
    expectResumeEqual(
      semiImplicitSviMethod(normalMean) as unknown as InferenceMethod<unknown, Config, string, ModelAnalysis>,
      {
        config: { learningRate: 0.03, numParticles: 2, inner: 5 },
        steps: 30,
        at: 13,
      },
    )
  })
})
