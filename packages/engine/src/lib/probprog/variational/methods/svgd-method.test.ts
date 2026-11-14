// The SVGD method: a kind of the method table, the particles of a conjugate posterior as its draws, the mean log density, the
// bandwidth and the largest move on the tape, and the acceptance criteria of a method (resume equals uninterrupted, snapshots
// per second of the injected clock, cancel within a step, a verdict from `check`).
import { describe, expect, it } from 'vitest'
import { expectCancelAndContinue, expectResumeEqual, expectSnapshotCadence } from '../../../../testing/methods.ts'
import { MODELS } from '../../../../testing/probprog.ts'
import { item } from '../../../tensor/index.ts'
import { type Config, Log, session } from '../../../trace/index.ts'
import { analyse } from '../../analysis.ts'
import { conjugateInference } from '../../engines/conjugate.ts'
import type { ModelAnalysis } from '../../inference/_support.ts'
import type { InferenceMethod } from '../../inference/method.ts'
import { methodKinds } from '../../inference/models.ts'
import type { Model } from '../../primitives.ts'
import { svgdMethod } from './svgd-method.ts'

const normalMean = MODELS['normalMean'] as Model
const exact = conjugateInference(normalMean, undefined)

describe('svgd', () => {
  it('is a kind of the method table', () => {
    expect(Object.keys(methodKinds)).toContain('svgd')
    expect(Object.keys(svgdMethod(normalMean).config.spaces)).toEqual(
      expect.arrayContaining(['particles', 'kernel', 'bandwidth', 'optimiser', 'learningRate']),
    )
  })

  it('finds the conjugate posterior with its particles, and logs the density, the bandwidth and the move', () => {
    const method = svgdMethod(normalMean)
    const s = session(method, {
      config: { particles: 40 } as Partial<Config>,
      steps: 600,
      seed: 2,
      mode: 'eager',
      logs: { 'svgd/logDensity': Log(), 'svgd/bandwidth': Log(), 'svgd/change': Log() },
    })
    const post = method.posterior?.(s.state, s.config)
    expect(post?.form).toBe('samples')
    expect(Math.abs(item(post?.mean('mu') as never) - item(exact.mean('mu')))).toBeLessThan(0.08)
    expect(Math.abs(item(post?.stddev('mu') as never) / item(exact.stddev('mu')) - 1)).toBeLessThan(0.15)
    const names = new Set(s.run().events.flatMap((e) => (e.type === 'metric' ? [e.name] : [])))
    for (const p of ['svgd/logDensity', 'svgd/bandwidth', 'svgd/change']) expect(names.has(p), p).toBe(true)
    expect(post?.logEvidence).toBeUndefined()
  })

  it('says why it does not apply', () => {
    const v = svgdMethod(normalMean).check?.(analyse(MODELS['dirichletCategorical'] as Model, undefined))
    expect(v?.reason.length).toBeGreaterThan(5)
    expect(svgdMethod(normalMean).check?.(analyse(normalMean, undefined))?.applies).toBe(true)
  })
})

describe('the acceptance criteria of a method', () => {
  type Any = InferenceMethod<unknown, Config, string, ModelAnalysis>
  const small = [
    ['rbf', svgdMethod(normalMean), { particles: 8 }, 40, 13],
    ['rational-quadratic', svgdMethod(MODELS['mvn'] as Model), { particles: 6, kernel: 'rationalQuadratic' }, 40, 9],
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
      expect(snaps.length).toBeGreaterThanOrEqual(1)
      expectCancelAndContinue(method as unknown as Any, { config, steps: 400, cancelAfterSlices: 1 })
    }
  })
})
