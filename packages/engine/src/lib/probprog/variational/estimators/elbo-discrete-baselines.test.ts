// The control variates for the discrete guide, on the problem whose exact gradient is known. Every score-function estimator the
// library has (the plain one, the Rao-Blackwellised one with each of its baselines) is unbiased against the exact gradient of
// the ELBO of the automatic discrete guide, and the measured total variances show what each device buys: crediting each site with
// its own costs, then a baseline (a moving average, or the linear one learned by recursive least squares), then, for the K-sample
// bound, the leave-one-out baseline of VIMCO.
import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../../../autodiff/index.ts'
import { key } from '../../../random/index.ts'
import { primalOf, type Tensor, toFlat, type Value } from '../../../tensor/index.ts'
import { autoDiscrete } from '../guides/guides-discrete.ts'
import { exactBound, mixtureProgram, REFERENCE, REFERENCE_LOGITS } from './_discrete-reference.ts'
import { traceElbo } from './elbo.ts'
import { type GradientMoments, gradientMoments } from './elbo-diagnostics.ts'
import { traceGraphElbo } from './elbo-graph.ts'
import { vimcoElbo } from './elbo-vimco.ts'

const program = mixtureProgram(REFERENCE, 'categorical')
const guide = autoDiscrete(program)
const params = { z_auto_logits: REFERENCE_LOGITS }
const repeats = 1500

const lossGradient = (draws: number): Float64Array => {
  const { grad } = valueAndGrad((p: { L: Value }) => exactBound(REFERENCE, p.L, draws))({ L: REFERENCE_LOGITS } as {
    L: Value
  })
  return Float64Array.from(toFlat(primalOf((grad as { L: Value }).L)), (x) => -x)
}

const measure = (estimator: Parameters<typeof gradientMoments>[0]['estimator']): GradientMoments =>
  gradientMoments({ estimator, model: program, guide, data: undefined, params, key: key(3), repeats })

const worst = (m: GradientMoments, reference: Float64Array): number => {
  const mean = toFlat(m.mean['z_auto_logits'] as Tensor)
  const variance = toFlat(m.variance['z_auto_logits'] as Tensor)
  return Math.max(
    ...Array.from(
      mean,
      (x, i) => Math.abs(x - (reference[i] as number)) / Math.sqrt((variance[i] as number) / repeats),
    ),
  )
}

describe('the score-function estimators for the discrete guide', () => {
  const elbo = lossGradient(1)
  const estimators = {
    'plain, no baseline': traceElbo({ baselineDecay: 0 }),
    'plain, moving average': traceElbo({ baselineDecay: 0.9 }),
    'Rao-Blackwellised, no baseline': traceGraphElbo({ baseline: 'none' }),
    'Rao-Blackwellised, moving average': traceGraphElbo({ baseline: 'decay' }),
    'Rao-Blackwellised, learned linear': traceGraphElbo({ baseline: 'learned' }),
  }
  const measured = Object.fromEntries(Object.entries(estimators).map(([name, e]) => [name, measure(e)]))

  for (const name of Object.keys(estimators))
    it(`${name}: the mean gradient is the exact gradient of the ELBO within 4.5 standard errors`, () => {
      expect(worst(measured[name] as GradientMoments, elbo)).toBeLessThan(4.5)
    })

  it('credit each site with its own costs, then a baseline: each step lowers the variance', () => {
    const v = (name: string): number => (measured[name] as GradientMoments).totalVariance
    // Measured at this point: about 370, 72, 50, 16, 16.
    expect(v('plain, no baseline') / v('Rao-Blackwellised, no baseline')).toBeGreaterThan(3)
    expect(v('Rao-Blackwellised, no baseline') / v('Rao-Blackwellised, moving average')).toBeGreaterThan(2)
    expect(v('plain, no baseline') / v('plain, moving average')).toBeGreaterThan(3)
    expect(v('Rao-Blackwellised, moving average')).toBeLessThan(v('plain, moving average'))
    expect(v('Rao-Blackwellised, learned linear') / v('Rao-Blackwellised, moving average')).toBeLessThan(1.5)
  })

  it('and VIMCO, for the K-sample bound, cuts its own variance by the same order with a baseline that needs no learning', () => {
    const k3 = lossGradient(3)
    const withBaseline = measure(vimcoElbo({ numParticles: 3 }))
    const without = measure(vimcoElbo({ numParticles: 3, baseline: 'none' }))
    expect(worst(withBaseline, k3)).toBeLessThan(4.5)
    expect(worst(without, k3)).toBeLessThan(4.5)
    expect(without.totalVariance / withBaseline.totalVariance).toBeGreaterThan(5)
  })
})
