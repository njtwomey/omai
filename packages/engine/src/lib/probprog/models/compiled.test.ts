// Every benchmark model with compiled gradients on: the value and gradient of the ordinary way, to the bit, at points
// near and far (where a call falls back to the ordinary way), and the state of each recording, so that a model that
// stops compiling fails here.
import { describe, expect, it } from 'vitest'
import { add, arange, mul, sin, toFlat } from '../../tensor/index.ts'
import { potentialEnergy, type UnconstrainedModel } from '../density.ts'
import { benchmarkModels } from './suite.ts'

// `compiled`, or why there is no compiled gradient.
const EXPECTED: Readonly<Record<string, 'compiled' | 'refused' | 'no continuous latents'>> = {
  'beta-bernoulli': 'compiled',
  'normal-normal': 'compiled',
  'gamma-poisson': 'compiled',
  'logistic-regression': 'compiled',
  'probit-regression': 'compiled',
  'poisson-regression': 'compiled',
  'negative-binomial-regression': 'compiled',
  'eight-schools-centred': 'compiled',
  'eight-schools-non-centred': 'compiled',
  'gaussian-mixture-ordered': 'compiled',
  'gaussian-mixture': 'compiled',
  'funnel-centred': 'compiled',
  'funnel-non-centred': 'compiled',
  banana: 'compiled',
  bimodal: 'compiled',
  radon: 'compiled',
  'trueskill-three-players': 'compiled',
  'ar1-state-space': 'compiled',
  'stochastic-volatility': 'compiled',
  'gaussian-hmm': 'no continuous latents',
  'gaussian-process-regression': 'compiled',
  'gaussian-process-non-centred': 'compiled',
  'lda-lite': 'compiled',
  'bayesian-neural-network': 'compiled',
  'item-response-scoring': 'compiled',
  'stick-breaking-mixture': 'compiled',
  'clutter-problem': 'compiled',
}

// Five points near the origin, where the density is finite, then two far out.
const points = (dim: number): number[][] => [
  ...[0, 1, 2, 3, 4].map((i) => toFlat(mul(sin(add(mul(arange(dim), 1.7), 0.4 + 0.9 * i)), 0.8))),
  toFlat(add(mul(arange(dim), 0), 40)),
  toFlat(add(mul(arange(dim), 0), -800)),
]

// The result at a point, or the message of the error thrown there.
const at = (um: UnconstrainedModel, x: number[]): unknown => {
  try {
    return um.logDensity.valueAndGrad(x)
  } catch (e) {
    return (e as Error).message
  }
}

describe('compiled gradients on the benchmark models', () => {
  const models = benchmarkModels()

  it('has an expected state for every model', () => {
    expect(models.map((m) => m.name)).toEqual(Object.keys(EXPECTED))
  })

  it.each(models.map((m) => [m.name, m] as const))('%s gives the ordinary value and gradient', (name, model) => {
    const expected = EXPECTED[name]
    if (expected === 'no continuous latents') {
      expect(() => potentialEnergy(model.program(), undefined, { compile: true })).toThrow('no continuous latent sites')
      return
    }
    const compiled = potentialEnergy(model.program(), undefined, { compile: true })
    const ordinary = potentialEnergy(model.program(), undefined)
    // The far points come between near ones, so that a replay follows a call that fell back.
    const all = points(compiled.dim)
    for (const x of [...all, ...all.slice(0, 3)]) expect(at(compiled, x)).toEqual(at(ordinary, x))
    const report = compiled.logDensity.compileReport?.()
    expect(report).toMatchObject({ state: expected })
    if (expected === 'compiled') expect(report?.replayed).toBeGreaterThan(0)
  })
})
