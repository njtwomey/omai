// What the tape of a variational method says its numbers are: `svi/elbo` is described from the `bound` of the registry entries it is
// made of (a point-mass guide's number is the log joint at the mode, not a bound; the importance-weighted estimators report the
// K-sample bound), `svi/loss` is minus `svi/elbo`, and `svi/surrogate` is the value of the surrogate loss whose gradient is
// followed, which is not minus the ELBO for the doubly reparameterised estimator.
import { describe, expect, it } from 'vitest'
import { normal } from '../../../dists/index.ts'
import { Log, metricSeries, session } from '../../../trace/index.ts'
import { type Model, observe, sample } from '../../primitives.ts'
import { stickingTheLandingMethod } from './svi-extra-methods.ts'
import { sviMethod } from './svi-method.ts'

// m ~ N(0, 1), y = 2 observed with unit noise.
const model: Model = () => {
  const m = sample('m', normal(0, 1))
  observe('y', normal(m, 1), 2)
}

const described = (path: 'svi/elbo' | 'svi/loss' | 'svi/surrogate', config: Record<string, string>): string => {
  const s = session(sviMethod(model), { steps: 1, mode: 'eager', config })
  const source = s.contract[path]
  return source === undefined ? '' : source.description
}

describe('the description of svi/elbo', () => {
  it('says that the point-mass guide fits the log joint at the mode and that it is not a bound', () => {
    const text = described('svi/elbo', { guide: 'autoDelta' })
    expect(text).toMatch(/autoDelta fit, which is not a bound on the log evidence/)
    expect(text).toMatch(/log joint at the mode/)
    expect(described('svi/elbo', { guide: 'autoLaplace' })).toMatch(/not a bound/)
  })

  it('says a lower bound for the plain, mean-field and enumerating estimators on a guide that is one', () => {
    for (const elbo of ['trace', 'traceMeanField'])
      expect(described('svi/elbo', { guide: 'autoNormal', elbo })).toMatch(/lower bound on the log evidence/)
    expect(described('svi/elbo', { guide: 'autoNormal', elbo: 'trace' })).toMatch(
      /^trace estimator: an estimate of a lower bound/,
    )
  })

  it('names the K-sample bound for the importance-weighted estimator, which is not the ELBO of the guide', () => {
    expect(described('svi/elbo', { guide: 'autoNormal', elbo: 'importanceWeighted' })).toMatch(/K-sample/)
  })

  it('says a surrogate for the estimators that follow one, and where its value is', () => {
    const s = session(stickingTheLandingMethod(model), { steps: 1, mode: 'eager', config: { estimator: 'dreg' } })
    expect(s.contract['svi/elbo']?.description).toMatch(/surrogate loss, whose value is svi\/surrogate/)
    expect(s.contract['svi/surrogate']).toBeDefined()
  })

  it('says that svi/loss is minus svi/elbo and not the surrogate', () => {
    expect(described('svi/loss', {})).toMatch(/minus svi\/elbo/)
    expect(described('svi/loss', {})).toMatch(/svi\/surrogate is/)
  })
})

describe('svi/surrogate', () => {
  const run = (estimator: string): { loss: readonly number[]; surrogate: readonly number[] } => {
    const method = stickingTheLandingMethod(model)
    const s = session(method, {
      steps: 5,
      mode: 'eager',
      config: { estimator, numParticles: 3 },
      logs: { 'svi/loss': Log(), 'svi/surrogate': Log() },
    })
    return {
      loss: metricSeries(s.run(), 'svi/loss').values,
      surrogate: metricSeries(s.run(), 'svi/surrogate').values,
    }
  }

  it('is minus the ELBO for sticking the landing, whose surrogate has the ELBO as its value', () => {
    const { loss, surrogate } = run('stl')
    expect(surrogate).toHaveLength(5)
    for (const [i, v] of surrogate.entries()) expect(Math.abs(v - (loss[i] ?? Number.NaN))).toBeLessThan(1e-12)
  })

  it('differs from minus the bound for the doubly reparameterised estimator, whose surrogate is not the bound', () => {
    const { loss, surrogate } = run('dreg')
    expect(surrogate).toHaveLength(5)
    expect(surrogate.some((v, i) => Math.abs(v - (loss[i] ?? Number.NaN)) > 1e-3)).toBe(true)
  })

  it('is not logged unless asked for, so the default tape keeps its paths', () => {
    const s = session(sviMethod(model), { steps: 3, mode: 'eager' })
    expect(metricSeries(s.run(), 'svi/surrogate').values).toHaveLength(0)
    expect(metricSeries(s.run(), 'svi/loss').values).toHaveLength(3)
  })
})
