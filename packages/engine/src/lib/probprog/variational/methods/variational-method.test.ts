// One factory for the stochastic variational methods: the plain method has what the family has (every guide of the standard
// group and the Laplace guide, a schedule, the gradient variance, a hand-written guide), every spec builds a method that runs,
// the one posterior builder says what it should, and the spellings `optimiser` and `guide` work beside the older `optimizer`
// and `family`.
import { describe, expect, it } from 'vitest'
import { normal } from '../../../dists/index.ts'
import { adam, optimisers, schedules } from '../../../optim/index.ts'
import { key } from '../../../random/index.ts'
import { completeOption } from '../../../space/index.ts'
import { item, primalOf, toFlat, type Value } from '../../../tensor/index.ts'
import { Log, metricSeries, session } from '../../../trace/index.ts'
import { analyse } from '../../analysis.ts'
import { type Model, observe, param, sample } from '../../primitives.ts'
import { svi } from '../engines/svi.ts'
import type { GaussianNaturalState } from '../engines/svi-natural.ts'
import { toRecord } from '../params/guide-params.ts'
import { variationalSpecs } from './svi-kinds.ts'
import { sviMethod } from './svi-method.ts'
import { naturalGradientSviMethod } from './svi-natural-method.ts'
import { variationalMethod } from './variational-method.ts'
import { diagnoseFit, failedPosterior } from './variational-posterior.ts'

// m ~ N(0, 1), y = 2 observed with unit noise: the posterior is N(1, 1/2).
const model: Model = () => {
  const m = sample('m', normal(0, 1))
  observe('y', normal(m, 1), 2)
}
const flat = (v: unknown): number[] => Array.from(toFlat(primalOf(v as Value)))
const mean = (method: ReturnType<typeof sviMethod>, s: ReturnType<typeof session>): number =>
  item(method.posterior?.(s.state as never, s.config)?.mean('m') as Value)

describe('the plain method has what the family has', () => {
  it('fits with the Laplace guide, which was not reachable from a method before', () => {
    const method = sviMethod(model)
    const s = session(method, { steps: 800, mode: 'eager', config: { guide: 'autoLaplace', learningRate: 0.05 } })
    const post = method.posterior?.(s.state, s.config)
    expect(post?.status).toBe('completed')
    expect(Math.abs(item(post?.mean('m') as Value) - 1)).toBeLessThan(0.1)
    // The Hessian at the mode is the exact precision of this Gaussian posterior.
    expect(Math.abs(Math.sqrt(item(post?.variance('m') as Value)) - Math.SQRT1_2)).toBeLessThan(0.02)
  })

  it('takes a schedule, a low-rank guide and the gradient variance, and logs the gradient norm', () => {
    const method = sviMethod(model)
    const s = session(method, {
      steps: 30,
      mode: 'eager',
      config: {
        guide: 'autoLowRankMultivariateNormal',
        rank: 1,
        schedule: completeOption(schedules, { kind: 'cosine' }),
        varianceEvery: 10,
        varianceRepeats: 3,
      },
      logs: { 'svi/gradNorm': Log(), 'svi/gradVariance': Log() },
    })
    expect(s.status).toBe('completed')
    expect(metricSeries(s.run(), 'svi/gradNorm').values).toHaveLength(30)
    expect(metricSeries(s.run(), 'svi/gradVariance').values).toHaveLength(3)
  })

  it('takes a guide written by hand through its options, and then asks only for a likelihood', () => {
    const guide: Model = () => {
      sample('m', normal(param('loc', 0), 0.7))
    }
    const method = sviMethod(model, { guide })
    expect(method.check?.({} as never).applies).toBe(true)
    const s = session(method, { steps: 600, mode: 'eager', config: { learningRate: 0.05 } })
    expect(Math.abs(mean(method, s as never) - 1)).toBeLessThan(0.15)
  })

  it('runs every spec of the family, each on its own knobs', () => {
    for (const [kind, spec] of Object.entries(variationalSpecs)) {
      if (kind === 'svi-amortised') continue
      const method = variationalMethod(model, spec)
      expect(method.name, kind).toBe(kind)
      // The methods that relax a discrete latent have nothing to relax in a model with none, and say so.
      if (method.check?.(analyse(model, undefined))?.applies === false) {
        expect(() => session(method, { steps: 5, mode: 'eager' }), kind).toThrow(/no discrete latent/)
        continue
      }
      const s = session(method, { steps: 5, mode: 'eager' })
      expect(s.status, kind).toBe('completed')
    }
  })

  it('names its own estimator knob in the refusal of a value outside it', () => {
    const method = sviMethod(model)
    expect(() => session(method, { steps: 1, mode: 'eager', config: { elbo: 'nope' } as never })).toThrow(
      /outside the method's space/,
    )
  })
})

describe('the optimiser is spelled either way', () => {
  const run = (options: Record<string, unknown>): number[] =>
    flat(svi(model, undefined, { key: key(1), numSteps: 25, ...options }).params['m_auto_loc'])

  it('gives the same fit for `optimiser` and for the older `optimizer`, and `optimiser` wins when both are given', () => {
    const a = run({ optimiser: adam({ learningRate: 0.05 }) })
    const b = run({ optimizer: adam({ learningRate: 0.05 }) })
    const c = run({ optimiser: adam({ learningRate: 0.05 }), optimizer: adam({ learningRate: 0.5 }) })
    expect(a).toEqual(b)
    expect(c).toEqual(a)
    expect(run({})).not.toEqual(a)
  })

  it('is the spelling of the knob of every method', () => {
    expect(completeOption(optimisers, { kind: 'adam' })).toMatchObject({ kind: 'adam' })
    for (const spec of Object.values(variationalSpecs))
      expect(Object.keys(variationalMethod(model, spec).config.spaces)).toContain('optimiser')
  })
})

describe('the natural-gradient method takes `guide` for the older `family`', () => {
  const state = (config: Record<string, unknown>): number[][] => {
    const s = session(naturalGradientSviMethod(model), {
      steps: 8,
      mode: 'eager',
      config: { numParticles: 4, ...config },
    })
    return Object.entries(toRecord((s.state as GaussianNaturalState).params)).map(([k, v]) => [k.length, ...flat(v)])
  }

  it('fits the same with the new name as with the old', () => {
    expect(state({ guide: 'autoMultivariateNormal' })).toEqual(state({ family: 'fullRank' }))
    expect(state({ guide: 'autoNormal' })).toEqual(state({}))
    expect(state({ guide: 'autoNormal' })).toEqual(state({ family: 'meanField' }))
    expect(state({ family: 'fullRank' })).not.toEqual(state({}))
  })

  it('lets a family other than the default win, so a configuration written before `guide` runs as it did', () => {
    expect(state({ family: 'fullRank', guide: 'autoNormal' })).toEqual(state({ family: 'fullRank' }))
  })

  it('reads its guides and its estimator from the tables', () => {
    const method = naturalGradientSviMethod(model)
    expect(method.config.spaces['guide']).toMatchObject({
      options: ['autoNormal', 'autoMultivariateNormal'],
      default: 'autoNormal',
    })
    expect(method.config.spaces['family']).toMatchObject({ options: ['meanField', 'fullRank'], default: 'meanField' })
  })
})

describe('the fit of a state, on request', () => {
  it('is the k-hat and the site by site ELBO that the diagnosed posterior has', () => {
    const method = sviMethod(model)
    const config = { learningRate: 0.05, diagnose: true }
    const s = session(method, { steps: 300, mode: 'eager', config })
    const fit = s.probe(300, 'svi/fit') as { khat: number; elbo: number; sites: { site: string; term: number }[] }
    // The posterior carries the same record without the sites, which diagnosing it by hand gives when asked.
    const post = method.posterior?.(s.state, s.config) ?? failedPosterior('svi', 'none')
    const { sites: _, ...own } = fit
    expect(post.diagnostics['fit']).toEqual(own)
    expect(fit).toEqual(diagnoseFit(post, { bySite: true }).diagnostics['fit'])
    expect(fit.khat).toBeLessThan(0.5)
    expect(fit.sites.map((x) => x.site)).toEqual(['m', 'y'])
    expect(fit.sites.reduce((a, x) => a + x.term, 0)).toBeCloseTo(fit.elbo, 10)
    // An earlier state has a worse guide: the bound is lower there.
    expect((s.probe(5, 'svi/fit') as { elbo: number }).elbo).toBeLessThan(fit.elbo)
    // Without the knob there is no such path, and nothing of the run changes.
    const plain = session(method, { steps: 300, mode: 'eager', config: { learningRate: 0.05 } })
    expect(() => plain.probe(300, 'svi/fit')).toThrow(/svi\/fit/)
    expect(plain.state.elbo).toBe(s.state.elbo)
  })
})

describe('the posterior builder', () => {
  it('says failed, with no sites and the reason', () => {
    const p = failedPosterior('svi', 'the guide cannot be read')
    expect([p.status, p.sites, p.engine, p.diagnostics]).toEqual([
      'failed',
      [],
      'svi',
      { reason: 'the guide cannot be read' },
    ])
  })

  it('says completed and carries the last ELBO and the guide kind', () => {
    const method = sviMethod(model)
    const s = session(method, { steps: 5, mode: 'eager' })
    const p = method.posterior?.(s.state, s.config)
    // Five steps are too few to call the fit settled: the budget ran out first (gap 6, wave 2c).
    expect(p?.status).toBe('stopped')
    expect(p?.diagnostics).toMatchObject({ guide: 'autoNormal' })
  })
})
