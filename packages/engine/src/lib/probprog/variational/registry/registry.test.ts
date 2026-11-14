// The registry of the variational family: the three tables hold what the code has, every entry is well formed and builds what
// it says, the selections reproduce the lists the methods used to keep by hand, and every entry is reachable from a method kind
// while every kind reads only entries that exist.
import { describe, expect, it } from 'vitest'
import { bernoulli, normal } from '../../../dists/index.ts'
import { defaults, dict, int } from '../../../space/index.ts'
import { add } from '../../../tensor/index.ts'
import { analyse } from '../../analysis.ts'
import * as probprog from '../../index.ts'
import { methodKinds } from '../../inference/models.ts'
import { type Model, observe, sample } from '../../primitives.ts'
import { type registryUse, sviExtraKinds, variationalKinds, variationalSpecs } from '../methods/svi-kinds.ts'
import { sviKnobs } from '../methods/svi-method.ts'
import { variationalKnobs } from '../methods/variational-method.ts'
import { defineEstimator, defineGuide, defineInit, defineTable, exposeKnobs } from './define.ts'
import { estimators } from './estimators.ts'
import { guideMakers, guides, selectGuides } from './guides.ts'
import { inits } from './inits.ts'
import { guideKnobNames, guideKnobs, initKnob } from './knobs.ts'

const continuous: Model = () => {
  const m = sample('m', normal(0, 1))
  observe('y', normal(m, 1), 2)
}
const withDiscrete: Model = () => {
  const m = sample('m', normal(0, 1))
  const z = sample('z', bernoulli({ probs: 0.4 }))
  observe('y', normal(add(m, z), 1), 2)
}
const names = (xs: readonly { readonly name: string }[]): string[] => xs.map((x) => x.name)
const verdict = { applies: true, reason: 'any model', missing: [] as string[] }

describe('the tables', () => {
  it('hold the estimators, guides and initialisations the library has, in order', () => {
    expect(estimators.names).toEqual([
      'trace',
      'traceMeanField',
      'importanceWeighted',
      'renyi',
      'traceGraph',
      'traceEnum',
      'stl',
      'dreg',
      'forwardKl',
      'cubo',
      'fDivergence',
      'tailAdaptive',
      'traceDiscrete',
      'vimco',
      'relaxed',
      'straightThrough',
    ])
    expect(guides.names).toEqual([
      'autoNormal',
      'autoMultivariateNormal',
      'autoLowRankMultivariateNormal',
      'autoDelta',
      'autoIafNormal',
      'autoFlowNormal',
      'autoStructured',
      'autoMixtureNormal',
      'autoLaplace',
      'amortised',
      'autoDiscrete',
      'autoMafNormal',
      'autoSplineFlowNormal',
      'autoSemiImplicit',
      'autoHierarchical',
    ])
    expect(inits.names).toEqual(['random', 'laplace', 'median', 'mean', 'prior'])
  })

  it('name an unknown entry with the names that exist', () => {
    expect(() => estimators.get('nope')).toThrow(/no estimator called 'nope' \(known: trace, /)
    expect(() => guides.get('nope')).toThrow(/no guide called 'nope'/)
    expect(() => inits.get('nope')).toThrow(/no init called 'nope'/)
  })

  it('declare what the objective is, so the tape never calls a non-bound a bound', () => {
    const bounds = Object.fromEntries(
      estimators.entries.map((e) => [e.name, typeof e.bound === 'function' ? 'by knob' : e.bound]),
    )
    expect(bounds).toEqual({
      trace: 'lower',
      traceMeanField: 'lower',
      importanceWeighted: 'lower',
      renyi: 'by knob',
      traceGraph: 'lower',
      traceEnum: 'lower',
      stl: 'surrogate',
      dreg: 'surrogate',
      forwardKl: 'none',
      cubo: 'upper',
      fDivergence: 'none',
      tailAdaptive: 'surrogate',
      traceDiscrete: 'lower',
      vimco: 'lower',
      // The relaxed model is another model: its ELBO is a bound on its own evidence and not on the original one.
      relaxed: 'none',
      // The draws are exactly hard and scored under the discrete densities: the value is the discrete guide's ELBO.
      straightThrough: 'lower',
    })
    const renyi = estimators.get('renyi').bound
    expect(typeof renyi === 'function' && [renyi({ alpha: -1 }), renyi({ alpha: 0 }), renyi({ alpha: 0.5 })]).toEqual([
      'upper',
      'lower',
      'lower',
    ])
    expect(guides.get('autoDelta').bound).toBe('none')
    // The mixture guide scores the density of its mixture, so its objective is a lower bound (it was measured above the log
    // evidence by about ln K while it scored the joint of component and latent).
    expect(guides.get('autoMixtureNormal').bound).toBe('lower')
    expect(guides.get('autoMixtureNormal').note).toBeUndefined()
  })

  it('say how each estimator and guide treats discrete latents', () => {
    expect(Object.fromEntries(estimators.entries.map((e) => [e.name, e.discrete]))).toEqual({
      trace: 'score',
      traceMeanField: 'enumerate',
      importanceWeighted: 'none',
      renyi: 'none',
      traceGraph: 'score',
      traceEnum: 'enumerate',
      stl: 'none',
      dreg: 'none',
      forwardKl: 'score',
      cubo: 'none',
      fDivergence: 'none',
      tailAdaptive: 'none',
      traceDiscrete: 'enumerate',
      vimco: 'score',
      relaxed: 'relaxed',
      straightThrough: 'relaxed',
    })
    expect(guides.get('autoDiscrete').discrete).toBe('score')
    expect(guides.get('autoMixtureNormal').discrete).toBe('enumerate')
    expect(guides.get('autoNormal').discrete).toBe('none')
  })

  it('make every estimator at the defaults of its knobs, as the function the entry names', () => {
    for (const e of estimators.entries) {
      const made = e.make(defaults(e.knobs) as Record<string, never>)
      expect(
        typeof (probprog as unknown as Record<string, unknown>)[e.factory],
        `${e.name}: factory ${e.factory}`,
      ).toBe('function')
      expect(made.name, e.name).toBe(e.factory)
    }
  })

  it('make every automatic guide at the defaults of its knobs, of the kind its name says', () => {
    for (const g of guides.entries.filter((x) => x.needs.length === 0)) {
      const made = g.make(continuous, defaults(g.knobs) as Record<string, never>) as { readonly kind: string }
      expect(made.kind, g.name).toBe(g.name)
      expect(guideMakers[g.name], g.name).toBeDefined()
    }
    expect(guideMakers['amortised']).toBeUndefined()
    expect(() => guides.get('amortised').make(continuous, {})).toThrow(
      /amortisedSviMethod\(model, \{ sites, input \}\)/,
    )
  })

  it('give the verdict of the checks on a model: the latents the methods need, discrete ones included', () => {
    const program = analyse(continuous, undefined)
    const discrete = analyse(withDiscrete, undefined)
    // The relaxations need a discrete latent to relax, and the hierarchical guide a global and a local latent: a model with none is
    // refused, with the reason.
    const refused = ['relaxed', 'straightThrough', 'autoHierarchical']
    for (const e of [...estimators.entries, ...guides.entries, ...inits.entries])
      expect(e.check(program).applies, e.name).toBe(!refused.includes(e.name))
    expect(estimators.get('relaxed').check(program).reason).toMatch(/no discrete latent/)
    expect(guides.get('autoHierarchical').check(program).reason).toMatch(/no hierarchy/)
    expect(estimators.get('trace').check(discrete).applies).toBe(true)
    // The closed-form mean field sums the discrete latents out (it used to refuse such a model).
    expect(estimators.get('traceMeanField').check(discrete).applies).toBe(true)
    // The discrete guide and the relaxations apply to a Bernoulli latent that the model reads as a number.
    expect(guides.get('autoDiscrete').check(discrete).applies).toBe(true)
    expect(estimators.get('relaxed').check(discrete).applies).toBe(true)
    expect(estimators.get('vimco').check(discrete).applies).toBe(true)
  })
})

describe('the constructors', () => {
  const base = {
    summary: 'a thing',
    knobs: dict({}),
    check: () => verdict,
  }
  it('refuse a declaration that contradicts itself, when it is built', () => {
    const estimator = {
      ...base,
      name: 'mine',
      factory: 'traceElbo',
      bound: 'lower' as const,
      discrete: 'score' as const,
      reparameterised: false,
      make: () => probprog.traceElbo(),
    }
    expect(defineEstimator(estimator).table).toBe('estimator')
    expect(() => defineEstimator({ ...estimator, name: 'has space' })).toThrow(/a name is letters and digits/)
    expect(() => defineEstimator({ ...estimator, summary: ' ' })).toThrow(/needs a summary/)
    expect(() => defineEstimator({ ...estimator, reparameterised: true })).toThrow(
      /score-function terms and a requirement/,
    )
    expect(() => defineEstimator({ ...estimator, factory: '' })).toThrow(/name of its factory/)
    expect(() => defineEstimator({ ...estimator, knobs: dict({ n: int(1, 5, { default: 9 }) }) })).toThrow(
      /defaults of its knobs are not members/,
    )
    const guide = {
      ...base,
      name: 'mine',
      factory: 'autoNormal',
      bound: 'lower' as const,
      discrete: 'none' as const,
      reparameterised: true,
      groups: { standard: 0 },
      needs: [],
      starts: [],
      make: (m: Model) => probprog.autoNormal(m),
    }
    expect(defineGuide(guide).table).toBe('guide')
    expect(() => defineGuide({ ...guide, groups: {} })).toThrow(/no group/)
    expect(() => defineGuide({ ...guide, discrete: 'enumerate' })).toThrow(
      /discrete sites has no reparameterised draws/,
    )
    expect(defineInit({ ...base, name: 'mine', start: () => undefined }).table).toBe('init')
  })

  it('freeze an entry, and refuse two entries of one name in a table', () => {
    const entry = defineInit({ ...base, name: 'mine', start: () => undefined })
    expect(Object.isFrozen(entry)).toBe(true)
    expect(() => defineTable('init', [entry, entry])).toThrow(/two entries are named 'mine'/)
  })

  it('offer the knobs of an entry to a method with its own default, and refuse a knob the entry does not have', () => {
    const knobs = exposeKnobs(estimators.get('traceGraph'), ['numParticles', 'baseline'], {
      numParticles: { default: 2 },
    })
    expect(Object.keys(knobs)).toEqual(['numParticles', 'baseline'])
    expect(knobs['numParticles']).toMatchObject({ kind: 'int', default: 2 })
    expect(estimators.get('traceGraph').knobs.spaces['numParticles']).toMatchObject({ default: 1 })
    expect(() => exposeKnobs(estimators.get('trace'), ['alpha'])).toThrow(/has no knob 'alpha'/)
  })
})

describe('the guide knobs and the selections', () => {
  it('are the union of the knobs of the automatic guides, in the order the methods have always had them', () => {
    expect(guideKnobNames).toEqual([
      'guide',
      'rank',
      'numFlows',
      'flow',
      'dependencies',
      'within',
      'components',
      'bins',
      'splineBound',
      'mixing',
      'inner',
      'mixingScale',
    ])
    expect(Object.keys(guideKnobs(['autoNormal']))).toEqual([...guideKnobNames])
    expect(guideKnobs(['autoMixtureNormal'])['guide']).toMatchObject({ default: 'autoMixtureNormal' })
    expect(initKnob['init']).toMatchObject({
      options: ['random', 'laplace', 'median', 'mean', 'prior'],
      default: 'random',
    })
  })

  it('reproduce the five lists that were kept by hand', () => {
    expect(names(selectGuides({ groups: ['standard'] }))).toEqual([
      'autoNormal',
      'autoMultivariateNormal',
      'autoLowRankMultivariateNormal',
      'autoDelta',
      'autoIafNormal',
    ])
    expect(names(selectGuides({ groups: ['standard'], where: (g) => g.bound !== 'none' }))).toEqual([
      'autoNormal',
      'autoMultivariateNormal',
      'autoLowRankMultivariateNormal',
      'autoIafNormal',
    ])
    expect(names(selectGuides({ groups: ['structured'] }))).toEqual([
      'autoStructured',
      'autoMultivariateNormal',
      'autoLowRankMultivariateNormal',
      'autoFlowNormal',
      'autoIafNormal',
      'autoNormal',
      'autoMafNormal',
      'autoSplineFlowNormal',
      'autoHierarchical',
    ])
    expect(names(selectGuides({ groups: ['mixture'] }))).toEqual(['autoMixtureNormal'])
    expect(names(selectGuides({ groups: ['semiImplicit'] }))).toEqual(['autoSemiImplicit'])
    expect(names(selectGuides({ groups: ['standard', 'laplace'], first: 'autoDelta' }))[0]).toBe('autoDelta')
    expect(() => selectGuides({ groups: ['nope'] })).toThrow(/no guide in the groups nope/)
  })

  it('start only the guides that list the start, and name the natural-gradient families', () => {
    expect(guides.entries.filter((g) => g.starts.includes('laplace')).map((g) => g.name)).toEqual([
      'autoNormal',
      'autoMultivariateNormal',
      'autoLowRankMultivariateNormal',
      'autoDelta',
      'autoIafNormal',
      'autoStructured',
    ])
    expect(guides.entries.filter((g) => g.naturalFamily !== undefined).map((g) => [g.name, g.naturalFamily])).toEqual([
      ['autoNormal', 'meanField'],
      ['autoMultivariateNormal', 'fullRank'],
    ])
  })
})

describe('the method kinds and the tables', () => {
  it('reach every entry of every table from some kind', () => {
    const used = (pick: (u: ReturnType<typeof registryUse>) => readonly string[]): Set<string> =>
      new Set(Object.values(variationalKinds).flatMap((u) => [...pick(u)]))
    expect([...used((u) => u.guides)].sort()).toEqual([...guides.names].sort())
    expect([...used((u) => u.estimators)].sort()).toEqual([...estimators.names].sort())
    expect([...used((u) => u.inits)].sort()).toEqual([...inits.names].sort())
  })

  it('read, in every kind, only entries that are in a table', () => {
    for (const [kind, use] of Object.entries(variationalKinds)) {
      for (const g of use.guides) expect(guides.has(g), `${kind}: guide ${g}`).toBe(true)
      for (const e of use.estimators) expect(estimators.has(e), `${kind}: estimator ${e}`).toBe(true)
      for (const i of use.inits) expect(inits.has(i), `${kind}: init ${i}`).toBe(true)
    }
  })

  it('describe every variational kind of methodKinds, and only the amortised method is not one', () => {
    const kinds = ['svi', 'laplace', ...Object.keys(sviExtraKinds)]
    for (const kind of kinds) {
      expect(methodKinds[kind], kind).toBeDefined()
      expect(variationalKinds[kind], kind).toBeDefined()
    }
    expect(Object.keys(variationalKinds).filter((k) => methodKinds[k] === undefined)).toEqual(['svi-amortised'])
    expect(Object.keys(variationalSpecs).filter((k) => methodKinds[k] === undefined)).toEqual(['svi-amortised'])
  })

  it('build the space of every spec, with the guide knob first and the optimiser knobs last', () => {
    for (const [kind, spec] of Object.entries(variationalSpecs)) {
      const keys = Object.keys(variationalKnobs(spec).spaces)
      expect(keys.slice(-6), kind).toEqual([
        'optimiser',
        'schedule',
        'learningRate',
        'tol',
        'varianceEvery',
        'varianceRepeats',
      ])
      if (kind !== 'svi-amortised') expect(keys[0], kind).toBe('guide')
    }
  })

  it('keep every knob the plain method had, with the same definition, and add the ones of the family', () => {
    const spaces = sviKnobs.spaces
    expect(spaces['guide']).toMatchObject({
      default: 'autoNormal',
      label: 'guide',
      description: 'the variational family',
    })
    expect((spaces['guide'] as unknown as { options: string[] }).options.slice(0, 2)).toEqual([
      'autoNormal',
      'autoMultivariateNormal',
    ])
    expect(spaces['elbo']).toEqual({
      kind: 'choice',
      options: ['trace', 'traceMeanField', 'importanceWeighted'],
      default: 'trace',
      label: 'ELBO estimator',
    })
    expect(spaces['numParticles']).toEqual({
      kind: 'int',
      low: 1,
      high: 256,
      default: 1,
      label: 'particles',
      description: expect.stringMatching(
        /^draws of the guide per estimate; with `importanceWeighted` the K of the K-sample bound/,
      ),
    })
    expect(spaces['learningRate']).toMatchObject({ kind: 'real', low: 1e-5, high: 1, log: true, default: 0.01 })
    expect(spaces['tol']).toMatchObject({ kind: 'real', default: 0 })
    for (const gained of [
      'schedule',
      'varianceEvery',
      'varianceRepeats',
      'rank',
      'numFlows',
      'flow',
      'dependencies',
      'within',
      'components',
    ])
      expect(spaces[gained], gained).toBeDefined()
  })

  it('refuse a spec whose estimator knob does not match the entries it picks', () => {
    const spec = variationalSpecs['svi-stl']
    if (spec === undefined) throw new Error('no spec')
    expect(() => variationalKnobs({ ...spec, knobs: {} })).toThrow(/must be a choice of stl, dreg/)
    expect(() => variationalKnobs({ ...spec, estimator: 'nope' })).toThrow(/no estimator called 'nope'/)
    expect(() => variationalKnobs({ ...spec, guides: { groups: ['standard'], first: 'autoFlowNormal' } })).toThrow(
      /is not among the ones selected/,
    )
  })
})
