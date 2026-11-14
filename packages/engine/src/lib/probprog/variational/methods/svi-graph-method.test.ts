import { describe, expect, it } from 'vitest'
import {
  beliefOf,
  compileGraph,
  defaultOperators,
  partitionGraph,
  randomLocalStart,
  stochasticVmpAlgorithm,
  vmpAlgorithm,
} from '../../../message-passing/index.ts'
import { key, normal } from '../../../random/index.ts'
import { add, full, mul, toArray, toFlat } from '../../../tensor/index.ts'
import { Log, runAlgorithm, session } from '../../../trace/index.ts'
import { analysisOf, methodKinds, vmpSpecMethod } from '../../inference/index.ts'
import * as d from '../../model/dists/index.ts'
import { defineModel, toFactorGraph } from '../../model/index.ts'
import { benchmarkModels, ldaLite } from '../../models/index.ts'
import type { Posterior } from '../../posterior.ts'
import { graphSviMethod } from './svi-graph-method.ts'
import { sviExtraKinds, variationalKinds } from './svi-kinds.ts'

const meanOf = (p: Posterior | undefined, site: string): number[] => toFlat(p?.mean(site) as never)
const varianceOf = (p: Posterior | undefined, site: string): number[] => toFlat(p?.variance(site) as never)

const verdictOf = (name: string) => {
  const m = benchmarkModels().find((x) => x.name === name)
  if (m === undefined) throw new Error(`no benchmark model ${name}`)
  return graphSviMethod(m.bound()).check?.(analysisOf(m.bound())) as ReturnType<
    NonNullable<ReturnType<typeof graphSviMethod>['check']>
  >
}

describe('svi-graph: what it accepts and why it refuses', () => {
  it('is a kind of methodKinds and of variationalKinds, with no table entry of its own', () => {
    expect(Object.keys(sviExtraKinds)).toContain('svi-graph')
    expect(typeof methodKinds['svi-graph']).toBe('function')
    expect(variationalKinds['svi-graph']).toEqual({ guides: [], estimators: [], inits: [] })
  })

  it('accepts the conjugate models, the regressions with a link bound, the mixtures and the topic model', () => {
    const accepted = [
      'beta-bernoulli',
      'normal-normal',
      'gamma-poisson',
      'logistic-regression',
      'probit-regression',
      'gaussian-mixture',
      'trueskill-three-players',
      'lda-lite',
      'item-response-scoring',
      'stick-breaking-mixture',
      'clutter-problem',
    ]
    for (const name of accepted) expect(verdictOf(name).applies, name).toBe(true)
    const refused = benchmarkModels()
      .map((m) => m.name)
      .filter((n) => !accepted.includes(n))
    expect(refused.length).toBe(16)
    for (const name of refused) expect(verdictOf(name).applies, name).toBe(false)
  })

  const pinned: readonly (readonly [string, string])[] = [
    ['poisson-regression', 'the factor factor:k[0] (likelihood-site) has only a numeric variational rule'],
    ['eight-schools-centred', 'the factor factor:tau#0 (prior-site) has only a numeric variational rule'],
    ['gaussian-mixture-ordered', 'the factor factor:mu#1[0] (greater-than) has no variational message rule'],
    ['bayesian-neural-network', 'the factor factor:y#0[0] (apply) has only a numeric variational rule'],
    ['funnel-centred', 'the model has no observed node: it is a density with no data'],
    ['ar1-state-space', "the recurrence 'x' (a scan of normal states read by 'y') ties each step to the one before"],
    ['bimodal', 'the model has no observed node: it is a density with no data'],
    ['gaussian-process-regression', 'the factor graph does not compile'],
  ]
  for (const [name, text] of pinned)
    it(`${name}: ${text.slice(0, 60)}`, () => {
      const v = verdictOf(name)
      expect(v.applies).toBe(false)
      expect(v.reason).toContain(text)
      expect(v.hint).toBe('use svi (a guide on the unconstrained scale) or svi-natural')
    })

  it('refuses a program with the reason', () => {
    const v = graphSviMethod(() => undefined).check?.(analysisOf(() => undefined))
    expect(v?.applies).toBe(false)
    expect(v?.reason).toContain('closure program has no factor graph')
  })
})

// A Gaussian hierarchy: a global mean, an effect per group, three observations per group.
const GROUPS = 10
const PER = 3
const hierarchy = defineModel('hierarchy', (b) => {
  const group = b.range('group')
  const obs = b.range('obs')
  const mu = b.latent('mu', d.normal(0, 4))
  const theta = b.latent('theta', d.normal(mu, 0.8), { dims: [group] })
  b.observe('y', d.normal(theta, 0.5), b.data('y', { dims: [group, obs] }))
})
const rows = toArray(
  add(1, add(mul(normal(key(22), [GROUPS, 1]), 0.7), mul(normal(key(21), [GROUPS, PER]), 0.5))),
) as number[][]

describe('svi-graph on a Gaussian hierarchy (a global mean, an effect per group)', () => {
  const bound = hierarchy.bind({ y: rows })
  const batch = vmpSpecMethod(bound, { plates: 'expand' })
  const sb = session(batch, { steps: 300, mode: 'eager' })
  const pb = batch.posterior?.(sb.state, sb.config)
  // natural parameters of the global belief: precision and precision times the mean
  const natural = (p: NonNullable<typeof pb>, site: string, i = 0): [number, number] => {
    const mean = toFlat(p.mean(site))[i] as number
    const variance = toFlat(p.variance(site))[i] as number
    return [mean / variance, 1 / variance]
  }

  it('compiles with the groups as rows and the mean as the one global', () => {
    const m = graphSviMethod(bound)
    const v = m.check?.(analysisOf(bound))
    expect(v?.applies).toBe(true)
    expect(v?.reason).toContain(`${GROUPS} rows over the plate group, 1 global variables`)
  })

  it('on minibatches of 3 groups the global natural parameters converge to the batch fixed point (within 2%)', () => {
    const m = graphSviMethod(bound)
    const s = session(m, { steps: 3000, mode: 'eager', config: { batch: 3, localSweeps: 1, kappa: 0.8, elboEvery: 0 } })
    const p = m.posterior?.(s.state, s.config)
    const a = natural(p as never, 'mu')
    const b = natural(pb as never, 'mu')
    expect(Math.abs(a[0] / b[0] - 1)).toBeLessThan(0.02)
    expect(Math.abs(a[1] / b[1] - 1)).toBeLessThan(0.02)
    // every group's effect is there, and the means are the batch ones to within the same noise
    for (let j = 0; j < GROUPS; j++)
      expect(Math.abs((meanOf(p, 'theta')[j] as number) - (meanOf(pb, 'theta')[j] as number))).toBeLessThan(0.03)
    expect(p?.logEvidence?.method).toBe('elbo')
  })

  it('the global mean is the exact mean of the posterior (a Gaussian: mean field has the right mean and a narrow spread)', () => {
    const m = graphSviMethod(bound)
    const s = session(m, {
      steps: 400,
      mode: 'eager',
      config: { batch: 0, schedule: 'unit', localSweeps: 1, tol: 1e-12 },
    })
    const p = m.posterior?.(s.state, s.config)
    // the thetas integrate out: each group's mean of observations has variance 0.8^2 + 0.5^2 / PER around mu
    const w = 1 / (0.64 + 0.25 / PER)
    const precision = 1 / 16 + GROUPS * w
    const means = rows.map((r) => r.reduce((x, y) => x + y, 0) / PER)
    const mean = (w * means.reduce((x, y) => x + y, 0)) / precision
    expect(meanOf(p, 'mu')[0]).toBeCloseTo(mean, 6)
    expect(varianceOf(p, 'mu')[0] as number).toBeLessThan(1 / precision)
    expect(s.status).toBe('converged')
  })

  it('logs the bound, the rate and the change on the tape', () => {
    const m = graphSviMethod(bound)
    const s = session(m, {
      steps: 40,
      mode: 'eager',
      config: { batch: 4, localSweeps: 2, elboEvery: 5 },
      logs: { 'svi/elbo': Log(), 'svi/loss': Log(), 'svi/rate': Log(), 'svi/globalChange': Log() },
    })
    expect(s.status).toBe('completed')
    const events = s.run().events.flatMap((e) => (e.type === 'metric' ? [e] : []))
    const names = new Set(events.map((e) => e.name))
    for (const p of ['svi/elbo', 'svi/loss', 'svi/rate', 'svi/globalChange']) expect(names.has(p), p).toBe(true)
    const elbo = events.filter((e) => e.name === 'svi/elbo')
    expect(elbo.length).toBeGreaterThanOrEqual(5)
    expect(elbo.every((e) => Number.isFinite(e.value as number))).toBe(true)
  })
})

describe('svi-graph on a Dirichlet, categorical, Gaussian mixture', () => {
  const N = 60
  const labels = toFlat(normal(key(12), [N])).map((v) => (v > 0 ? 1 : 0))
  const y = toFlat(
    add(
      mul(normal(key(11), [N]), 0.8),
      labels.map((l) => (l === 1 ? 2 : -2)),
    ),
  )
  const mixture = defineModel('dirichlet-mixture', (b) => {
    const row = b.range('row')
    const k = b.range('component', { size: 2 })
    const weights = b.latent('weights', d.dirichlet(full([2], 1.5)))
    const mu = b.latent('mu', d.normal(0, 3), { dims: [k] })
    const z = b.latent('z', d.categorical({ probs: weights }), { dims: [row] })
    b.observe('y', d.normal(mu.at(z), 0.8), b.data('y', { dims: [row] }))
  })
  const bound = mixture.bind({ y: Array.from(y) })
  const compiled = toFactorGraph(bound, { plates: 'expand', packScalars: false, conjugatePairs: false })
  const g = compileGraph(compiled.graph as never, defaultOperators())
  const globals = ['weights', 'mu[0]', 'mu[1]']
  const partition = partitionGraph(g, globals, { complete: true })
  const initial = randomLocalStart(g, partition, key(5))
  const natural = (state: { messages: readonly (readonly number[])[] }, name: string) => [
    ...beliefOf(g, state.messages, g.index.get(name) as number),
  ]

  // Batch coordinate ascent from the same start, as the batch algorithm in a custom order: the messages to the globals from every
  // factor (the M step from the starting responsibilities), then the local messages, repeated.
  const toGlobals = globals.flatMap((name) =>
    (g.variables[g.index.get(name) as number]?.edges ?? []).map(
      (e) => [g.edges[e]?.factor as number, g.edges[e]?.port as number] as [number, number],
    ),
  )
  const local = g.factors.flatMap((f) =>
    f.ports.flatMap((p, q): [number, number][] =>
      p.edge >= 0 && !globals.includes(g.variables[p.variable as number]?.name as string) ? [[f.index, q]] : [],
    ),
  )
  const cavi = runAlgorithm(
    vmpAlgorithm(g, {
      schedule: 'custom',
      order: [...toGlobals, ...local],
      tol: 1e-13,
      maxSweeps: 500,
      initial: [...initial],
    }),
    { maxSteps: 500 },
  )

  it('batch coordinate ascent from the random start finds the two clusters (the reference)', () => {
    expect(cavi.status).toBe('converged')
    const mu = [natural(cavi.state, 'mu[0]'), natural(cavi.state, 'mu[1]')].map(
      (n) => (n[0] as number) / (n[1] as number),
    )
    expect(Math.min(...mu)).toBeLessThan(-1.5)
    expect(Math.max(...mu)).toBeGreaterThan(1.5)
  })

  it('whole-data steps of rate one reach the same fixed point', () => {
    const r = runAlgorithm(
      stochasticVmpAlgorithm(g, {
        globals,
        complete: true,
        schedule: 'unit',
        localSweeps: 1,
        elboEvery: 0,
        initial: [...initial],
        tol: 1e-12,
      }),
      { maxSteps: 300, seed: 0 },
    )
    expect(r.status).toBe('converged')
    for (const name of globals) {
      const a = natural(r.state, name)
      const b = natural(cavi.state, name)
      for (const [i, v] of a.entries())
        expect(Math.abs(v - (b[i] as number)) / (1 + Math.abs(b[i] as number))).toBeLessThan(1e-6)
    }
  })

  it('on minibatches of 12 rows the global natural parameters are within 3% of the batch ones', () => {
    const r = runAlgorithm(
      stochasticVmpAlgorithm(g, {
        globals,
        complete: true,
        batch: 12,
        kappa: 0.8,
        localSweeps: 1,
        elboEvery: 0,
        initial: [...initial],
      }),
      { maxSteps: 3000, seed: 2 },
    )
    for (const name of globals) {
      const a = natural(r.state, name)
      const b = natural(cavi.state, name)
      for (const [i, v] of a.entries())
        expect(Math.abs(v - (b[i] as number)) / (1 + Math.abs(b[i] as number)), `${name}[${i}]`).toBeLessThan(0.03)
    }
  })

  it('as a method, the random start finds the clusters where the flat start stays on the symmetric point', () => {
    const run = (start: string) => {
      const m = graphSviMethod(bound)
      const s = session(m, { steps: 600, mode: 'eager', config: { batch: 15, localSweeps: 1, kappa: 0.8, start } })
      return meanOf(m.posterior?.(s.state, s.config), 'mu')
    }
    const random = run('random')
    expect(Math.min(...random)).toBeLessThan(-1.5)
    expect(Math.max(...random)).toBeGreaterThan(1.5)
    const flat = run('flat')
    expect(Math.abs((flat[0] as number) - (flat[1] as number))).toBeLessThan(0.5)
  })
})

describe('svi-graph on LDA-lite, against batch variational Bayes', () => {
  const bound = ldaLite.bound()
  const batch = vmpSpecMethod(bound, { plates: 'expand' })
  const sb = session(batch, { steps: 300, mode: 'eager' })
  const pb = batch.posterior?.(sb.state, sb.config)

  it('batch variational message passing converges on the corpus', () => {
    expect(sb.status).toBe('converged')
  })

  it('whole-data steps of rate one (flat start, as the batch run) reach batch VB, the phi and theta to 1e-6', () => {
    const m = graphSviMethod(bound)
    const s = session(m, {
      steps: 400,
      mode: 'eager',
      config: { batch: 0, schedule: 'unit', localSweeps: 1, start: 'flat', tol: 1e-12 },
    })
    const p = m.posterior?.(s.state, s.config)
    for (const site of ['phi', 'theta', 'z']) {
      const a = meanOf(p, site)
      const b = meanOf(pb, site)
      expect(a.length).toBe(b.length)
      for (const [i, v] of a.entries()) expect(Math.abs(v - (b[i] as number)), `${site}[${i}]`).toBeLessThan(1e-6)
    }
  })

  it('on minibatches of one document the topics are within 0.03 of batch VB', () => {
    const m = graphSviMethod(bound)
    const s = session(m, {
      steps: 3000,
      mode: 'eager',
      config: { batch: 1, localSweeps: 8, kappa: 0.8, start: 'flat', elboEvery: 0 },
    })
    const p = m.posterior?.(s.state, s.config)
    const a = meanOf(p, 'phi')
    const b = meanOf(pb, 'phi')
    for (const [i, v] of a.entries()) expect(Math.abs(v - (b[i] as number)), `phi[${i}]`).toBeLessThan(0.03)
  })
})

describe('svi-graph on a model whose latents are all global (no local variable: the observations are the rows)', () => {
  const sites: readonly (readonly [string, string])[] = [
    ['normal-normal', 'mu'],
    ['gamma-poisson', 'rate'],
    ['beta-bernoulli', 'p'],
  ]
  for (const [name, site] of sites)
    it(`${name}: the posterior is read, with nothing local to settle, and agrees with the exact one`, () => {
      const model = benchmarkModels().find((x) => x.name === name)
      if (model === undefined) throw new Error(`no benchmark model ${name}`)
      const m = graphSviMethod(model.bound())
      expect(m.check?.(analysisOf(model.bound())).applies).toBe(true)
      const s = session(m, { steps: 300, mode: 'eager', config: { elboEvery: 0 } })
      const p = m.posterior?.(s.state, s.config)
      const truth = model.truth().marginals[site]
      if (truth === undefined) throw new Error(`no truth for ${site}`)
      expect(Math.abs((meanOf(p, site)[0] as number) - truth.mean)).toBeLessThan(0.1 * truth.sd)
      expect(Math.sqrt(varianceOf(p, site)[0] as number) / truth.sd).toBeGreaterThan(0.9)
    })
})
