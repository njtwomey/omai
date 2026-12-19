// Every kind of inference method in the registry, run by name on a model whose posterior is known, and compared with it. The
// continuous kinds (the exact engines, the samplers and the variational methods) run on the normal-mean model of the other method
// tests, where the posterior is the closed form; the kinds that need a discrete or a sequential model run on a chain of two states
// (against the forward-backward recursion written here), a random walk (against the Kalman filter written here) and a mixture
// of two means (against the stationarity of its marginal likelihood). A kind with a check in another test file is listed with the
// file and the title of the test, and a ledger test fails for a kind that is in none of these places, so a new kind cannot join
// the registry without an exact answer to meet.
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { DISCRETE, HMM_T, HMM_Y, Y4 } from '../../../testing/probprog.ts'
import { categorical, normal } from '../../dists/index.ts'
import { item, type Tensor, take, toArray, type Value } from '../../tensor/index.ts'
import { type Config, session } from '../../trace/index.ts'
import * as d from '../model/dists/index.ts'
import { defineModel } from '../model/index.ts'
import { type Model, markov, observe, param, plate, sample } from '../primitives.ts'
import { foundRows } from '../variational/suite/vi-gaps-found.ts'
import type { ModelAnalysis } from './_support.ts'
import type { InferenceMethod } from './method.ts'
import { inferenceMethodFor, methodKinds, modelRegistry } from './models.ts'

const spec = defineModel('normal-mean', (b) => {
  b.observe('y', d.normal(b.latent('mu', d.normal(0, 2)), 1.5), b.data('y', { dims: ['data'] }))
})
const models = modelRegistry({ 'normal-mean': { definition: spec, data: { y: [...Y4] } } })

// The posterior of the mean of four observations with noise 1.5 under a N(0, 2^2) prior.
const precision = 1 / 4 + Y4.length / 2.25
const exactMean = Y4.reduce((a, v) => a + v, 0) / 2.25 / precision
const exactSd = Math.sqrt(1 / precision)

interface Row {
  readonly kind: string
  readonly config: Partial<Config>
  readonly steps: number
  /** How far the posterior mean may be from the exact one. */
  readonly mean: number
  /** How far the posterior standard deviation may be from the exact one. */
  readonly sd: number
}

// The exact engines reach the answer to rounding; the samplers to their Monte Carlo error on a fixed seed; the variational
// methods to the noise of their gradient.
const exact = { mean: 1e-6, sd: 1e-6 }
const sampler = { mean: 0.15, sd: 0.1 }
const variational = { mean: 0.1, sd: 0.1 }
const noisy = { mean: 0.2, sd: 0.15 }
const adam = { learningRate: 0.05 }

const rows: readonly Row[] = [
  { kind: 'conjugate', config: {}, steps: 5, ...exact },
  { kind: 'gaussian', config: {}, steps: 5, ...exact },
  { kind: 'laplace', config: {}, steps: 100, ...exact },
  { kind: 'ep', config: {}, steps: 50, ...exact },
  { kind: 'ep-grid', config: {}, steps: 50, ...exact },
  { kind: 'ep-multistart', config: {}, steps: 50, ...exact },
  { kind: 'vmp', config: {}, steps: 50, ...exact },
  { kind: 'svi-graph', config: {}, steps: 200, ...exact },
  { kind: 'svi-conjugate-natural', config: {}, steps: 200, ...exact },
  { kind: 'nuts', config: { numChains: 2, numWarmup: 200, numDraws: 300 }, steps: 1000, ...sampler },
  // Five steps: at the default ten, the adapted step size of a one-dimensional Gaussian makes a trajectory a whole period, the
  // proposal lands where it started and the chain spreads wrongly (a standard deviation of 1.24 against 0.70 on this model).
  { kind: 'hmc', config: { numChains: 2, numWarmup: 200, numDraws: 300, numSteps: 5 }, steps: 1000, ...sampler },
  { kind: 'rwm', config: { numChains: 2, numWarmup: 300, numDraws: 1500 }, steps: 3000, ...sampler },
  { kind: 'mala', config: { numChains: 2, numWarmup: 200, numDraws: 800 }, steps: 3000, ...sampler },
  { kind: 'barker', config: { numChains: 2, numWarmup: 200, numDraws: 1500 }, steps: 3000, ...sampler },
  { kind: 'slice', config: { numChains: 2, numWarmup: 100, numDraws: 800 }, steps: 3000, ...sampler },
  { kind: 'elliptical-slice', config: { numChains: 2, numWarmup: 50, numDraws: 800 }, steps: 3000, ...sampler },
  { kind: 'sgld', config: { numChains: 2, numWarmup: 200, numDraws: 500 }, steps: 3000, ...sampler },
  {
    kind: 'sghmc',
    config: { numChains: 2, numWarmup: 200, numDraws: 500, stepSize: 0.05, friction: 0.3 },
    steps: 3000,
    ...sampler,
  },
  { kind: 'aies', config: { numWarmup: 100, numDraws: 300 }, steps: 3000, ...sampler },
  { kind: 'chees', config: { numWarmup: 200, numDraws: 300 }, steps: 3000, ...sampler },
  {
    kind: 'parallel-tempering',
    config: { numChains: 1, numWarmup: 100, numDraws: 200, numTemperatures: 3, kernel: 'rwm' },
    steps: 3000,
    ...sampler,
  },
  { kind: 'ensemble-slice', config: { numWarmup: 80, numDraws: 150 }, steps: 3000, ...sampler },
  { kind: 'gibbs', config: { numWarmup: 100, numDraws: 600 }, steps: 3000, ...sampler },
  { kind: 'importance', config: { numSamples: 2000 }, steps: 100, ...sampler },
  { kind: 'tempered-smc', config: { numParticles: 300 }, steps: 100, ...sampler },
  { kind: 'abc-smc', config: { numParticles: 150 }, steps: 8, mean: 0.3, sd: 0.15 },
  { kind: 'abc-rejection', config: { numSamples: 1500 }, steps: 3, mean: 0.3, sd: 0.15 },
  { kind: 'svi', config: adam, steps: 1000, ...variational },
  { kind: 'svi-trace-graph', config: adam, steps: 1000, ...variational },
  { kind: 'svi-trace-enum', config: adam, steps: 1000, ...variational },
  { kind: 'svi-stl', config: adam, steps: 1000, ...variational },
  { kind: 'svi-renyi', config: adam, steps: 1000, ...noisy },
  { kind: 'svi-structured', config: adam, steps: 1000, ...variational },
  { kind: 'svi-mixture', config: adam, steps: 1000, ...variational },
  { kind: 'svi-semi-implicit', config: adam, steps: 1000, ...noisy },
  { kind: 'svi-boosted', config: { components: 2, inner: 200 }, steps: 3, ...variational },
  { kind: 'svi-forward-kl', config: adam, steps: 1000, ...variational },
  { kind: 'svi-f-divergence', config: adam, steps: 1000, ...variational },
  { kind: 'svi-tail-adaptive', config: adam, steps: 500, ...variational },
  // At its defaults (a broad start, a rate of 0.01): at the rate of 0.05 of the rows above, two seeds in five run away to a
  // point late in the fit, where the K-sample estimate of the bound, biased low, falls without limit.
  { kind: 'svi-cubo', config: {}, steps: 1000, ...variational },
  { kind: 'svi-deterministic', config: {}, steps: 100, ...variational },
  { kind: 'svi-discrete', config: adam, steps: 1000, ...variational },
  { kind: 'svi-vimco', config: adam, steps: 1000, ...noisy },
  { kind: 'svi-natural', config: {}, steps: 300, ...variational },
  { kind: 'pathfinder', config: {}, steps: 10, ...variational },
  { kind: 'svgd', config: { particles: 30 }, steps: 300, ...variational },
]

describe('every continuous kind meets the closed-form posterior of the normal-mean model', () => {
  for (const row of rows) {
    it(`${row.kind}`, () => {
      const method = inferenceMethodFor(models, row.kind, 'normal-mean')
      const s = session(method, { config: row.config, seed: 3, steps: row.steps, mode: 'eager' })
      const post = method.posterior?.(s.state, s.config)
      if (post === undefined) throw new Error(`${row.kind} has no posterior`)
      const mean = item(post.mean('mu') as Tensor)
      const sd = Math.sqrt(item(post.variance('mu') as Tensor))
      expect(Math.abs(mean - exactMean), `${row.kind}: mean ${mean} against ${exactMean}`).toBeLessThan(row.mean)
      expect(Math.abs(sd - exactSd), `${row.kind}: sd ${sd} against ${exactSd}`).toBeLessThan(row.sd)
    })
  }
})

type Make = (model: Model) => InferenceMethod<unknown, Config, string, ModelAnalysis>
const make = (kind: string): Make => methodKinds[kind] as unknown as Make

function posterior(kind: string, model: Model, config: Partial<Config>, steps: number, seed = 1) {
  const method = make(kind)(model)
  const s = session(method, { config, seed, steps, mode: 'eager' })
  const post = method.posterior?.(s.state, s.config)
  if (post === undefined) throw new Error(`${kind} has no posterior`)
  return post
}

const hmm = DISCRETE['hmm'] as Model

describe('the discrete and sequential kinds meet references written here', () => {
  // The forward and backward recursions of a hidden Markov model with states 0 and 2 as the means, written out.
  const forwardBackward = (): { readonly marginals: number[]; readonly logEvidence: number } => {
    const emit = (y: number, z: number): number => Math.exp(-0.5 * (y - 2 * z) ** 2) / Math.sqrt(2 * Math.PI)
    const n = HMM_Y.length
    const alpha: number[][] = []
    const beta: number[][] = []
    for (let t = 0; t < n; t++) {
      alpha.push(
        [0, 1].map((z) => {
          const arrive = t === 0 ? 0.5 : [0, 1].reduce((a, p) => a + (alpha[t - 1]?.[p] ?? 0) * (HMM_T[p]?.[z] ?? 0), 0)
          return arrive * emit(HMM_Y[t] ?? 0, z)
        }),
      )
    }
    for (let t = n - 1; t >= 0; t--) {
      beta[t] = [0, 1].map((p) =>
        t === n - 1
          ? 1
          : [0, 1].reduce((a, z) => a + (HMM_T[p]?.[z] ?? 0) * emit(HMM_Y[t + 1] ?? 0, z) * (beta[t + 1]?.[z] ?? 0), 0),
      )
    }
    const evidence = (alpha[n - 1]?.[0] ?? 0) + (alpha[n - 1]?.[1] ?? 0)
    return {
      marginals: Array.from({ length: n }, (_, t) => ((alpha[t]?.[1] ?? 0) * (beta[t]?.[1] ?? 0)) / evidence),
      logEvidence: Math.log(evidence),
    }
  }

  for (const kind of ['enumeration', 'chain']) {
    it(`${kind} gives the smoothed marginals of a hidden Markov model`, () => {
      const truth = forwardBackward()
      const post = posterior(kind, hmm, {}, 5)
      for (let t = 0; t < HMM_Y.length; t++) {
        expect(Math.abs(item(post.mean(`z${t}`) as Tensor) - (truth.marginals[t] ?? Number.NaN)), `z${t}`).toBeLessThan(
          1e-9,
        )
      }
      if (post.logEvidence !== undefined)
        expect(Math.abs(post.logEvidence.value - truth.logEvidence)).toBeLessThan(1e-9)
    })
  }

  it('particle-filter follows the Kalman filter of a random walk observed with noise', () => {
    // x0 ~ N(0, 1), x(t+1) ~ N(x(t), 1), y(t) ~ N(x(t), 1) observed at the value t.
    let m = 0
    let p = 1
    for (let t = 0; t < 3; t++) {
      if (t > 0) p += 1
      const k = p / (p + 1)
      m += k * (t - m)
      p *= 1 - k
    }
    const walk = (): void => {
      markov(
        't',
        3,
        (t, x: Value | number) => {
          const z = sample(`x${t}`, normal(x, 1))
          observe(`y${t}`, normal(z, 1), t)
          return z
        },
        0,
      )
    }
    const post = posterior('particle-filter', walk, { numParticles: 600 }, 10)
    expect(Math.abs(item(post.mean('x2') as Tensor) - m)).toBeLessThan(0.2)
    expect(Math.abs(Math.sqrt(item(post.variance('x2') as Tensor)) - Math.sqrt(p))).toBeLessThan(0.15)
  })

  it('em stops where the gradient of the marginal likelihood of a mixture of two means vanishes', () => {
    const y = [-2.1, -1.9, -2.2, 2.0, 1.8, 2.3]
    const density = (v: number, m: number): number =>
      Math.exp(-0.5 * ((v - m) / 0.5) ** 2) / (0.5 * Math.sqrt(2 * Math.PI))
    const logLik = (m0: number, m1: number): number =>
      y.reduce((a, v) => a + Math.log(0.5 * density(v, m0) + 0.5 * density(v, m1)), 0)
    const mixture = (): void => {
      const mu = param('mu', [-1, 1])
      plate('n', y.length, () => {
        const z = sample('z', categorical({ probs: [0.5, 0.5] }))
        observe('y', normal(take(mu, z), 0.5), y)
      })
    }
    const [m0 = Number.NaN, m1 = Number.NaN] = toArray(
      posterior('em', mixture, {}, 200).mean('mu') as Tensor,
    ) as number[]
    const h = 1e-5
    expect(Math.abs((logLik(m0 + h, m1) - logLik(m0 - h, m1)) / (2 * h))).toBeLessThan(1e-5)
    expect(Math.abs((logLik(m0, m1 + h) - logLik(m0, m1 - h)) / (2 * h))).toBeLessThan(1e-5)
    // The groups' own means are close to it and have a lower likelihood.
    expect(logLik(m0, m1)).toBeGreaterThan(logLik(-(2.1 + 1.9 + 2.2) / 3, (2.0 + 1.8 + 2.3) / 3) - 1e-12)
  })
})

describe('the ledger of kinds', () => {
  // Kinds whose exact check is in another test: the file and the title of the test, which this test looks up.
  const elsewhere: Readonly<Record<string, readonly [file: string, title: string]>> = {
    bp: ['./mp.test.ts', 'is exact on a tree of Bernoulli nodes: it explains away'],
    mclmc: ['./mcmc-methods.test.ts', 'matches the linear-Gaussian posterior of a two-dimensional model'],
    'svi-relaxed': ['../variational/methods/svi-discrete-methods.test.ts', 'with the Concrete relaxation'],
    'svi-straight-through': [
      '../variational/methods/svi-discrete-methods.test.ts',
      'with the straight-through estimator',
    ],
    'svi-collapsed': [
      '../variational/methods/svi-collapsed-method.test.ts',
      'has labels closer to the exact posterior than batch variational message passing',
    ],
  }
  // Kinds that do not meet the exact answer yet, by the id of the gap in the variational suite that says why (none now).
  const knownGaps: Readonly<Record<string, string>> = {}

  it('has an exact answer, a test that holds one, or a named gap for every kind', () => {
    const own = new Set([...rows.map((r) => r.kind), 'enumeration', 'chain', 'particle-filter', 'em'])
    const missing = Object.keys(methodKinds).filter((k) => !own.has(k) && !(k in elsewhere) && !(k in knownGaps))
    expect(missing).toEqual([])
  })

  it('points at tests that exist', () => {
    for (const [kind, [file, title]] of Object.entries(elsewhere)) {
      const text = readFileSync(new URL(file, import.meta.url), 'utf8')
      expect(text.includes(title), `${kind}: no test called '${title}' in ${file}`).toBe(true)
    }
  })

  it('names gaps that the variational suite lists', () => {
    const ids = new Set(foundRows.map((r) => r.id))
    for (const [kind, id] of Object.entries(knownGaps)) expect(ids.has(id), `${kind}: no gap '${id}'`).toBe(true)
  })

  it('does not list a kind twice', () => {
    const own = new Set(rows.map((r) => r.kind))
    expect(Object.keys(elsewhere).filter((k) => own.has(k) || k in knownGaps)).toEqual([])
    expect(rows.length).toBe(own.size)
  })
})
