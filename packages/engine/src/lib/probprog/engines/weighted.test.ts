import { describe, expect, it } from 'vitest'
import { expectPosteriorMoments, MODELS } from '../../../testing/probprog.ts'
import { normal } from '../../dists/index.ts'
import { key, normal as normalDraws } from '../../random/index.ts'
import { add, item, mul, type Value } from '../../tensor/index.ts'
import { recorder, runAlgorithm } from '../../trace/index.ts'
import { analyse } from '../analysis.ts'
import { factor, type Model, markov, observe, plate, sample } from '../primitives.ts'
import { abcEngine, abcRejection, abcSmc, abcSmcAlgorithm, simulator } from './abc.ts'
import { conjugateInference } from './conjugate.ts'
import { gaussianInference } from './gaussian.ts'
import { importanceInference } from './importance.ts'
import { particleFilter, smcEngine, temperedSmc } from './smc.ts'

const ys = [0.4, 1.1, 0.7, 1.8, 2.4, 1.9]
const walk: Model = () => {
  markov(
    't',
    ys.length,
    (t, x: Value | number) => {
      const z = sample(`x${t}`, normal(mul(x, 0.9), t === 0 ? 1.5 : 0.6))
      observe(`y${t}`, normal(z, 0.5), ys[t] ?? 0)
      return z
    },
    0 as Value | number,
  )
}

describe('sequential Monte Carlo', () => {
  const exact = gaussianInference(walk, undefined, { method: 'kalman' })

  it('filters a linear-Gaussian chain: evidence and smoothed means near the Kalman smoother', () => {
    const runs = [0, 1, 2].map((s) => particleFilter(walk, undefined, { key: key(s), numParticles: 1500 }))
    const post = runs[0] as (typeof runs)[number]
    expect(post.status).toBe('completed')
    // A bootstrap filter's log-evidence over these 6 informative steps has a standard error near 0.08 at 1500
    // particles; the mean of three runs is within 0.15 (about 3.5 standard errors).
    const mean = runs.reduce((a, r) => a + (r.logEvidence?.value ?? 0), 0) / runs.length
    expect(Math.abs(mean - (exact.logEvidence?.value ?? 0))).toBeLessThan(0.15)
    const last = `x${ys.length - 1}`
    // The final step's particles are a weighted sample from the filtering distribution, which is the smoothed one.
    expectPosteriorMoments(post, last, { mean: item(exact.mean(last)), sd: Math.sqrt(item(exact.variance(last))) })
  })

  it('ends with status failed when every particle has zero weight', () => {
    const impossible: Model = () => {
      markov(
        't',
        2,
        (t, carry: number) => {
          sample(`x${t}`, normal(0, 1))
          factor(`f${t}`, Number.NEGATIVE_INFINITY)
          return carry
        },
        0,
      )
    }
    expect(particleFilter(impossible, undefined, { key: key(1), numParticles: 20 }).status).toBe('failed')
  })

  it('tempers a static program to its posterior and evidence', () => {
    const model = MODELS['normalMean'] as Model
    const c = conjugateInference(model, undefined)
    const post = temperedSmc(model, undefined, { key: key(2), numParticles: 600 })
    expect(post.status).toBe('completed')
    expect(Math.abs((post.logEvidence?.value ?? 0) - (c.logEvidence?.value ?? 0))).toBeLessThan(0.1)
    expectPosteriorMoments(post, 'mu', { mean: item(c.mean('mu')) }, { z: 5 })
  })

  it('chooses filtering or tempering from the analysis', () => {
    expect(smcEngine().applies(analyse(walk, undefined)).reason).toMatch(/markov loop/)
    expect(smcEngine().applies(analyse(MODELS['normalMean'] as Model, undefined)).reason).toMatch(/tempering/)
  })
})

describe('importance sampling', () => {
  it('weights prior draws by the likelihood, estimating the evidence', () => {
    const model = MODELS['normalMean'] as Model
    const c = conjugateInference(model, undefined)
    const post = importanceInference(model, undefined, { key: key(3), numSamples: 4000 })
    expect(Math.abs((post.logEvidence?.value ?? 0) - (c.logEvidence?.value ?? 0))).toBeLessThan(
      4 * (post.logEvidence?.standardError ?? 1),
    )
    expectPosteriorMoments(post, 'mu', { mean: item(c.mean('mu')), sd: Math.sqrt(item(c.variance('mu'))) })
    expect(post.diagnostics['paretoK']).toBeLessThan(0.7)
  })

  it('fails clearly when no draw explains the data', () => {
    const model: Model = () => {
      sample('mu', normal(0, 1))
      factor('impossible', Number.NEGATIVE_INFINITY)
    }
    const rec = recorder()
    expect(importanceInference(model, undefined, { key: key(4), numSamples: 50, tracer: rec }).status).toBe('failed')
    expect(rec.events.map((e) => e.type)).toEqual(['run', 'end'])
    expect(rec.events.at(-1)).toMatchObject({ status: 'failed', reason: 'all 50 draws have zero likelihood' })
  })

  it('records the run: the evidence, the effective sample size, k-hat and how it ended', () => {
    const rec = recorder()
    const model = MODELS['normalMean'] as Model
    const post = importanceInference(model, undefined, { key: key(3), numSamples: 200, tracer: rec })
    expect(rec.events[0]).toMatchObject({ type: 'run', name: 'importanceInference' })
    expect(rec.events.flatMap((e) => (e.type === 'metric' ? [[e.name, e.value]] : []))).toEqual([
      ['logEvidence', post.logEvidence?.value],
      ['ess', post.diagnostics['ess']],
      ['paretoK', post.diagnostics['paretoK']],
    ])
    expect(rec.events.at(-1)).toMatchObject({ type: 'end', status: 'completed', steps: 1 })
    const lost = recorder()
    const nan: Model = () => {
      sample('mu', normal(0, 1))
      factor('lost', Number.NaN)
    }
    importanceInference(nan, undefined, { key: key(4), numSamples: 50, tracer: lost })
    expect(lost.events.at(-1)).toMatchObject({ type: 'end', status: 'diverged' })
  })
})

describe('approximate Bayesian computation', () => {
  const y = [0.5, 1.2, 1.6, 1.9, 2, 2.1, 2.4, 2.8, 3.5, 2]
  // The same program with a simulator in place of the normal likelihood.
  const simulated: Model = () => {
    const m = sample('m', normal(0, 3))
    observe(
      'y',
      simulator('noise', (k) => add(m, normalDraws(k, [y.length])), { eventShape: [y.length] }),
      y,
    )
  }
  const exactModel: Model = () => {
    const m = sample('m', normal(0, 3))
    plate('n', y.length, () => observe('y', normal(m, 1), y))
  }
  const exact = conjugateInference(exactModel, undefined)

  it('finds no likelihood in a simulator program and plans ABC', () => {
    const a = analyse(simulated, undefined)
    expect(a.hasLikelihood).toBe(false)
    expect(a.simulators).toEqual(['y'])
    expect(abcEngine().applies(a).applies).toBe(true)
  })

  it('approximates the posterior by rejection and by SMC', () => {
    const m = item(exact.mean('m'))
    const rej = abcRejection(simulated, undefined, { key: key(5), numSamples: 2000, quantile: 0.05 })
    expect(Math.abs(item(rej.mean('m')) - m)).toBeLessThan(0.3)
    const smc = abcSmc(simulated, undefined, { key: key(6), numParticles: 200, numGenerations: 5 })
    expect(Math.abs(item(smc.mean('m')) - m)).toBeLessThan(0.3)
    expect(Number(smc.diagnostics['epsilon'])).toBeLessThan(Number(rej.diagnostics['epsilon']) * 2)
  })

  it('records the rejection run: the tolerance, what it kept and how it ended', () => {
    const rec = recorder()
    const post = abcRejection(simulated, undefined, { key: key(5), numSamples: 200, tracer: rec })
    const metrics = rec.events.flatMap((e) => (e.type === 'metric' ? [[e.name, e.value]] : []))
    expect(metrics).toEqual([
      ['epsilon', post.diagnostics['epsilon']],
      ['acceptance', Number(post.diagnostics['accepted']) / 200],
      ['ess', post.diagnostics['accepted']],
    ])
    expect(rec.events.at(-1)).toMatchObject({ type: 'end', status: 'completed' })
    const none = recorder()
    abcRejection(simulated, undefined, { key: key(5), numSamples: 20, epsilon: -1, tracer: none })
    expect(none.events.at(-1)).toMatchObject({ type: 'end', status: 'failed', reason: 'no simulation within epsilon' })
  })

  it('ends completed at the first generation that hits its simulation cap, with the population before it', () => {
    const alg = abcSmcAlgorithm(simulated, undefined, { numParticles: 100, maxSimulations: 110 })
    const run = runAlgorithm(alg, { key: key(6), maxSteps: 8 })
    expect([run.status, run.steps, run.state.capped]).toEqual(['completed', 1, true])
    // The tolerance of the population that is kept: the prior's, which accepted everything.
    expect(run.state.epsilon).toBe(Number.POSITIVE_INFINITY)
    expect(alg.reason?.(run.state, run.steps, run.status)).toMatch(/cap of 110 simulations with \d+ of 100 particles/)
    expect(abcSmc(simulated, undefined, { key: key(6), numParticles: 100, maxSimulations: 110 }).status).toBe(
      'completed',
    )
  })
})
