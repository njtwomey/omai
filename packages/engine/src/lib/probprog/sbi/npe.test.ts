import { describe, expect, it } from 'vitest'
import { normal, uniform } from '../../dists/index.ts'
import { key, normal as noise, uniform as noiseUniform } from '../../random/index.ts'
import {
  add,
  broadcastTo,
  less,
  mean,
  mul,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  toFlat,
} from '../../tensor/index.ts'
import { session, stateFromJson, stateToJson, tensorSeries } from '../../trace/index.ts'
import { observe, plate, sample } from '../primitives.ts'
import { sbc } from '../validation/sbc.ts'
import { expectedCoverage, sbcOfPosterior } from './calibration.ts'
import { type NpeState, neuralPosterior, neuralPosteriorMethod, neuralPosteriorOf } from './npe.ts'
import { programSimulator, simulatePairs, simulatorProblem } from './problem.ts'

/** The mean of five N(theta, 1) observations under theta ~ N(0, 1): the posterior is N(sum(x) / 6, 1 / 6). */
const five = simulatorProblem({
  priors: { mean: normal(0, 1) },
  simulate: (theta, k) => add(broadcastTo(theta, [theta.shape[0] ?? 0, 5]), noise(k, [theta.shape[0] ?? 0, 5])),
})

const observations = [
  [0, 0, 0, 0, 0],
  [1, 1.5, 0.5, 1, 1],
  [-2, -1, -1.5, -2.5, -1],
]

function moments(draws: Tensor): { readonly mean: number; readonly sd: number } {
  const m = mean(draws)
  return { mean: toFlat(m)[0] as number, sd: toFlat(sqrt(mean(square(sub(draws, m)))))[0] as number }
}

const fit = neuralPosterior(five, { config: { head: { kind: 'gaussian' }, simulations: 4000 } })

describe('neural posterior estimation', () => {
  it('recovers the exact Gaussian posterior at observations it was not trained on', () => {
    expect(fit.status).toBe('converged')
    for (const x of observations) {
      const got = moments(fit.sample(key(3), x, 4000))
      expect(Math.abs(got.mean - x.reduce((a, b) => a + b, 0) / 6)).toBeLessThan(0.1)
      expect(Math.abs(got.sd - Math.sqrt(1 / 6))).toBeLessThan(0.06)
    }
  })

  it('has a log density that agrees with the exact one', () => {
    const x = observations[1] as number[]
    const at = [[0.5], [0.8], [1.2]]
    const exactMean = x.reduce((a, b) => a + b, 0) / 6
    const exact = at.map(([t]) => -0.5 * Math.log((2 * Math.PI) / 6) - 3 * ((t as number) - exactMean) ** 2)
    const got = toFlat(fit.logProb(at, x))
    for (const [i, value] of got.entries()) expect(Math.abs(value - (exact[i] as number))).toBeLessThan(0.2)
  })

  it('passes simulation-based calibration and coverage, which a too narrow posterior fails', () => {
    const options = { replications: 200, numRanks: 63, key: key(11) }
    expect(sbc({ ...sbcOfPosterior(five, fit), ...options }).passes).toBe(true)
    const coverage = expectedCoverage(five, fit, { replications: 200, key: key(5) })
    for (const [i, level] of coverage.levels.entries())
      expect(Math.abs((coverage.coverage[i] as number) - level)).toBeLessThan(
        4 * (coverage.standardErrors[i] as number),
      )
    const narrow = {
      logProb: fit.logProb,
      sample: (k: Parameters<typeof fit.sample>[0], x: Parameters<typeof fit.sample>[1], n: number) => {
        const s = fit.sample(k, x, n)
        const m = mean(s)
        return add(m, mul(sub(s, m), 0.4)) as Tensor
      },
    }
    const failed = sbc({ ...sbcOfPosterior(five, narrow), ...options })
    expect(failed.passes).toBe(false)
    expect(failed.quantities[0]?.diagnosis).toContain('too narrow')
  })

  it('fits a bounded parameter on the unbounded scale', () => {
    // Twenty coin flips under p ~ U(0, 1): k successes give the posterior Beta(1 + k, 21 - k).
    const coin = simulatorProblem({
      priors: { p: uniform(0, 1) },
      simulate: (p, k) => sum(mul(less(noiseUniform(k, [p.shape[0] ?? 0, 20]), p), 1), 1),
    })
    const trained = neuralPosterior(coin, { config: { head: { kind: 'gaussian' }, simulations: 4000 } })
    for (const k of [3, 10]) {
      const a = 1 + k
      const b = 21 - k
      const got = moments(trained.sample(key(2), [k], 4000))
      expect(Math.abs(got.mean - a / (a + b))).toBeLessThan(0.02)
      expect(Math.abs(got.sd - Math.sqrt((a * b) / ((a + b) ** 2 * (a + b + 1))))).toBeLessThan(0.02)
    }
    expect(toFlat(trained.logProb([[1.5], [-0.1]], [10]))).toEqual([-Infinity, -Infinity])
    expect(toFlat(trained.sample(key(4), [20], 1000)).every((p) => p > 0 && p < 1)).toBe(true)
  })

  it('follows two modes with a mixture', () => {
    const squared = simulatorProblem({
      priors: { t: uniform(-3, 3) },
      simulate: (t, k) => add(square(t), noise(k, t.shape, { scale: 0.3 })),
    })
    const both = neuralPosterior(squared, {
      steps: 2000,
      config: { head: { kind: 'mixture', components: 4 }, simulations: 4000, width: 48 },
    })
    const draws = toFlat(both.sample(key(2), [4], 4000))
    const positive = draws.filter((v) => v > 0)
    const share = positive.length / draws.length
    expect(share).toBeGreaterThan(0.35)
    expect(share).toBeLessThan(0.65)
    expect(Math.abs(positive.reduce((a, b) => a + b, 0) / positive.length - 2)).toBeLessThan(0.1)
    expect(Math.abs(draws.reduce((a, b) => a + Math.abs(b), 0) / draws.length - 2)).toBeLessThan(0.1)
  })

  it('reads a probabilistic program as a simulator', () => {
    const model = (): void => {
      const mu = sample('mu', normal(0, 1))
      plate('n', 5, () => observe('y', normal(mu, 1), [0, 0, 0, 0, 0]))
    }
    const problem = programSimulator(model, undefined)
    expect(problem.names).toEqual(['mu'])
    const pairs = simulatePairs(problem, key(0), 3)
    expect([pairs.theta.shape, pairs.x.shape]).toEqual([
      [3, 1],
      [3, 5],
    ])
    expect(problem.simulate(pairs.theta, key(1)).shape).toEqual([3, 5])
    const trained = neuralPosterior(problem, { config: { head: { kind: 'gaussian' }, simulations: 2000 } })
    const posterior = trained.at([1, 1.5, 0.5, 1, 1])
    expect(Math.abs((toFlat(posterior.mean('mu'))[0] as number) - 5 / 6)).toBeLessThan(0.12)
    expect(Math.abs((toFlat(posterior.stddev('mu'))[0] as number) - Math.sqrt(1 / 6))).toBeLessThan(0.06)
  })

  it('records the channels chosen, with the posterior at the observed x as it sharpens', () => {
    const observed = observations[1] as number[]
    const method = neuralPosteriorMethod(five, { observed })
    const watched = method.withObservables({
      fit: {
        'npe/loss': true,
        'npe/validation': true,
        'npe/gradNorm': true,
        'npe/learningRate': true,
        'npe/simulations': true,
        'npe/observed/mean': true,
        'npe/observed/sd': true,
      },
    })
    const run = session(watched, {
      mode: 'eager',
      steps: 300,
      config: { head: { kind: 'gaussian', covariance: 'full' }, simulations: 1000, patience: 0 },
    })
    const got = watched.observed(run.run())
    expect(got['npe/loss'].values.shape).toEqual([300])
    expect(got['npe/validation'].values.shape).toEqual([12])
    const means = got['npe/observed/mean'].values.map((v) => toFlat(v)[0] as number)
    const sds = got['npe/observed/sd'].values.map((v) => toFlat(v)[0] as number)
    expect([means.length, sds.length]).toEqual([300, 300])
    // Untrained, the network says about the prior; trained, it narrows to the posterior.
    expect(sds.at(-1)).toBeLessThan(sds[0] as number)
    expect(Math.abs((means.at(-1) as number) - 5 / 6)).toBeLessThan(0.15)
  })

  it('resumes from a saved state to the same weights', () => {
    const method = neuralPosteriorMethod(five)
    const config = { head: { kind: 'mixture', components: 2, covariance: 'diagonal' }, simulations: 300 }
    const whole = session(method, { mode: 'eager', steps: 8, config })
    const half = session(method, { mode: 'eager', steps: 4, config })
    const saved = stateFromJson(stateToJson(half.state)) as NpeState
    const rest = session(method, { mode: 'eager', steps: 8, config, start: { state: saved, t: 4 } })
    const at = (s: NpeState): number[] => toFlat(neuralPosteriorOf(five, s).logProb([[0.3]], [1, 1, 1, 1, 1]))
    expect(at(rest.state)).toEqual(at(whole.state))
    expect(toFlat(sliceAxis(rest.state.scaling.xMean, 0, 0, 5))).toEqual(toFlat(whole.state.scaling.xMean))
  })
})

describe('the option names of neural posterior estimation', () => {
  it('a slip is refused with the nearest name, not trained on the default', () => {
    expect(() => session(neuralPosteriorMethod(five), { config: { simulatons: 100 } as never })).toThrow(
      "unknown option 'simulatons' (did you mean 'simulations'?)",
    )
  })
})

describe('the tape of neural posterior estimation', () => {
  it('holds a thinned bank at the first step and, given an observation, the posterior at it by default', () => {
    const method = neuralPosteriorMethod(five, { observed: observations[1] as number[] })
    const run = session(method, { mode: 'eager', steps: 30, config: { simulations: 400, patience: 0 } })
    const tape = run.run()
    const bank = tensorSeries(tape, 'npe/bank/theta')
    expect(bank.map((e) => [e.step, e.shape])).toEqual([[0, [256, 1]]])
    expect(tensorSeries(tape, 'npe/bank/x').map((e) => e.shape)).toEqual([[256, 5]])
    expect(tensorSeries(tape, 'npe/observed/mean').length).toBe(30)
    expect(tensorSeries(tape, 'npe/observed/sd').length).toBe(30)
    // The bank on the tape is the first pairs the run trains on: draws of the prior and their simulations.
    const theta = bank[0]?.values ?? []
    expect(theta.length).toBe(256)
    expect(Math.abs(theta.reduce((a, b) => a + b, 0) / theta.length)).toBeLessThan(0.2)
    const plain = session(neuralPosteriorMethod(five), { mode: 'eager', steps: 3, config: { simulations: 100 } })
    const names = new Set(plain.run().events.flatMap((e) => ('name' in e ? [e.name] : [])))
    expect([names.has('npe/bank/theta'), names.has('npe/observed/mean')]).toEqual([true, false])
  })

  it('a posterior reports how its run ended', () => {
    const broken = simulatorProblem({
      priors: { mean: normal(0, 1) },
      simulate: (theta) => mul(broadcastTo(theta, [theta.shape[0] ?? 0, 5]), Number.NaN),
    })
    const fit = neuralPosterior(broken, { steps: 20, config: { simulations: 100 } })
    expect(fit.status).toBe('diverged')
    expect(fit.at([0, 0, 0, 0, 0]).status).toBe('diverged')
  })
  it('learns from pairs given in place of its own simulations', () => {
    const pairs = simulatePairs(five, key(7), 300)
    const given = session(neuralPosteriorMethod(five, { pairs }), {
      mode: 'eager',
      steps: 2,
      config: { simulations: 50 },
    })
    expect(given.state.simulations).toBe(0)
    const bank = tensorSeries(given.run(), 'npe/bank/theta')[0]
    expect(bank?.shape).toEqual([256, 1])
    expect(bank?.values?.slice(0, 3)).toEqual(toFlat(sliceAxis(pairs.theta, 0, 0, 3)))
  })
})
