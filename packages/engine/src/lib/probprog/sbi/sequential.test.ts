import { describe, expect, it } from 'vitest'
import { normal } from '../../dists/index.ts'
import { key, normal as noise } from '../../random/index.ts'
import { add, broadcastTo, mean, mul, std, toFlat } from '../../tensor/index.ts'
import { metricSeries, session, tensorSeries } from '../../trace/index.ts'
import { simulatorProblem } from './problem.ts'
import { sequentialNeuralPosteriorMethod, sequentialNeuralPosteriorOf } from './sequential.ts'

/** Five N(theta, 1) observations under theta ~ N(0, 9): the posterior is N(sum(x) / (1/9 + 5), 1 / (1/9 + 5)). */
const five = (factor = 1) =>
  simulatorProblem({
    priors: { mean: normal(0, 3) },
    simulate: (theta, k) =>
      mul(add(broadcastTo(theta, [theta.shape[0] ?? 0, 5]), noise(k, [theta.shape[0] ?? 0, 5])), factor),
  })

// An observation in the prior's tail, where the rounds pay off.
const x = [7, 7.5, 6.5, 7, 7]
const precision = 1 / 9 + 5
const exact = { mean: 35 / precision, sd: Math.sqrt(1 / precision) }

describe('truncated sequential neural posterior estimation', () => {
  const problem = five()
  const run = session(sequentialNeuralPosteriorMethod(problem, { observed: x }), {
    mode: 'eager',
    steps: 10,
    seed: 1,
    config: { rounds: 2, simulations: 1000 },
  })
  const tape = run.run()

  it('draws the second round from the region of the first posterior, and ends completed', () => {
    expect(run.status).toBe('completed')
    expect(run.state.round).toBe(2)
    expect(run.state.simulations).toBe(2000)
    const acceptance = metricSeries(tape, 'tsnpe/acceptance').values
    expect(acceptance[0]).toBe(1)
    expect(acceptance[1]).toBeLessThan(0.3)
    const banks = tensorSeries(tape, 'tsnpe/bank/theta')
    expect(banks.map((e) => e.shape)).toEqual([
      [256, 1],
      [256, 1],
    ])
    // The first round's parameters spread over the prior; the second's sit in the region of the observation.
    const [first, second] = banks.map((e) => e.values ?? [])
    const spread = (v: readonly number[]): number => toFlat(std(v))[0] as number
    expect(spread(first ?? [])).toBeGreaterThan(2.5)
    expect(spread(second ?? [])).toBeLessThan(spread(first ?? []) / 2)
    // The prior truncated to the first posterior's region: away from the prior's centre, below the observation's.
    expect(Math.min(...(second ?? []))).toBeGreaterThan(1)
  })

  it('gives the posterior at the observation', () => {
    const draws = sequentialNeuralPosteriorOf(problem, run.state).sample(key(5), x, 4000)
    expect(Math.abs((toFlat(mean(draws))[0] as number) - exact.mean)).toBeLessThan(0.3)
    expect(Math.abs((toFlat(std(draws))[0] as number) / exact.sd - 1)).toBeLessThan(0.3)
    expect(tensorSeries(tape, 'tsnpe/observed/sd')).toHaveLength(2)
  })

  it('ends diverged, with the round, when a round diverges', () => {
    const broken = session(sequentialNeuralPosteriorMethod(five(Number.NaN), { observed: x }), {
      mode: 'eager',
      steps: 10,
      config: { rounds: 2, simulations: 100, steps: 20 },
    })
    expect(broken.status).toBe('diverged')
    expect(broken.state.failure).toBe('round 1 ended diverged')
    const { npe: _trained, ...before } = broken.state
    expect(() => sequentialNeuralPosteriorOf(five(), before)).toThrow(/no round/)
  })

  it('refuses a misspelt knob', () => {
    expect(() =>
      session(sequentialNeuralPosteriorMethod(problem, { observed: x }), { config: { round: 2 } as never }),
    ).toThrow(/rounds/)
  })
})
