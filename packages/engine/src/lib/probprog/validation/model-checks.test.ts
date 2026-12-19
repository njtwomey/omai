import { describe, expect, it } from 'vitest'
import { normal } from '../../dists/index.ts'
import { key, normal as noise } from '../../random/index.ts'
import { add, full, mul, reshape, square, sub, type Tensor, tensor, toFlat } from '../../tensor/index.ts'
import { session, stateFromJson, stateToJson } from '../../trace/index.ts'
import { compareModels } from '../criticism.ts'
import { observe, plate, sample } from '../primitives.ts'
import { type LfoState, leaveFutureOut, leaveFutureOutMethod, leaveFutureOutResult } from './lfo.ts'
import { looPit } from './loo-pit.ts'
import { powerScaleDensities, powerScaleSensitivity } from './power-scaling.ts'
import { bayesianR2 } from './r-squared.ts'

const T = 30
/** A series with a jump in its level halfway, and the refit of a N(level, sd) model on its first observations. */
const series = add(noise(key(1), [T]), tensor(toFlat(full([T], 0)).map((_, t) => (t < T / 2 ? 0 : 3)))) as Tensor
const fixed = noise(key(2), [500])
const refitOf =
  (sd: number) =>
  (cutoff: number): Tensor => {
    const values = toFlat(series).slice(0, cutoff)
    const precision = cutoff / sd ** 2 + 0.01
    const centre = values.reduce((a, b) => a + b, 0) / sd ** 2 / precision
    const mu = add(mul(fixed, 1 / Math.sqrt(precision)), centre) as Tensor
    return normal(reshape(mu, [-1, 1]), sd).logProb(series) as Tensor
  }

describe('checks of a fitted model', () => {
  it('gives uniform LOO-PIT values for the model that made the data, and not for one too sure of itself', () => {
    // y ~ N(m, 1) with m ~ N(0, 10): the posterior is exact.
    const y = add(noise(key(3), [200]), 0.7) as Tensor
    const n = 200
    const centre = toFlat(y).reduce((a, b) => a + b, 0) / (n + 0.01)
    const m = add(mul(noise(key(4), [1000, 1]), 1 / Math.sqrt(n + 0.01)), centre) as Tensor
    const spread = (sd: number): number => {
      const ll = normal(m, sd).logProb(y) as Tensor
      const replicated = add(m, mul(noise(key(5), [1000, n]), sd)) as Tensor
      const pit = toFlat(looPit(ll, replicated, y).pit)
      // The share of values in the outer fifth of [0, 1]: 0.2 when uniform.
      return pit.filter((v) => v < 0.1 || v > 0.9).length / n
    }
    expect(Math.abs(spread(1) - 0.2)).toBeLessThan(0.08)
    expect(spread(0.4)).toBeGreaterThan(0.45)
    expect(spread(3)).toBeLessThan(0.02)
  })

  it('splits the variance of a regression into explained and not', () => {
    const x = noise(key(6), [1, 400])
    const mu = mul(full([50, 1], 2), x) as Tensor
    // Explained variance 4, noise variance 1: R squared is near 0.8.
    expect(Math.abs(bayesianR2(mu, { sigma: full([50], 1) }).mean - 0.8)).toBeLessThan(0.04)
    expect(() => bayesianR2(mu)).toThrow('probabilities')
  })

  it('reads the prior and likelihood sensitivity of a program', () => {
    // A tight prior at zero against one observation far away: both pull.
    const model = (): void => {
      const m = sample('m', normal(0, 1))
      plate('n', 1, () => observe('y', normal(m, 1), [4]))
    }
    const m = add(mul(noise(key(7), [2000]), Math.SQRT1_2), 2) as Tensor
    const densities = powerScaleDensities(model, { m }, undefined)
    const result = powerScaleSensitivity({ draws: { m }, ...densities })
    expect(result.rows[0]?.diagnosis).toBe('potential prior-data conflict')
    // Raising the prior pulls the mean to zero, raising the likelihood to the data.
    const [priorLow, priorHigh] = toFlat(result.prior.means)
    const [likeLow, likeHigh] = toFlat(result.likelihood.means)
    expect(priorHigh).toBeLessThan(priorLow as number)
    expect(likeHigh).toBeGreaterThan(likeLow as number)
    // A flat prior moves nothing.
    const flat = powerScaleSensitivity({
      draws: { m },
      logPrior: full([2000], 0),
      logLik: mul(square(sub(4, m)), -0.5),
    })
    expect(flat.rows[0]?.prior).toBe(0)
  })

  it('forecasts a series origin by origin, close to the exact refits, and compares models by it', () => {
    const options = { observations: T, minObservations: 8 }
    const exact = leaveFutureOut({ ...options, refit: refitOf(1), method: 'exact' })
    const approx = leaveFutureOut({ ...options, refit: refitOf(1) })
    expect(approx.observations).toBe(T - 8)
    expect(approx.refits.length).toBeGreaterThan(0)
    expect(approx.refits.length).toBeLessThan(exact.refits.length / 2)
    expect(Math.abs(approx.elpd - exact.elpd)).toBeLessThan(0.5)
    // Only the approximation warns, as ArviZ does: the exact method refits at every origin by design.
    expect(exact.warning).toBe(false)
    expect(approx.warning).toBe(false)
    const wide = leaveFutureOut({ ...options, refit: refitOf(4) })
    const table = compareModels({ unit: approx, wide })
    expect(table.map((r) => r.name)).toHaveLength(2)
    expect(table[0]?.elpd).toBeGreaterThanOrEqual(table[1]?.elpd ?? 0)
  })

  it('records each origin, and resumes from a saved state', () => {
    const method = leaveFutureOutMethod({ observations: T, minObservations: 8, refit: refitOf(1) })
    const watched = method.withObservables({
      fit: { 'lfo/origin': true, 'lfo/elpd': true, 'lfo/total': true, 'lfo/paretoK': true, 'lfo/refit': true },
    })
    const run = session(watched, { mode: 'eager', steps: 100 })
    expect(run.status).toBe('completed')
    const got = watched.observed(run.run())
    const whole = leaveFutureOutResult(run.state)
    expect(toFlat(got['lfo/origin'].values)).toEqual([...whole.origins])
    expect(toFlat(got['lfo/total'].values).at(-1)).toBeCloseTo(whole.elpd, 10)
    expect(toFlat(got['lfo/refit'].values).filter(Boolean)).toHaveLength(whole.refits.length)
    const half = session(method, { mode: 'eager', steps: 10 })
    const saved = stateFromJson(stateToJson(half.state)) as LfoState
    const rest = session(method, { mode: 'eager', steps: 100, start: { state: saved, t: 10 } })
    expect(leaveFutureOutResult(rest.state).elpd).toBe(whole.elpd)
  })

  it('refits from the key of the step, so a fork on a new seed refits anew', () => {
    // A refit whose draws come from its key.
    const keyed = (cutoff: number, k: ReturnType<typeof key>): Tensor => {
      const draws = add(noise(k, [200, 1]), cutoff / 10) as Tensor
      return normal(draws, 1).logProb(series) as Tensor
    }
    const method = leaveFutureOutMethod({ observations: T, minObservations: 8, refit: keyed, method: 'exact' })
    const s = session(method, { mode: 'eager', steps: 100 })
    const same = s.fork(6)
    const other = s.fork(6, { seed: 9 })
    same.advance()
    other.advance()
    expect(leaveFutureOutResult(same.state).elpd).toBe(leaveFutureOutResult(s.state).elpd)
    expect(leaveFutureOutResult(other.state).elpd).not.toBe(leaveFutureOutResult(s.state).elpd)
  })
})

describe('the option names of leave-future-out', () => {
  it('a slip is refused with the nearest name', () => {
    const method = leaveFutureOutMethod({ observations: 6, minObservations: 3, refit: () => full([50, 6], -1) })
    expect(() => session(method, { config: { horizn: 2 } as never })).toThrow(
      "unknown option 'horizn' (did you mean 'horizon'?)",
    )
  })
})

describe('what looPit refuses', () => {
  it('a value that is not a number, and no observations, with errors that say so', () => {
    const ll = full([30, 2], -1)
    const reps = full([30, 2], 0.5)
    const bad = add(ll, tensor([Number.NaN, 0]))
    expect(() => looPit(bad, reps, [0, 1])).toThrow('looPit: logLik has a value that is not a finite number')
    expect(() => looPit(full([30, 0], -1), full([30, 0], 0), full([0], 0))).toThrow(
      'looPit: need at least one observation',
    )
  })
})
