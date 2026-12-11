import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { mul, square, sub, sum, type Tensor, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { metricSeries, recorder } from '../trace/index.ts'
import type { OnlineLoss } from './online.ts'
import { type BanditOptions, banditGradientDescent, runBandit } from './online-bandit.ts'

const target = [0.5, -0.3]
const quadratic: OnlineLoss = (x: Value) => sum(square(sub(x, tensor(target))))
const rounds = (loss: OnlineLoss, n: number): OnlineLoss[] => Array.from({ length: n }, () => loss)
const rowsOf = (t: Tensor): number[][] => toArray(t) as number[][]
const base: BanditOptions = { dim: 2, delta: 0.25, learningRate: 0.01, radius: 1 }

describe('banditGradientDescent', () => {
  it('plays at distance delta from the centre, inside the decision ball, and starts at 0', () => {
    const run = runBandit(rounds(quadratic, 80), { ...base, key: key(2) })
    const centres = rowsOf(run.centres)
    const plays = rowsOf(run.plays)
    expect(centres[0]).toEqual([0, 0])
    plays.forEach((y, t) => {
      const c = centres[t] ?? [0, 0]
      expect(Math.hypot((y[0] ?? 0) - (c[0] ?? 0), (y[1] ?? 0) - (c[1] ?? 0))).toBeCloseTo(base.delta, 12)
      expect(Math.hypot(y[0] ?? 0, y[1] ?? 0)).toBeLessThanOrEqual(base.radius + 1e-12)
      // The centres stay in the shrunk ball.
      expect(Math.hypot(c[0] ?? 0, c[1] ?? 0)).toBeLessThanOrEqual(base.radius - base.delta + 1e-12)
    })
    // The directions are spread over the circle, not one.
    const angles = plays.map((y, t) =>
      Math.atan2((y[1] ?? 0) - (centres[t]?.[1] ?? 0), (y[0] ?? 0) - (centres[t]?.[0] ?? 0)),
    )
    expect(Math.max(...angles) - Math.min(...angles)).toBeGreaterThan(5)
  })

  it('forms the one-point estimate (d / delta) f(y) u from the value alone, and the centre steps on it', () => {
    const run = runBandit(rounds(quadratic, 60), { ...base, learningRate: 0.02, key: key(3) })
    const centres = rowsOf(run.centres)
    const plays = rowsOf(run.plays)
    const estimates = rowsOf(run.estimates)
    const paid = toFlat(run.paid)
    estimates.forEach((g, t) => {
      const u = [0, 1].map((i) => ((plays[t]?.[i] ?? 0) - (centres[t]?.[i] ?? 0)) / base.delta)
      // The loss paid is the loss at the point played: |y - target|^2.
      const loss = ((plays[t]?.[0] ?? 0) - 0.5) ** 2 + ((plays[t]?.[1] ?? 0) + 0.3) ** 2
      expect(paid[t]).toBeCloseTo(loss, 12)
      for (const i of [0, 1]) expect(g[i]).toBeCloseTo(((2 * loss) / base.delta) * (u[i] ?? 0), 10)
      // x_(t+1) = projection of x_t - eta g onto the ball of radius radius - delta.
      const stepped = [0, 1].map((i) => (centres[t]?.[i] ?? 0) - 0.02 * (g[i] ?? 0))
      const norm = Math.hypot(stepped[0] ?? 0, stepped[1] ?? 0)
      const shrink = norm <= base.radius - base.delta ? 1 : (base.radius - base.delta) / norm
      const next = centres[t + 1]
      if (next !== undefined) for (const i of [0, 1]) expect(next[i]).toBeCloseTo((stepped[i] ?? 0) * shrink, 12)
    })
  })

  it('forms the two-point estimate, which is exact for a quadratic: d (grad . u) u, whatever delta', () => {
    for (const delta of [0.5, 0.05]) {
      const run = runBandit(rounds(quadratic, 30), { ...base, delta, points: 2, key: key(4) })
      const centres = rowsOf(run.centres)
      const plays = rowsOf(run.plays)
      rowsOf(run.estimates).forEach((g, t) => {
        const c = centres[t] ?? [0, 0]
        const u = [0, 1].map((i) => ((plays[t]?.[i] ?? 0) - (c[i] ?? 0)) / delta)
        const gradient = [0, 1].map((i) => 2 * ((c[i] ?? 0) - (target[i] ?? 0)))
        const along = (gradient[0] ?? 0) * (u[0] ?? 0) + (gradient[1] ?? 0) * (u[1] ?? 0)
        for (const i of [0, 1]) expect(g[i]).toBeCloseTo(2 * along * (u[i] ?? 0), 8)
      })
      // The loss paid is the mean of the two values: |c - target|^2 + delta^2 for a quadratic about the target (c = 0).
      expect(toFlat(run.paid)[0]).toBeCloseTo(0.34 + delta ** 2, 10)
    }
  })

  it('has estimates that average to the gradient (one point, linear and quadratic losses; two points)', () => {
    // The step size 0 keeps the centre at 0, so the estimates are draws about one point.
    const n = 4000
    const slope = tensor([0.6, -0.8])
    const lin: OnlineLoss = (x: Value) => sum(mul(x, slope))
    const mean = (rows: number[][]): number[] =>
      [0, 1].map((i) => rows.reduce((a, r) => a + (r[i] ?? 0), 0) / rows.length)
    const a = mean(rowsOf(runBandit(rounds(lin, n), { ...base, learningRate: 0, key: key(5) }).estimates))
    expect(a[0]).toBeCloseTo(0.6, 1)
    expect(a[1]).toBeCloseTo(-0.8, 1)
    // The gradient of the quadratic at 0 is -2 target = (-1, 0.6); the one-point average needs a looser tolerance.
    const q = mean(rowsOf(runBandit(rounds(quadratic, n), { ...base, learningRate: 0, key: key(6) }).estimates))
    expect(Math.abs((q[0] ?? 0) + 1)).toBeLessThan(0.25)
    expect(Math.abs((q[1] ?? 0) - 0.6)).toBeLessThan(0.25)
    const two = mean(
      rowsOf(runBandit(rounds(quadratic, n), { ...base, learningRate: 0, points: 2, key: key(7) }).estimates),
    )
    expect(Math.abs((two[0] ?? 0) + 1)).toBeLessThan(0.1)
    expect(Math.abs((two[1] ?? 0) - 0.6)).toBeLessThan(0.1)
  })

  it('finds the minimiser from values alone, with regret per round falling to near its floor of delta^2', () => {
    for (const points of [1, 2] as const) {
      const run = runBandit(rounds(quadratic, 600), { ...base, points, key: key(1), comparator: target })
      const last = rowsOf(run.centres).slice(-100)
      const mean = [0, 1].map((i) => last.reduce((a, r) => a + (r[i] ?? 0), 0) / 100)
      // From a start at distance 0.58 from the minimiser to within 0.15 of it (0.02 and 0.00 are what the key gives).
      expect(Math.hypot((mean[0] ?? 0) - 0.5, (mean[1] ?? 0) + 0.3)).toBeLessThan(0.15)
      const regret = toFlat(run.regret)
      expect((regret[599] ?? 0) / 600).toBeLessThan((regret[199] ?? 0) / 200)
      expect((regret[599] ?? 0) / 600).toBeLessThan(0.12)
      expect(run.cumulativePaid - run.comparatorLoss).toBeCloseTo(regret[599] ?? Number.NaN, 10)
    }
  })

  it('measures regret against the best point of the ball in hindsight, or a point given', () => {
    const shifted: OnlineLoss[] = Array.from(
      { length: 40 },
      (_, t) => (x: Value) => sum(square(sub(x, tensor([0.5 + (t % 2 ? 0.1 : -0.1), -0.3])))),
    )
    const given = runBandit(shifted, { ...base, key: key(8), comparator: target })
    const hindsight = runBandit(shifted, { ...base, key: key(8), comparator: 'hindsight' })
    // The mean of the two targets is (0.5, -0.3): the hindsight point is the given one.
    toFlat(hindsight.regret).forEach((r, t) => {
      expect(r).toBeCloseTo(toFlat(given.regret)[t] ?? Number.NaN, 5)
    })
    expect(Number.isNaN(toFlat(runBandit(shifted, { ...base, key: key(8) }).regret)[0])).toBe(true)
  })

  it('is reproducible from its key, and a longer run extends a shorter one', () => {
    const a = runBandit(rounds(quadratic, 40), { ...base, key: key(9) })
    const b = runBandit(rounds(quadratic, 40), { ...base, key: key(9) })
    const c = runBandit(rounds(quadratic, 40), { ...base, key: key(10) })
    const short = runBandit(rounds(quadratic, 15), { ...base, key: key(9) })
    expect(toFlat(a.plays)).toEqual(toFlat(b.plays))
    expect(toFlat(a.plays)).not.toEqual(toFlat(c.plays))
    expect(toFlat(a.plays).slice(0, 30)).toEqual(toFlat(short.plays))
  })

  it('records loss, cumulative loss and regret on the trace, and its configuration', () => {
    const rec = recorder()
    runBandit(rounds(quadratic, 10), { ...base, key: key(1), comparator: target, tracer: rec })
    expect(metricSeries(rec.run(), 'regret').values).toHaveLength(11)
    expect(metricSeries(rec.run(), 'loss').values).toHaveLength(11)
    const algorithm = banditGradientDescent(rounds(quadratic, 3), { ...base, points: 2 })
    expect(algorithm.name).toBe('banditGradientDescent')
    expect(algorithm.config).toMatchObject({ dim: 2, delta: 0.25, points: 2, rounds: 3, comparator: null })
  })

  it('refuses a radius that leaves no room, a bad dimension or points, and a comparator of the wrong size', () => {
    const losses = rounds(quadratic, 3)
    expect(() => banditGradientDescent(losses, { ...base, delta: 1 })).toThrow(/0 < delta < radius/)
    expect(() => banditGradientDescent(losses, { ...base, delta: 0 })).toThrow(/0 < delta < radius/)
    expect(() => banditGradientDescent(losses, { ...base, dim: 0 })).toThrow(/dim/)
    expect(() => banditGradientDescent(losses, { ...base, points: 3 as 1 })).toThrow(/points/)
    expect(() => banditGradientDescent(losses, { ...base, comparator: [1, 2, 3] })).toThrow(/comparator has 3 entries/)
  })
})
