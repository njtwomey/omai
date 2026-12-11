import { describe, expect, it } from 'vitest'
import { ddot } from '../numerics/linalg/index.ts'
import { lgamma } from '../numerics/special/index.ts'
import { Generator, key } from '../random/index.ts'
import { item, toFlat } from '../tensor/index.ts'
import { coinBetting, coinBettingRegretBound } from './coin-betting.ts'
import { linearLosses, type OnlineLearner, runOnline } from './online.ts'

const lg = (x: number): number => item(lgamma(x))

/** The (shifted) KT potential of an initial wealth: the closed form that the wealth of the bettor must follow for +-1 coins. */
function potential(t: number, x: number, eps: number, delta: number): number {
  const half = (t + delta + 1) / 2
  const log =
    t * Math.LN2 + lg(delta + 1) + lg(half + x / 2) + lg(half - x / 2) - 2 * lg((delta + 1) / 2) - lg(t + delta + 1)
  return eps * Math.exp(log)
}

/** The regret curve of a learner on gradients against a fixed point u, by the kernel contract. */
function regretCurve<S>(learner: OnlineLearner<S>, grads: number[][], u: number[]): number[] {
  let state = learner.init(u.length)
  let regret = 0
  return grads.map((g, t) => {
    const gradient = Float64Array.from(g)
    regret += ddot(gradient, learner.play(state)) - ddot(gradient, u)
    state = learner.update(state, gradient, t + 1)
    return regret
  })
}

const T = 120
const uniforms = Array.from(toFlat(new Generator(key(3)).uniform([T])))
const scalar = (f: (t: number) => number): number[][] => Array.from({ length: T }, (_, t) => [f(t)])
const unit = (v: number[]): number[] => {
  const n = Math.hypot(...v)
  return v.map((a) => a / n)
}
const gaussians = Array.from(toFlat(new Generator(key(8)).normal([T, 3])))

describe('coinBetting', () => {
  it('has the wealth of the KT potential for coins of plus and minus one, shifted or not', () => {
    const coins = [1, 1, -1, 1, 1, -1, -1, 1, 1, 1, -1, 1, 1, 1, -1]
    for (const [eps, bettor, shift] of [
      [1, 'kt', 0],
      [0.7, 'kt', 0],
      [0.7, 'shiftedKt', 3.7],
    ] as const) {
      const learner = coinBetting({ initialWealth: eps, bettor, ...(bettor === 'kt' ? {} : { shift }) })
      let state = learner.init(1)
      let total = 0
      coins.forEach((c, t) => {
        // A coin c is the gradient -c.
        state = learner.update(state, Float64Array.from([-c]), t + 1)
        total += c
        const want = potential(t + 1, total, eps, shift)
        expect(state.wealth / want).toBeCloseTo(1, 10)
        // The next round is round t + 2 (t counts from 0): its betting fraction is (sum of coins) / (t + 2 + shift).
        expect(learner.play(state)[0]).toBeCloseTo((want * total) / (t + 2 + shift), 10)
      })
    }
  })

  it('plays 0 first, and the shifted bettor with shift 0 is the KT bettor', () => {
    const kt = coinBetting()
    const shifted = coinBetting({ bettor: 'shiftedKt', shift: 0 })
    expect(Array.from(kt.play(kt.init(3)))).toEqual([0, 0, 0])
    let a = kt.init(2)
    let b = shifted.init(2)
    for (let t = 0; t < 10; t++) {
      const g = Float64Array.from([Math.sin(t) * 0.6, Math.cos(2 * t) * 0.7])
      a = kt.update(a, g, t + 1)
      b = shifted.update(b, g, t + 1)
      expect(Array.from(b.x)).toEqual(Array.from(a.x))
      expect(b.wealth).toBe(a.wealth)
    }
    // A larger shift bets more cautiously on the same coins.
    const slow = coinBetting({ bettor: 'shiftedKt', shift: 20 })
    let c = slow.init(2)
    for (let t = 0; t < 10; t++)
      c = slow.update(c, Float64Array.from([Math.sin(t) * 0.6, Math.cos(2 * t) * 0.7]), t + 1)
    expect(Math.hypot(...Array.from(c.x))).toBeLessThan(Math.hypot(...Array.from(a.x)))
  })

  it('keeps the regret under the KT bound for every comparator, in one and three dimensions', () => {
    const sequences: Record<string, number[][]> = {
      winning: scalar(() => -1),
      losing: scalar(() => 1),
      alternating: scalar((t) => (t % 2 === 0 ? -1 : 1)),
      blocks: scalar((t) => (Math.floor(t / 20) % 2 === 0 ? -1 : 1)),
      biased: scalar((t) => ((uniforms[t] ?? 0) < 0.7 ? -1 : 1)),
      small: scalar((t) => 0.3 * Math.sin(t / 5)),
    }
    for (const [name, grads] of Object.entries(sequences)) {
      for (const u of [0, 0.5, 2, 10, -3]) {
        const curve = regretCurve(coinBetting(), grads, [u])
        curve.forEach((r, t) => {
          if (r > coinBettingRegretBound(t + 1, Math.abs(u)) + 1e-9) throw new Error(`${name} u=${u} t=${t}: ${r}`)
        })
      }
    }
    // Three dimensions, gradients of norm one with a drift along the first axis.
    const rows = Array.from({ length: T }, (_, t) =>
      unit([-1 + 0.4 * (gaussians[3 * t] ?? 0), 0.4 * (gaussians[3 * t + 1] ?? 0), 0.4 * (gaussians[3 * t + 2] ?? 0)]),
    )
    for (const u of [
      [0, 0, 0],
      [3, 0, 0],
      [0, -1, 0],
      [1, 1, 1],
      [20, 0, 0],
    ]) {
      const curve = regretCurve(coinBetting(), rows, u)
      curve.forEach((r, t) => {
        if (r > coinBettingRegretBound(t + 1, Math.hypot(...u)) + 1e-9) throw new Error(`3-d u=${u} t=${t}: ${r}`)
      })
    }
  })

  it('rescales with the gradient bound and refuses a gradient above it', () => {
    const grads = [0.9, -0.4, 0.7, 0.2, -0.8, 0.5].map((v) => [v])
    const base = coinBetting()
    const scaled = coinBetting({ gradientBound: 5 })
    let a = base.init(1)
    let b = scaled.init(1)
    grads.forEach((g, t) => {
      a = base.update(a, Float64Array.from(g), t + 1)
      b = scaled.update(b, Float64Array.from([5 * (g[0] ?? 0)]), t + 1)
      expect(b.x[0]).toBeCloseTo(a.x[0] ?? Number.NaN, 12)
      expect(b.wealth).toBeCloseTo(a.wealth, 12)
    })
    expect(() => base.update(base.init(2), Float64Array.from([0.8, 0.8]), 1)).toThrow(/exceeds the gradient bound/)
    // Regret in the original units is L times the bound of the unit problem.
    const big = grads.map((g) => [5 * (g[0] ?? 0)])
    regretCurve(coinBetting({ gradientBound: 5 }), big, [2]).forEach((r, t) => {
      expect(r).toBeLessThanOrEqual(coinBettingRegretBound(t + 1, 2, 1, 5) + 1e-9)
    })
  })

  it('learns the minimiser of an absolute-value loss without a step size, whatever its scale', () => {
    for (const target of [0.3, 3, 8]) {
      const rounds = 300
      let state = coinBetting().init(1)
      const learner = coinBetting()
      state = learner.init(1)
      let average = 0
      for (let t = 0; t < rounds; t++) {
        const x = learner.play(state)[0] ?? 0
        average += x / rounds
        // The gradient of |x - target| is the sign of x - target.
        state = learner.update(state, Float64Array.from([Math.sign(x - target) || 0]), t + 1)
      }
      // The regret bound turns into a bound on the loss of the average play: f(average) - f(target) <= regret / T.
      expect(Math.abs(average - target)).toBeLessThanOrEqual(coinBettingRegretBound(rounds, target) / rounds + 1e-9)
      // And in practice it is far closer than the guarantee.
      expect(Math.abs(average - target)).toBeLessThan(0.15 * Math.max(1, target))
    }
  })

  it('runs under runOnline with the regret against a comparator', () => {
    const grads = scalar((t) => ((uniforms[t] ?? 0) < 0.65 ? -1 : 1)).slice(0, 60)
    const u = 1.5
    const run = runOnline(coinBetting(), linearLosses(grads), { dim: 1, comparator: [u] })
    const curve = regretCurve(coinBetting(), grads, [u])
    toFlat(run.regret).forEach((r, t) => {
      expect(r).toBeCloseTo(curve[t] ?? Number.NaN, 10)
    })
    expect(toFlat(run.plays)[0]).toBe(0)
  })

  it('refuses options that make no sense', () => {
    expect(() => coinBetting({ initialWealth: 0 })).toThrow(/initialWealth/)
    expect(() => coinBetting({ gradientBound: -1 })).toThrow(/gradientBound/)
    expect(() => coinBetting({ bettor: 'shiftedKt' })).toThrow(/shift/)
    expect(() => coinBetting({ bettor: 'shiftedKt', shift: -1 })).toThrow(/shift/)
  })
})

describe('coinBettingRegretBound', () => {
  it('is the bound of Corollary 5 (values from an independent evaluation)', () => {
    expect(coinBettingRegretBound(100, 1)).toBeCloseTo(36.176401284413416, 10)
    expect(coinBettingRegretBound(100, 0)).toBeCloseTo(0.9792446251289703, 12)
    expect(coinBettingRegretBound(50, 2.5, 0.3)).toBeCloseTo(69.30801092644462, 10)
    expect(coinBettingRegretBound(1, 0.5)).toBeCloseTo(1.4899256683794317, 12)
  })

  it('grows with the horizon and the norm, is 0 before the first round and scales with the gradient bound', () => {
    expect(coinBettingRegretBound(0, 5)).toBe(0)
    expect(coinBettingRegretBound(200, 1)).toBeGreaterThan(coinBettingRegretBound(100, 1))
    expect(coinBettingRegretBound(100, 3)).toBeGreaterThan(coinBettingRegretBound(100, 1))
    expect(coinBettingRegretBound(100, 1, 1, 4)).toBeCloseTo(4 * coinBettingRegretBound(100, 1), 10)
  })

  it('refuses negative or empty arguments', () => {
    expect(() => coinBettingRegretBound(-1, 1)).toThrow(/rounds/)
    expect(() => coinBettingRegretBound(10, -1)).toThrow(/\|u\|/)
    expect(() => coinBettingRegretBound(10, 1, 0)).toThrow(/initialWealth/)
    expect(() => coinBettingRegretBound(10, 1, 1, 0)).toThrow(/gradientBound/)
  })
})
