import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import {
  computeOptimal,
  dataConstrainedLoss,
  effectiveTokens,
  fitScalingLaw,
  inferenceOptimal,
  type ScalingLaw,
  type ScalingRun,
  scalingLawLoss,
  tokensForLoss,
} from './scaling-laws.ts'

// Besiroglu et al. (2024)'s refit of Hoffmann et al.: about 20 tokens per parameter at the optimum.
const law: ScalingLaw = { E: 1.8172, A: 482.01, B: 2085.43, alpha: 0.3478, beta: 0.3658 }
const relative = (got: number, want: number): number => Math.abs(got / want - 1)

/** Runs of every size at every tokens-per-parameter multiple, with log-loss noise from a seeded normal. */
const runsOf = (truth: ScalingLaw, noise: number, seed = 1): ScalingRun[] => {
  const sizes = [1e7, 3e7, 1e8, 3e8, 1e9, 3e9]
  const multiples = [5, 20, 80, 320]
  const z = toFlat(normal(key(seed), [sizes.length * multiples.length]))
  return sizes.flatMap((n, i) =>
    multiples.map((r, j) => ({
      n,
      d: r * n,
      loss: scalingLawLoss(truth, n, r * n) * Math.exp(noise * (z[i * multiples.length + j] as number)),
    })),
  )
}

describe('fitScalingLaw', () => {
  const starts = [
    [6, 7, 0.3, 0.3, 0.5],
    [5, 5, 0.5, 0.5, 0],
  ]

  it('recovers the constants of runs drawn from a law without noise', () => {
    const fit = fitScalingLaw(runsOf(law, 0), { starts })
    for (const name of ['E', 'A', 'B', 'alpha', 'beta'] as const)
      expect(relative(fit[name], law[name]), name).toBeLessThan(1e-5)
    expect(fit.cost).toBeLessThan(1e-14)
    expect(fit.names).toEqual(['E', 'A', 'B', 'alpha', 'beta'])
    expect(fit.pcov.shape).toEqual([5, 5])
    expect(Math.max(...toFlat(fit.pcov).map(Math.abs))).toBeLessThan(1e-6)
  })

  it('finds the same law from the default grid of starts', () => {
    const fit = fitScalingLaw(runsOf(law, 0))
    expect(relative(fit.alpha, law.alpha)).toBeLessThan(1e-5)
    expect(relative(fit.E, law.E)).toBeLessThan(1e-5)
  })

  it('predicts held-out losses under noise, with a cost near the noise it was given', () => {
    const noise = 0.003
    const runs = runsOf(law, noise, 7)
    const fit = fitScalingLaw(runs, { starts })
    // Half the sum of squared log residuals is about runs * noise^2 / 2, less the parameters the fit absorbs.
    expect(fit.cost).toBeGreaterThan(0.25 * runs.length * noise * noise)
    expect(fit.cost).toBeLessThan(0.75 * runs.length * noise * noise)
    for (const [n, d] of [
      [2e8, 4e9],
      [5e9, 1e11],
    ] as const)
      expect(relative(scalingLawLoss(fit, n, d), scalingLawLoss(law, n, d))).toBeLessThan(0.01)
    // The covariance is a covariance: symmetric, with positive variances, and E's row is first.
    const p = toFlat(fit.pcov)
    for (let i = 0; i < 5; i++) {
      expect(p[i * 5 + i]).toBeGreaterThan(0)
      for (let j = 0; j < 5; j++)
        expect(Math.abs((p[i * 5 + j] as number) - (p[j * 5 + i] as number))).toBeLessThan(
          1e-9 * Math.abs(p[i * 5 + i] as number) + 1e-12,
        )
    }
  })

  it('drops the irreducible term when asked: four constants, E = 0, drawn from E = 0 and recovered', () => {
    const pure: ScalingLaw = { E: 0, A: 300, B: 900, alpha: 0.3, beta: 0.35 }
    const fit = fitScalingLaw(runsOf(pure, 0), {
      irreducible: false,
      starts: [
        [5, 6, 0.3, 0.3],
        [4, 4, 0.5, 0.5],
      ],
    })
    expect(fit.E).toBe(0)
    expect(fit.names).toEqual(['A', 'B', 'alpha', 'beta'])
    expect(fit.pcov.shape).toEqual([4, 4])
    for (const name of ['A', 'B', 'alpha', 'beta'] as const)
      expect(relative(fit[name], pure[name]), name).toBeLessThan(1e-5)
  })

  it('resists an outlier with a robust loss better than plain least squares does', () => {
    const runs = runsOf(law, 0).map((r, i) => (i === 9 ? { ...r, loss: r.loss * 1.15 } : r))
    const error = (fit: ScalingLaw): number => relative(scalingLawLoss(fit, 4e8, 1e10), scalingLawLoss(law, 4e8, 1e10))
    const plain = fitScalingLaw(runs, { starts })
    const robust = fitScalingLaw(runs, { starts, loss: 'soft_l1', fScale: 0.01 })
    expect(error(robust)).toBeLessThan(error(plain))
    expect(error(robust)).toBeLessThan(0.005)
  })

  it('has no covariance when the runs only just determine the constants, and refuses what it cannot fit', () => {
    const five = runsOf(law, 0)
      .filter((_, i) => i % 5 === 0)
      .slice(0, 5)
    const fit = fitScalingLaw(five, { starts })
    expect(toFlat(fit.pcov).every((v) => v === Number.POSITIVE_INFINITY)).toBe(true)
    expect(() => fitScalingLaw(five.slice(0, 4), { starts })).toThrow(/5 constants need at least 5 runs/)
    expect(() => fitScalingLaw([...five, { n: 1e8, d: -1, loss: 2 }], { starts })).toThrow(/positive, finite/)
    expect(() => fitScalingLaw(runsOf(law, 0), { starts: [[1, 2, 3]] })).toThrow(/a start needs 5 numbers/)
  })
})

describe('allocations of a law', () => {
  it('splits a budget where the loss is lowest: 6 N D = C, a zero derivative, and no point of a fine grid below it', () => {
    const c = 5.76e23
    const best = computeOptimal(law, c)
    expect(relative(6 * best.n * best.d, c)).toBeLessThan(1e-12)
    expect(Math.abs(best.loss - scalingLawLoss(law, best.n, best.d))).toBeLessThan(1e-15)
    const along = (factor: number): number => scalingLawLoss(law, best.n * factor, c / (6 * best.n * factor))
    expect(Math.abs(along(1.001) - along(0.999))).toBeLessThan(1e-9)
    let lowest = Number.POSITIVE_INFINITY
    for (let u = Math.log(1e9); u < Math.log(1e13); u += 0.002)
      lowest = Math.min(lowest, scalingLawLoss(law, Math.exp(u), c / (6 * Math.exp(u))))
    expect(best.loss).toBeLessThanOrEqual(lowest + 1e-12)
    expect(lowest - best.loss).toBeLessThan(1e-6)
    // The refit's well-known ratio of roughly 20 tokens per parameter.
    expect(best.d / best.n).toBeGreaterThan(15)
    expect(best.d / best.n).toBeLessThan(25)
    // N grows as C^(beta / (alpha + beta)).
    const more = computeOptimal(law, 10 * c)
    expect(relative(more.n / best.n, 10 ** (law.beta / (law.alpha + law.beta)))).toBeLessThan(1e-12)
  })

  it('has tokensForLoss invert the law in D, and Infinity out of reach', () => {
    for (const [n, d] of [
      [1e8, 2e9],
      [3e10, 1e12],
    ] as const) {
      const loss = scalingLawLoss(law, n, d)
      expect(relative(tokensForLoss(law, n, loss), d)).toBeLessThan(1e-12)
    }
    expect(tokensForLoss(law, 1e8, law.E + law.A / 1e8 ** law.alpha)).toBe(Number.POSITIVE_INFINITY)
    expect(tokensForLoss(law, 1e8, 1)).toBe(Number.POSITIVE_INFINITY)
  })

  it('finds the model size of least lifetime FLOPs at a loss, as a grid search does, smaller with more inference', () => {
    const loss = 2
    const lifetime = (n: number, t: number): number => 6 * n * tokensForLoss(law, n, loss) + 2 * n * t
    const sizes: number[] = []
    for (const t of [0, 1e12, 1e13, 1e14]) {
      const r = inferenceOptimal(law, loss, t)
      expect(relative(r.total, r.training + r.inference)).toBeLessThan(1e-15)
      expect(relative(r.d, tokensForLoss(law, r.n, loss))).toBeLessThan(1e-12)
      expect(Math.abs(scalingLawLoss(law, r.n, r.d) - loss)).toBeLessThan(1e-9)
      // No size on a fine grid is cheaper, and the two neighbours of the optimum cost more.
      let cheapest = Number.POSITIVE_INFINITY
      for (let u = Math.log(1e8); u < Math.log(1e13); u += 0.001)
        cheapest = Math.min(cheapest, lifetime(Math.exp(u), t))
      expect(r.total).toBeLessThanOrEqual(cheapest * (1 + 1e-12))
      expect(cheapest / r.total).toBeLessThan(1 + 1e-6)
      expect(lifetime(r.n * 1.05, t)).toBeGreaterThan(r.total)
      expect(lifetime(r.n / 1.05, t)).toBeGreaterThan(r.total)
      sizes.push(r.n)
    }
    expect(sizes[0]).toBeGreaterThan(sizes[1] as number)
    expect(sizes[1]).toBeGreaterThan(sizes[2] as number)
    expect(sizes[2]).toBeGreaterThan(sizes[3] as number)
  })

  it('is the compute-optimal model for its loss when nothing is served', () => {
    const r = inferenceOptimal(law, 2, 0)
    const best = computeOptimal(law, 6 * r.n * r.d)
    expect(relative(best.n, r.n)).toBeLessThan(1e-6)
    expect(relative(best.d, r.d)).toBeLessThan(1e-6)
  })

  it('refuses a loss at or below E, a negative inference load and a law with a bad constant', () => {
    expect(() => inferenceOptimal(law, 1.8, 1e12)).toThrow(/not above E/)
    expect(() => inferenceOptimal(law, 2, -1)).toThrow(/cannot be negative/)
    expect(() => computeOptimal({ ...law, A: 0 }, 1e20)).toThrow(/positive A, B, alpha and beta/)
    expect(() => computeOptimal(law, 0)).toThrow(/budget must be positive/)
  })
})

describe('the data-constrained law', () => {
  it('counts a first pass in full and later epochs for less, up to U (1 + R*)', () => {
    expect(effectiveTokens(100, 80)).toBe(80)
    expect(effectiveTokens(100, 100)).toBe(100)
    const [u, r] = [100, 5]
    expect(Math.abs(effectiveTokens(u, 400, r) - (u + u * r * (1 - Math.exp(-3 / r))))).toBeLessThan(1e-12)
    let previous = 0
    for (const epochs of [1, 2, 4, 8, 16, 64, 1024]) {
      const e = effectiveTokens(u, epochs * u, r)
      expect(e).toBeGreaterThanOrEqual(previous)
      expect(e).toBeLessThanOrEqual(epochs * u)
      expect(e).toBeLessThanOrEqual(u * (1 + r) + 1e-9)
      previous = e
    }
    expect(Math.abs(effectiveTokens(u, 1e9, r) - u * (1 + r))).toBeLessThan(1e-6)
    // A long half-life makes repeats nearly as good as fresh tokens.
    expect(relative(effectiveTokens(u, 400, 1e6), 400)).toBeLessThan(2e-6)
    expect(() => effectiveTokens(0, 5)).toThrow(/must be positive/)
  })

  it('is the plain law for fresh data and a small model, and worse with repeats or surplus parameters', () => {
    const c4: ScalingLaw = { E: 1.87, A: 521, B: 1488, alpha: 0.353, beta: 0.353 }
    const unique = 1e10
    // The size compute-optimal for U tokens: G^2 U when alpha = beta.
    const g = ((c4.alpha * c4.A) / (c4.beta * c4.B)) ** (1 / (c4.alpha + c4.beta))
    const optimal = g ** 2 * unique
    expect(dataConstrainedLoss(c4, optimal / 2, unique, unique)).toBe(scalingLawLoss(c4, optimal / 2, unique))
    expect(dataConstrainedLoss(c4, optimal, unique, unique)).toBeCloseTo(scalingLawLoss(c4, optimal, unique), 12)
    const repeated = dataConstrainedLoss(c4, optimal, 4 * unique, unique)
    expect(repeated).toBeGreaterThan(scalingLawLoss(c4, optimal, 4 * unique))
    expect(repeated).toBeLessThan(scalingLawLoss(c4, optimal, unique))
    const surplus = dataConstrainedLoss(c4, 8 * optimal, unique, unique)
    expect(surplus).toBeGreaterThan(scalingLawLoss(c4, 8 * optimal, unique))
    expect(surplus).toBeLessThan(scalingLawLoss(c4, optimal, unique))
    // The limit of endless repeats and endless parameters: the law at U (1 + R*) tokens and optimal (1 + R*_N) parameters.
    const limit = dataConstrainedLoss(c4, 1e6 * optimal, 1e6 * unique, unique)
    expect(Math.abs(limit - scalingLawLoss(c4, optimal * (1 + 5.31), unique * (1 + 15.39)))).toBeLessThan(1e-6)
    expect(() => dataConstrainedLoss(c4, 0, 1, 1)).toThrow(/must be positive/)
  })
})
