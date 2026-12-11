import { describe, expect, it } from 'vitest'
import { ndtri } from '../numerics/special/index.ts'
import { toFlat } from '../tensor/index.ts'
import * as S from './index.ts'

// Normal quantiles at equally spaced probabilities: a smooth deterministic sample of N(0, 1).
const normalSample = (n: number): number[] =>
  Array.from(toFlat(ndtri(Array.from({ length: n }, (_, i) => (i + 0.5) / n))))
// A bimodal sample: normal quantiles around -2 and 2.
const bimodal = [...normalSample(100).map((v) => v * 0.7 - 2), ...normalSample(100).map((v) => v * 0.7 + 2)]
const small = [1, 2, 2, 3, 3, 3, 4, 4, 5, 9, 10, 10.5]

/** The psi functional by the definition: the double sum of the Gaussian derivative written out by its Hermite polynomial. */
function psiByDefinition(x: readonly number[], order: 4 | 6, g: number): number {
  const n = x.length
  let sum = 0
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const u = ((x[i] ?? 0) - (x[j] ?? 0)) / g
      const u2 = u * u
      const poly = order === 4 ? u2 * u2 - 6 * u2 + 3 : u2 * u2 * u2 - 15 * u2 * u2 + 45 * u2 - 15
      sum += (poly * Math.exp(-u2 / 2)) / Math.sqrt(2 * Math.PI)
    }
  return sum / (n * (n - 1) * g ** (order + 1))
}

describe('densityFunctional', () => {
  it('equals the double sum of the Gaussian derivative at every pair, the diagonal included', () => {
    for (const order of [4, 6] as const)
      expect(S.densityFunctional(small, order, 1.7)).toBeCloseTo(psiByDefinition(small, order, 1.7), 12)
  })

  it('has the value worked by hand for three points', () => {
    // pairs at distance 1 (twice) and 2 once, pilot 1: (2 (2 phi4(1) + phi4(2)) + 3 phi4(0)) / (6)
    const phi4 = (u: number): number => ((u ** 4 - 6 * u * u + 3) * Math.exp((-u * u) / 2)) / Math.sqrt(2 * Math.PI)
    expect(S.densityFunctional([-1, 0, 1], 4, 1)).toBeCloseTo((2 * (2 * phi4(1) + phi4(2)) + 3 * phi4(0)) / 6, 12)
  })

  it('is close with the pairs counted on 1000 bins, and refuses a pilot that is not positive', () => {
    const exact = S.densityFunctional(bimodal, 4, 0.5)
    expect(Math.abs(S.densityFunctional(bimodal, 4, 0.5, { binned: 1000 }) / exact - 1)).toBeLessThan(0.01)
    expect(() => S.densityFunctional(small, 4, 0)).toThrow(/pilot/)
    expect(() => S.densityFunctional([1], 4, 1)).toThrow(/at least 2/)
  })
})

describe('bandwidthSheatherJones', () => {
  const x = normalSample(200)

  it('is close to the optimal bandwidth of a normal sample, and not far from the normal-reference rules', () => {
    const optimal = 1.059 * 200 ** -0.2
    const h = S.bandwidthSheatherJones(x)
    expect(Math.abs(h / optimal - 1)).toBeLessThan(0.15)
    expect(Math.abs(S.bandwidthSheatherJones(x, { method: 'dpi' }) / optimal - 1)).toBeLessThan(0.2)
  })

  it('follows a change of location and scale, and the binned pair counts give the same bandwidth to a tenth of a percent', () => {
    const h = S.bandwidthSheatherJones(bimodal)
    const moved = bimodal.map((v) => 3 * v + 7)
    expect(S.bandwidthSheatherJones(moved)).toBeCloseTo(3 * h, 8)
    expect(Math.abs(S.bandwidthSheatherJones(bimodal, { binned: 1000 }) / h - 1)).toBeLessThan(1e-3)
  })

  it('resolves two well separated modes with a smaller bandwidth than Silverman, which oversmooths them', () => {
    expect(S.bandwidthSheatherJones(bimodal)).toBeLessThan(0.8 * S.bandwidthSilverman(bimodal))
  })

  it('refuses a constant sample', () => {
    expect(() => S.bandwidthSheatherJones([2, 2, 2, 2])).toThrow(/spread/)
  })
})

describe('bandwidthImprovedSheatherJones', () => {
  it('is close to the optimal bandwidth of a normal sample and to the solve-the-equation rule on a bimodal one', () => {
    const optimal = 1.059 * 200 ** -0.2
    expect(Math.abs(S.bandwidthImprovedSheatherJones(normalSample(200)) / optimal - 1)).toBeLessThan(0.25)
    const sj = S.bandwidthSheatherJones(bimodal)
    expect(Math.abs(S.bandwidthImprovedSheatherJones(bimodal) / sj - 1)).toBeLessThan(0.15)
  })

  it('follows a change of location and scale exactly, the grid being tied to the range', () => {
    const h = S.bandwidthImprovedSheatherJones(bimodal)
    expect(S.bandwidthImprovedSheatherJones(bimodal.map((v) => 3 * v + 7))).toBeCloseTo(3 * h, 8)
  })

  it('refuses fewer than two distinct values', () => {
    expect(() => S.bandwidthImprovedSheatherJones([1, 1, 1])).toThrow(/two distinct/)
  })
})

describe('gaussianKde with a plug-in bandwidth', () => {
  it('takes the selected bandwidth as its kernel standard deviation', () => {
    for (const [rule, select] of [
      ['sheather-jones', S.bandwidthSheatherJones],
      ['isj', S.bandwidthImprovedSheatherJones],
    ] as const) {
      const kde = S.gaussianKde(bimodal, { bandwidth: rule })
      const h = select(bimodal)
      const covariance = toFlat(kde.covariance)[0] ?? 0
      expect(Math.sqrt(covariance)).toBeCloseTo(h, 10)
    }
  })

  it('is univariate', () => {
    expect(() =>
      S.gaussianKde(
        [
          [0, 0],
          [1, 1],
          [2, 0],
        ],
        { bandwidth: 'isj' },
      ),
    ).toThrow(/univariate/)
  })
})
