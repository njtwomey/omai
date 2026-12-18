import { describe, expect, it } from 'vitest'
import { hastieTibshiraniCoupling, pairwiseCoupling } from './coupling.ts'

/** The pairwise probabilities a distribution implies under the Bradley-Terry model. */
const implied = (p: readonly number[]): number[][] => p.map((a, i) => p.map((b, j) => (i === j ? 0 : a / (a + b))))

describe('coupling', () => {
  const truth = [0.5, 0.25, 0.15, 0.1]

  it('both methods recover a distribution from the pairwise probabilities it implies', () => {
    for (const [i, v] of pairwiseCoupling(implied(truth), { exact: true }).entries())
      expect(v).toBeCloseTo(truth[i] as number, 10)
    for (const [i, v] of hastieTibshiraniCoupling(implied(truth)).entries())
      expect(v).toBeCloseTo(truth[i] as number, 9)
  })

  it('gives the worked example of the four-class note, and libsvm stops short of the exact solution', () => {
    const r = [
      [0, 0.6, 0.45, 0.9],
      [0.4, 0, 0.7, 0.8],
      [0.55, 0.3, 0, 0.7],
      [0.1, 0.2, 0.3, 0],
    ]
    const round = (p: number[]) => p.map((v) => Math.round(v * 1000) / 1000)
    expect(round(pairwiseCoupling(r))).toEqual([0.345, 0.335, 0.242, 0.078])
    expect(Math.abs((pairwiseCoupling(r)[0] as number) - 0.34655)).toBeGreaterThan(1e-3)
    expect(round(pairwiseCoupling(r, { exact: true }))).toEqual([0.347, 0.333, 0.242, 0.078])
    expect(round(hastieTibshiraniCoupling(r))).toEqual([0.358, 0.338, 0.23, 0.075])
  })

  it('weighs pairs by the rows they were judged on', () => {
    const r = [
      [0, 0.9, 0.5],
      [0.1, 0, 0.5],
      [0.5, 0.5, 0],
    ]
    const counts = [
      [0, 100, 1],
      [100, 0, 1],
      [1, 1, 0],
    ]
    const p = hastieTibshiraniCoupling(r, { counts })
    expect((p[0] as number) / ((p[0] as number) + (p[1] as number))).toBeCloseTo(0.9, 2)
  })
})
