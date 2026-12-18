import { describe, expect, it } from 'vitest'
import { toFlat } from '../tensor/index.ts'
import { multiFidelityGp } from './multi-fidelity.ts'
import { gpRegression } from './regression.ts'

// Forrester, Sobester and Keane's pair: the cheap function is half the expensive one plus a line.
const fine = (v: number): number => (6 * v - 2) ** 2 * Math.sin(12 * v - 4)
const coarse = (v: number): number => 0.5 * fine(v) + 10 * (v - 0.5) - 5
const cheap = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
const low = { x: cheap.map((v) => [v]), y: cheap.map(coarse) }
const x = [[0], [0.4], [0.6], [1]]
const y = x.map(([v = 0]) => fine(v))
const queries = [0.05, 0.25, 0.45, 0.75, 0.85]
const rows = queries.map((v) => [v])
const worst = (got: readonly number[], want: readonly number[]): number =>
  Math.max(...got.map((v, i) => Math.abs(v - (want[i] as number))))

describe('multi-fidelity Gaussian process', () => {
  const fitted = multiFidelityGp.with({ low }).fit({ x, y })

  it('finds that the expensive function carries twice the cheap one, and predicts it from four points', () => {
    expect(fitted.rho).toBeCloseTo(2, 2)
    expect(worst(toFlat(fitted.predict(rows)) as number[], queries.map(fine))).toBeLessThan(0.1)
    const alone = toFlat(gpRegression.fit({ x, y }).predict(rows)) as number[]
    expect(worst(alone, queries.map(fine))).toBeGreaterThan(3)
  })

  it('passes through both sets of evaluations with no uncertainty there', () => {
    const high = fitted.predictWithStd(x)
    expect(worst(toFlat(high.mean) as number[], y)).toBeLessThan(1e-3)
    expect(Math.max(...(toFlat(high.std) as number[]))).toBeLessThan(1e-2)
    expect(worst(toFlat(fitted.predictLow(low.x).mean) as number[], low.y)).toBeLessThan(1e-3)
  })

  it('gives the same answer in any units', () => {
    const big = multiFidelityGp
      .with({ low: { x: low.x, y: low.y.map((v) => v * 1e200) } })
      .fit({ x, y: y.map((v) => v * 1e200) })
    const got = (toFlat(big.predict(rows)) as number[]).map((v) => v / 1e200)
    expect(worst(got, toFlat(fitted.predict(rows)) as number[])).toBeLessThan(1e-3)
  })

  it('refuses fidelities of different widths', () => {
    expect(() =>
      multiFidelityGp.with({ low }).fit({
        x: [
          [0, 1],
          [1, 0],
        ],
        y: [0, 1],
      }),
    ).toThrow(/same number of columns/)
  })
})
