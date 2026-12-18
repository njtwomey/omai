import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { add, linspace, mul, sin, sub, type Tensor, take, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { ps } from './bases.ts'
import { pspline, psplineGcvPath } from './pspline.ts'

const x = linspace(-1, 1, 50)
const y = add(sin(mul(x, 3)), mul(normal(key(5), [50]), 0.2)) as Tensor
const yValues = toFlat(y)
const xValues = toFlat(x)
const sum = (v: readonly number[]): number => v.reduce((a, b) => a + b, 0)

describe('pspline', () => {
  it('uses cubic B-splines on 15 intervals of the range with a second-difference penalty', () => {
    const fit = pspline(x, y, { lambda: 1, range: [-1, 1] })
    const reference = ps(x, { k: 18, range: [-1, 1] })
    expect(toFlat(fit.basis.knots)).toEqual(toFlat(reference.knots))
    expect(toFlat(fit.basis.knots)).toHaveLength(22)
    expect(toFlat(fit.coef)).toHaveLength(18)
    expect(fit.basis.nullSpaceDimension).toBe(2)
  })

  it('has leverages whose leave-one-out shortcut is the residual of refitting without the point', () => {
    const fit = pspline(x, y, { lambda: 0.5, range: [-1, 1] })
    const residual = toFlat(sub(y, fit.fitted))
    const leverage = toFlat(fit.leverage)
    for (const i of [0, 7, 25, 49]) {
      const keep = Array.from({ length: 50 }, (_, j) => j).filter((j) => j !== i)
      const without = pspline(take(x, keep) as Tensor, take(y, keep) as Tensor, { lambda: 0.5, range: [-1, 1] })
      const predicted = toFlat(without.evaluate([xValues[i] ?? 0]))[0] ?? Number.NaN
      expect((yValues[i] ?? 0) - predicted).toBeCloseTo((residual[i] ?? 0) / (1 - (leverage[i] ?? 0)), 9)
    }
    expect(sum(leverage)).toBeCloseTo(fit.edf, 10)
    expect(leverage.every((h) => h > 0 && h < 1)).toBe(true)
  })

  it('has the GCV score of its residuals and degrees of freedom, and the minimiser found beats the whole scan', () => {
    const fit = pspline(x, y, { range: [-1, 1] })
    expect(fit.gcv).toBeCloseTo((50 * fit.rss) / (50 - fit.edf) ** 2, 12)
    const scan = fit.search
    expect(scan).toBeDefined()
    expect(toFlat(scan?.gcv as Tensor).every((g) => g >= fit.gcv - 1e-12)).toBe(true)
    for (const shift of [-0.3, 0.3]) {
      const other = pspline(x, y, { lambda: fit.lambda * Math.exp(shift), range: [-1, 1] })
      expect(other.gcv).toBeGreaterThanOrEqual(fit.gcv - 1e-12)
    }
    expect(fit.lambda).toBeGreaterThan(0)
  })

  it('gives the null space of the penalty when it is heavy and the regression spline when it is absent', () => {
    const line = (v: number): number => 1 + 2 * v
    const lineY = tensor(xValues.map(line))
    const heavy = pspline(x, lineY, { lambda: 1e8, range: [-1, 1] })
    expect(heavy.edf).toBeCloseTo(2, 4)
    expect(toFlat(heavy.evaluate([0.5]))[0]).toBeCloseTo(2, 6)
    expect(toFlat(heavy.derivative([0.2], 1))[0]).toBeCloseTo(2, 5)
    const order1 = pspline(x, y, { lambda: 1e8, order: 1, range: [-1, 1] })
    expect(order1.edf).toBeCloseTo(1, 3)
    const plain = pspline(x, y, { lambda: 0, segments: 5, range: [-1, 1] })
    expect(plain.edf).toBeCloseTo(8, 8)
    // Least squares: the residual is orthogonal to every basis function.
    const residual = sub(y, plain.fitted) as Value
    const orthogonal = (plain.basis.X as Tensor).shape[1] ?? 0
    expect(orthogonal).toBe(8)
    const design = toFlat(plain.basis.X as Tensor)
    for (let c = 0; c < 8; c++) {
      const column = Array.from({ length: 50 }, (_, i) => design[i * 8 + c] ?? 0)
      expect(sum(column.map((v, i) => v * (toFlat(residual)[i] ?? 0)))).toBeCloseTo(0, 9)
    }
  })

  it('evaluates the fitted curve at the data as the fitted values, and its derivative as the difference quotient', () => {
    const fit = pspline(x, y, { lambda: 2, range: [-1, 1] })
    const at = toFlat(fit.evaluate(x))
    toFlat(fit.fitted).forEach((v, i) => {
      expect(at[i]).toBeCloseTo(v, 10)
    })
    const h = 1e-5
    const [up, down] = [toFlat(fit.evaluate([0.3 + h]))[0] ?? 0, toFlat(fit.evaluate([0.3 - h]))[0] ?? 0]
    expect(toFlat(fit.derivative([0.3], 1))[0]).toBeCloseTo((up - down) / (2 * h), 5)
  })

  it('has an effective degrees of freedom that falls as the smoothing grows, and a GCV path of the same length', () => {
    const logs = [-6, -3, 0, 3, 6, 9]
    const path = psplineGcvPath(x, y, logs, { range: [-1, 1] })
    const edf = toFlat(path.edf)
    expect(toFlat(path.gcv)).toHaveLength(6)
    edf.slice(1).forEach((v, i) => {
      expect(v).toBeLessThan(edf[i] ?? Number.NaN)
    })
    expect(edf[0]).toBeGreaterThan(10)
    expect(edf.at(-1)).toBeLessThan(2.5)
  })

  it('refuses x and y of different lengths, a negative smoothing parameter and a segment count that is not positive', () => {
    expect(() => pspline(x, [1, 2, 3])).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => pspline(x, y, { lambda: -1 })).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => pspline(x, y, { segments: 0 })).toThrow(expect.objectContaining({ code: 'value' }))
  })
})
