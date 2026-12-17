import { describe, expect, it } from 'vitest'
import { makeSmoothingSpline } from '../../numerics/interpolate/index.ts'
import {
  abs,
  div,
  linspace,
  max,
  mul,
  square,
  sub,
  sum,
  type Tensor,
  tensor,
  toFlat,
  zeros,
} from '../../tensor/index.ts'
import { splineEquivalentKernel } from './smoothers.ts'

const value = (t: unknown): number => toFlat(t as Tensor)[0] as number

describe("Silverman's equivalent kernel", () => {
  it('integrates to 1 and has no second moment', () => {
    const u = linspace(-40, 40, 160001)
    const k = splineEquivalentKernel(1, 1).kernel(u)
    const step = 80 / 160000
    expect(value(mul(sum(k), step))).toBeCloseTo(1, 6)
    expect(value(mul(sum(mul(k, square(u))), step))).toBeCloseTo(0, 5)
  })

  it('is the weight a smoothing spline gives the observations around a point away from the ends', () => {
    const n = 201
    const x = linspace(0, 1, n)
    const lambda = 201 * 0.04 ** 4
    // The spline's own equivalent kernel at the middle: the weight each observation has in the value there.
    const row = tensor(makeSmoothingSpline(x, zeros([n]), { lam: lambda }).influence(0.5))
    const { bandwidth, kernel } = splineEquivalentKernel(lambda, n)
    expect(bandwidth).toBeCloseTo(0.04, 12)
    const predicted = div(kernel(div(sub(x, 0.5), bandwidth)), n * bandwidth)
    // To within 1% of the weight at the centre.
    expect(value(div(max(abs(sub(row, predicted))), max(predicted)))).toBeLessThan(0.01)
  })
})
