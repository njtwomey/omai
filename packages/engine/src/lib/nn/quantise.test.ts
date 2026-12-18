import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad } from '../autodiff/index.ts'
import { foldIn, key, normal } from '../random/index.ts'
import { fromStorage, full, mul, sum, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { Sequential } from './module/containers.ts'
import { Linear } from './module/layers.ts'
import {
  awq,
  dequantise,
  fakeQuantise,
  gptq,
  mseRange,
  outputError,
  quantisationError,
  quantise,
  quantiseModule,
  quantParams,
} from './quantise.ts'

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)

describe('quantisation', () => {
  it('stochastic rounding is unbiased inside the range, with the variance f (1 - f) s^2 of a Bernoulli step', () => {
    // 4 bits symmetric over [-1, 1]: s = 1 / 7. x = 0.3 sits at 2.1 steps: the code is 2 or 3, 3 with probability 0.1.
    const qp = quantParams([-1, 1], { bits: 4 })
    const s = 1 / 7
    const draws = 4000
    const x = full([draws], 0.3)
    const codes = toFlat(quantise(x, qp, { rounding: 'stochastic', key: key(1) }))
    expect(new Set(codes)).toEqual(new Set([2, 3]))
    const values = toFlat(dequantise(codes, qp))
    const average = values.reduce((a, v) => a + v, 0) / draws
    const variance = values.reduce((a, v) => a + (v - average) ** 2, 0) / draws
    const f = 0.3 / s - 2
    // The mean is within four standard errors of x; the variance of f (1 - f) s^2 to 10%.
    expect(Math.abs(average - 0.3)).toBeLessThan((4 * s * Math.sqrt(f * (1 - f))) / Math.sqrt(draws))
    expect(variance / (f * (1 - f) * s * s)).toBeCloseTo(1, 1)
    // Nearest rounding is biased here: it always gives 2 steps.
    expect(toFlat(dequantise(quantise([0.3], qp), qp))[0]).toBeCloseTo(2 * s, 12)
    expect(() => quantise([0.3], qp, { rounding: 'stochastic' })).toThrow(/key/)
  })

  it('reports the share of clipped values when given the parameters', () => {
    const qp = quantParams([-1, 1], { bits: 4 })
    const x = [-3, -1, -0.5, 0, 0.5, 1, 2, 5]
    const xq = dequantise(quantise(x, qp), qp)
    expect(quantisationError(x, xq, { qp }).clipped).toBe(3 / 8)
    expect(quantisationError(x, xq).clipped).toBeUndefined()
    const channels = quantParams(
      [
        [1, 1],
        [10, 10],
      ],
      { bits: 8, axis: 0 },
    )
    expect(
      quantisationError(
        [
          [2, 1],
          [5, 20],
        ],
        [
          [1, 1],
          [5, 10],
        ],
        { qp: channels },
      ).clipped,
    ).toBe(0.5)
  })

  it('parameters taken from the data clip nothing, per tensor and per channel, symmetric or affine', () => {
    // The zero point is an integer, so the range [(qmin - z) s, (qmax - z) s] misses the data's own minimum or maximum by up to
    // half a step; those values round onto the end of the grid and are not clipped (the readout said 0.07% per tensor and
    // 1.9% per channel at 4 bits on 64 x 64 normals).
    const w = normal(key(11), [64, 64])
    for (const bits of [2, 4, 8]) {
      for (const symmetric of [false, true]) {
        for (const axis of [undefined, 0, 1]) {
          const qp = quantParams(w, { bits, symmetric, ...(axis === undefined ? {} : { axis }) })
          const xq = dequantise(quantise(w, qp), qp)
          expect(quantisationError(w, xq, { qp }).clipped, `${bits} bits symmetric ${symmetric} axis ${axis}`).toBe(0)
        }
      }
    }
    // Values beyond the range by more than half a step still count: the share is that of the values quantise clamps.
    const qp = quantParams([0, 15], { bits: 4, symmetric: false })
    const x = [-0.4, -0.6, 7, 15.4, 15.6]
    const clamped = toFlat(quantise(x, qp)).filter((q, i) => q !== Math.round(x[i] ?? 0)).length
    expect(clamped).toBe(2)
    expect(quantisationError(x, dequantise(quantise(x, qp), qp), { qp }).clipped).toBe(2 / 5)
    // The straight-through gradient passes exactly where the value rounds inside the grid.
    const g = grad((v: Value) => sum(fakeQuantise(v, qp)))(tensor(x))
    expect(Array.from(toFlat(g as Value))).toEqual([1, 0, 1, 1, 0])
  })

  it('round trips within half a step, symmetric and affine, per tensor and per channel', () => {
    const x = n(0, [4, 6])
    for (const options of [
      { bits: 8 },
      { bits: 4, symmetric: false },
      { bits: 3, axis: 0 },
      { bits: 5, symmetric: false, axis: 1 },
    ]) {
      const qp = quantParams(x, options)
      const q = quantise(x, qp)
      expect(toFlat(q).every((v) => v >= qp.qmin && v <= qp.qmax)).toBe(true)
      const back = toFlat(dequantise(q, qp))
      const groups = options.axis === undefined ? 1 : (x.shape[options.axis] ?? 1)
      for (const [i, v] of toFlat(x).entries()) {
        const c = options.axis === 0 ? Math.floor(i / 6) : options.axis === 1 ? i % 6 : 0
        expect(groups).toBeGreaterThan(0)
        expect(Math.abs(v - (back[i] ?? 0))).toBeLessThanOrEqual((qp.scale[c] ?? 0) / 2 + 1e-12)
      }
    }
    expect(() => quantParams(x, { bits: 1 })).toThrow()
  })

  it('per-channel scales beat a per-tensor scale on rows of different magnitude', () => {
    const rows = fromStorage(
      Float64Array.from(toFlat(n(1, [3, 16])), (v, i) => v * 10 ** Math.floor(i / 16)),
      [3, 16],
      'float64',
    )
    const perTensor = quantParams(rows, { bits: 4 })
    const perChannel = quantParams(rows, { bits: 4, axis: 0 })
    const e1 = quantisationError(rows, dequantise(quantise(rows, perTensor), perTensor))
    const e2 = quantisationError(rows, dequantise(quantise(rows, perChannel), perChannel))
    expect(e2.mse).toBeLessThan(e1.mse)
    expect(e2.sqnr).toBeGreaterThan(e1.sqnr)
    expect(e2.maxAbs).toBeLessThanOrEqual(e1.maxAbs)
  })

  it('fake quantisation has the straight-through gradient', () => {
    const qp = quantParams([-1, 1], { bits: 4 })
    const g = grad((v: Value) => sum(mul(fakeQuantise(v, qp), 3)))(
      fromStorage(new Float64Array([0.3, -0.7, 2]), [3], 'float64'),
    )
    expect(toArray(g)).toEqual([3, 3, 0])
    expect(toArray(fakeQuantise([0.3, 1], quantParams([0.3, 1], { bits: 2 })))).toEqual([0, 1])
    // The rule is linear, so jvp and vjp agree (the forward is piecewise constant, so finite differences do not apply).
    const report = checkPrimitive(
      (v) => fakeQuantise(v, qp),
      [fromStorage(new Float64Array([0.31, -0.77]), [2], 'float64')],
      {
        eps: 1e-9,
      },
    )
    expect(report.failures.filter((f) => f.startsWith('dot'))).toEqual([])
  })

  it('GPTQ beats round-to-nearest on its calibration data; act-order works too', () => {
    const w = n(2, [6, 8])
    // Correlated inputs: the regime where error compensation helps.
    const z = toFlat(n(3, [64, 8]))
    const x = fromStorage(
      Float64Array.from(z, (v, i) => v + (z[i - (i % 8)] ?? 0)),
      [64, 8],
      'float64',
    )
    const rtnParams = quantParams(w, { bits: 3, symmetric: false, axis: 0 })
    const rtn = dequantise(quantise(w, rtnParams), rtnParams)
    const g = gptq(w, x, { bits: 3 })
    expect(outputError(w, g.weight, x)).toBeLessThanOrEqual(outputError(w, rtn, x))
    const ordered = gptq(w, x, { bits: 3, actOrder: true })
    expect(outputError(w, ordered.weight, x)).toBeLessThanOrEqual(outputError(w, rtn, x))
    expect(toArray(dequantise(g.codes, g.params))).toEqual(toArray(g.weight))
    expect(() => gptq(w, n(4, [5, 3]))).toThrow()
  })

  it('AWQ is never worse than plain round-to-nearest (alpha = 0)', () => {
    const w = n(5, [4, 6])
    const scale = [1, 1, 8, 1, 0.2, 1]
    const x = fromStorage(
      Float64Array.from(toFlat(n(6, [32, 6])), (v, i) => v * (scale[i % 6] ?? 1)),
      [32, 6],
      'float64',
    )
    const r = awq(w, x, { bits: 3, gridSize: 10 })
    const plain = awq(w, x, { bits: 3, gridSize: 1 })
    const rtnParams = quantParams(w, { bits: 3, symmetric: false, axis: 0 })
    const rtn = outputError(w, dequantise(quantise(w, rtnParams), rtnParams), x)
    expect(r.error).toBeLessThanOrEqual(rtn + 1e-12)
    expect(r.error).toBeLessThanOrEqual(plain.error)
    expect(r.alpha >= 0 && r.alpha <= 1).toBe(true)
  })

  it('quantises the weights of a module tree', () => {
    const net = new Sequential(
      new Linear(4, 3, { key: foldIn(key(7), 0) }),
      new Linear(3, 2, { key: foldIn(key(7), 1) }),
    )
    const q = quantiseModule(net.params, { bits: 4 })
    expect(Object.keys(q.report)).toEqual(['0.weight', '1.weight'])
    expect(toFlat((q.params['0'] as Record<string, Value>)['bias'] as Value)).toEqual(
      toFlat((net.params['0'] as Record<string, Value>)['bias'] as Value),
    )
    expect(q.report['0.weight']?.sqnr ?? 0).toBeGreaterThan(10)
  })
})

describe('mseRange', () => {
  const x = toFlat(n(5, [400])).concat([12, -9]) as number[]
  const error = (c: number): number => {
    const qp = quantParams(x, { bits: 4, range: c, restricted: true })
    return quantisationError(x, dequantise(quantise(x, qp), qp)).mse
  }

  it('returns the least error on its grid, inside the outliers', () => {
    const grid = [1, 1.5, 2, 2.5, 3, 4, 6, 12]
    const found = mseRange(x, { bits: 4, restricted: true, grid })
    const errors = grid.map(error)
    expect(toFlat(found.errors)).toEqual(errors.map((e) => expect.closeTo(e, 12)))
    expect(found.mse).toBeCloseTo(Math.min(...errors), 12)
    expect(found.range[1]).toBe(grid[errors.indexOf(Math.min(...errors))])
    expect(found.range[1]).toBeLessThan(12)
    expect(found.params.qmin).toBe(-7)
  })

  it('shrinks both ends of an affine range together, and refuses a restricted one', () => {
    const found = mseRange(x, { bits: 4, symmetric: false, grid: 20 })
    const [lo, hi] = found.range
    expect(hi / lo).toBeCloseTo(Math.max(...x) / Math.min(...x), 8)
    expect(() => mseRange(x, { symmetric: false, restricted: true })).toThrow(/symmetric/)
    expect(() => quantParams(x, { range: [1, 1] })).toThrow(/range/)
  })
})
