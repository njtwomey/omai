// Convolution and pooling run on kernels that read the strided windows in place (no index table, no materialised windows). Their values
// are checked against torch in the golden tests and their gradients by finite differences; this file adds what those do not say, with
// independent routes: a direct loop over the definition, zero padding as an explicit pad, the transposed convolution and col2im as
// the adjoints of convolution and im2col, pooling as a convolution or a mean, the gradient of a maximum shared between ties, and
// what Infinity and NaN do to windows.

import { describe, expect, it } from 'vitest'
import { expectClose } from '../../../testing/close.ts'
import { vjp } from '../../autodiff/index.ts'
import { col2im, im2col } from '../../numerics/convolution/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  cast,
  full,
  mean,
  mul,
  ones,
  pad,
  reshape,
  round,
  sqrt,
  sum,
  tensor,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import { conv, conv1d, conv2d, convTransposed, depthwiseConv, fold, separableConv, unfold } from './conv.ts'
import { adaptiveAvgPool, adaptiveMaxPool, avgPool, globalAvgPool, globalMaxPool, lpPool, maxPool } from './pooling.ts'

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)
/** Small integers, so that the windows of a pooling are full of ties. */
const ties = (seed: number, shape: number[]): Value => round(mul(n(seed, shape), 0.8))
/** Numbers with the sign of a zero made plain, so that NaN compares equal to NaN and -0 to 0. */
const plain = (v: Value): number[] => Array.from(toFlat(v), (x) => x + 0)

interface Geometry {
  readonly stride: readonly [number, number]
  readonly dilation: readonly [number, number]
  readonly padding: readonly [number, number]
  readonly groups: number
}

/** The definition of a 2-D cross-correlation, one output entry at a time (nothing shared with the library's kernels). */
function convAt(x: Value, w: Value, g: Geometry, b: number, o: number, i: number, j: number): number {
  const [, cin, h, wd] = x.shape as [number, number, number, number]
  const [cout, cg, kh, kw] = w.shape as [number, number, number, number]
  const xs = toFlat(x)
  const ws = toFlat(w)
  const group = Math.floor(o / (cout / g.groups))
  let total = 0
  for (let c = 0; c < cg; c++) {
    for (let p = 0; p < kh; p++) {
      for (let q = 0; q < kw; q++) {
        const y = i * g.stride[0] - g.padding[0] + p * g.dilation[0]
        const z = j * g.stride[1] - g.padding[1] + q * g.dilation[1]
        if (y < 0 || y >= h || z < 0 || z >= wd) continue
        const channel = group * cg + c
        total += (xs[((b * cin + channel) * h + y) * wd + z] ?? 0) * (ws[((o * cg + c) * kh + p) * kw + q] ?? 0)
      }
    }
  }
  return total
}

describe('convolution is its definition', () => {
  it.each([
    [
      'plain with padding',
      [2, 3, 7, 6],
      [4, 3, 3, 3],
      { stride: [1, 1], dilation: [1, 1], padding: [1, 1], groups: 1 },
    ],
    [
      'strided and dilated',
      [2, 2, 9, 8],
      [3, 2, 3, 2],
      { stride: [2, 1], dilation: [2, 1], padding: [2, 1], groups: 1 },
    ],
    ['grouped', [2, 4, 6, 5], [6, 2, 3, 3], { stride: [1, 2], dilation: [1, 1], padding: [0, 1], groups: 2 }],
    [
      'depthwise with a multiplier',
      [2, 3, 9, 8],
      [6, 1, 3, 2],
      { stride: [2, 2], dilation: [2, 1], padding: [2, 1], groups: 3 },
    ],
  ] as const)('%s', (_name, xs, ws, g) => {
    const x = n(1, [...xs])
    const w = n(2, [...ws])
    const y = conv2d(x, w, {
      stride: [...g.stride],
      dilation: [...g.dilation],
      padding: [...g.padding],
      groups: g.groups,
    })
    const [batch, cout, oh, ow] = y.shape as [number, number, number, number]
    const got = toFlat(y)
    for (let b = 0; b < batch; b++)
      for (let o = 0; o < cout; o++)
        for (let i = 0; i < oh; i++)
          for (let j = 0; j < ow; j++)
            expect(got[((b * cout + o) * oh + i) * ow + j] ?? Number.NaN).toBeCloseTo(convAt(x, w, g, b, o, i, j), 12)
  })

  it('a bias adds one number to every entry of its channel', () => {
    const x = n(3, [2, 3, 5, 5])
    const w = n(4, [4, 3, 3, 3])
    const bias = n(5, [4])
    const withBias = conv2d(x, w, { bias, padding: 1 })
    const without = conv2d(x, w, { padding: 1 })
    const b = toFlat(bias)
    const a = toFlat(withBias)
    const c = toFlat(without)
    for (let i = 0; i < a.length; i++)
      expect(a[i] as number).toBeCloseTo((c[i] as number) + (b[Math.floor(i / 25) % 4] as number), 12)
  })

  it('zero padding is an explicit pad of zeros, products with Infinity and NaN included', () => {
    const w = tensor([
      [
        [
          [1, Number.POSITIVE_INFINITY],
          [0, 2],
        ],
      ],
      [
        [
          [Number.NaN, 1],
          [1, -0],
        ],
      ],
    ])
    const x = tensor([
      [
        [
          [1, -0],
          [0, 3],
        ],
        [
          [2, 2],
          [-1, 0],
        ],
      ],
    ])
    const padded = pad(x, [
      [0, 0],
      [0, 0],
      [1, 1],
      [1, 1],
    ])
    expect(plain(depthwiseConv(x, w, { padding: 1 }))).toEqual(plain(depthwiseConv(padded, w)))
    const a = n(6, [2, 3, 7, 6])
    const k = n(7, [4, 3, 3, 3])
    expect(plain(conv2d(a, k, { padding: [2, 1], stride: 2 }))).toEqual(
      plain(
        conv2d(
          pad(a, [
            [0, 0],
            [0, 0],
            [2, 2],
            [1, 1],
          ]),
          k,
          { stride: 2 },
        ),
      ),
    )
  })

  it('conv1d is conv2d with a unit axis, and the generic conv is conv2d', () => {
    const x = n(8, [2, 4, 9])
    const w = n(9, [6, 2, 3])
    const line = conv1d(x, w, { groups: 2, padding: 1, stride: 2 })
    const flat = conv2d(reshape(x, [2, 4, 1, 9]), reshape(w, [6, 2, 1, 3]), {
      groups: 2,
      padding: [0, 1],
      stride: [1, 2],
    })
    expectClose(toFlat(line), toFlat(flat), 1e-12)
    const a = n(10, [1, 2, 6, 5])
    const k = n(11, [2, 2, 3, 3])
    expect(plain(conv(a, k, { padding: 2, dilation: 2 }))).toEqual(plain(conv2d(a, k, { padding: 2, dilation: 2 })))
  })

  it('a separable convolution is a depthwise one followed by a pointwise one', () => {
    const x = n(12, [2, 3, 6, 6])
    const d = n(13, [3, 1, 3, 3])
    const p = n(14, [4, 3, 1, 1])
    expect(plain(separableConv(x, d, p, { padding: 1 }))).toEqual(plain(conv(depthwiseConv(x, d, { padding: 1 }), p)))
  })

  it('float32 follows float64 to single precision', () => {
    const x = n(15, [2, 3, 6, 6])
    const w = n(16, [4, 3, 3, 3])
    const want = toFlat(conv2d(x, w, { padding: 1, stride: 2 }))
    const got = toFlat(conv2d(cast(x, 'float32'), cast(w, 'float32'), { padding: 1, stride: 2 }))
    expectClose(got, want, 1e-5)
  })
})

describe('the transposed operations are the adjoints', () => {
  it.each([
    ['stride 2, padding 1, groups 2', [2, 4, 3, 3], [4, 2, 4, 4], { stride: 2, padding: 1, groups: 2 }],
    ['dilated', [1, 2, 5, 5], [2, 3, 3, 3], { dilation: 2, padding: 2 }],
  ] as const)('<conv(u, w), y> = <u, convTransposed(y, w)>, %s', (_name, ys, ws, options) => {
    const w = n(20, [...ws])
    const y = n(21, [...ys])
    const up = convTransposed(y, w, { ...options })
    const u = n(22, [...up.shape])
    const down = conv(u, w, { ...options })
    expect(down.shape).toEqual(y.shape)
    const left = Number(toFlat(sum(mul(down, y)))[0])
    const right = Number(toFlat(sum(mul(u, up)))[0])
    expect(Math.abs(left - right)).toBeLessThan(1e-10 * Math.max(1, Math.abs(left)))
  })

  it('col2im is the adjoint of im2col, and fold of unfold', () => {
    const x = n(23, [2, 3, 6, 5])
    const cols = im2col(x, [2, 3], { stride: 1, padding: [1, 0] })
    const c = n(24, [...cols.shape])
    const back = col2im(c, [6, 5], [2, 3], { stride: 1, padding: [1, 0] })
    const left = Number(toFlat(sum(mul(cols, c)))[0])
    const right = Number(toFlat(sum(mul(x, reshape(back, [...x.shape]))))[0])
    expect(Math.abs(left - right)).toBeLessThan(1e-10 * Math.max(1, Math.abs(left)))
  })

  it('fold of the unfolding of ones counts how many windows cover each position', () => {
    const one = ones([1, 1, 4, 4])
    const patches = unfold(one, [2, 2], { stride: 1 })
    const counts = fold(patches, [4, 4], [2, 2])
    expect(plain(reshape(counts, [4, 4]))).toEqual([1, 2, 2, 1, 2, 4, 4, 2, 2, 4, 4, 2, 1, 2, 2, 1])
  })

  it('fold of the unfolding of non-overlapping blocks is the input', () => {
    const x = n(25, [2, 3, 6, 4])
    const back = fold(unfold(x, [2, 2], { stride: 2 }), [6, 4], [2, 2], { stride: 2 })
    expectClose(toFlat(back), toFlat(x), 1e-15)
  })
})

/** The cotangent of a pooling run, and the gradient it sends back to the input. */
function gradientOf(f: (x: Value) => Value, x: Value, cotangent?: Value): { out: Value; grad: Value } {
  const { out, pullback } = vjp((p: { x: Value }) => f(p.x), { x })
  const c = cotangent ?? full([...out.shape], 1)
  return { out, grad: (pullback(c) as { x: Value }).x }
}

describe('pooling', () => {
  it('a maximum sends its cotangent to the maxima: the gradients add up to the cotangent', () => {
    const x = n(30, [2, 3, 8, 7])
    for (const f of [
      (v: Value) => maxPool(v, 2),
      (v: Value) => maxPool(v, 3, { stride: 2, padding: 1 }),
      (v: Value) => maxPool(v, 2, { dilation: 2, stride: 1 }),
      (v: Value) => maxPool(v, 3, { stride: 2, ceilMode: true }),
    ]) {
      const { out, grad } = gradientOf(f, x)
      expect(Number(toFlat(sum(grad))[0])).toBeCloseTo(toFlat(out).length, 10)
    }
  })

  it('tied values share the gradient of their window equally', () => {
    const flat = full([1, 1, 4, 4], 2)
    const { grad } = gradientOf((v) => maxPool(v, 2), flat)
    expect(plain(grad)).toEqual(Array.from({ length: 16 }, () => 0.25))
    const padded = gradientOf((v) => maxPool(v, 3, { stride: 1, padding: 1 }), flat)
    expect(Number(toFlat(sum(padded.grad))[0])).toBeCloseTo(16, 12)
    const t = ties(31, [2, 2, 6, 6])
    expect(Number(toFlat(sum(gradientOf((v) => maxPool(v, 3, { stride: 1, padding: 1 }), t).grad))[0])).toBeCloseTo(
      2 * 2 * 36,
      10,
    )
  })

  it('padding never wins a maximum: a window of -Infinity stays -Infinity, a NaN spreads to its windows', () => {
    const low = Number.NEGATIVE_INFINITY
    const x = tensor([
      [
        [
          [low, low, 1, low],
          [low, 3, 3, low],
          [low, low, low, low],
        ],
      ],
    ])
    // Window by window (rows i-1..i, columns j-1..j of the -Infinity-padded grid), worked out by hand.
    expect(plain(maxPool(x, 2, { stride: 1, padding: 1 }))).toEqual([
      low,
      low,
      1,
      1,
      low,
      low,
      3,
      3,
      3,
      low,
      low,
      3,
      3,
      3,
      low,
      low,
      low,
      low,
      low,
      low,
    ])
    const nan = tensor([
      [
        [
          [1, Number.NaN, 2, 3],
          [4, 5, 6, 6],
        ],
      ],
    ])
    expect(plain(maxPool(nan, 2, { stride: 1 }))).toEqual([Number.NaN, Number.NaN, 6])
  })

  it('average pooling is a depthwise convolution with weights 1/k, padding counted', () => {
    const x = n(32, [2, 3, 8, 7])
    const w = full([3, 1, 3, 3], 1 / 9)
    expectClose(
      toFlat(avgPool(x, 3, { stride: 2, padding: 1 })),
      toFlat(depthwiseConv(x, w, { stride: 2, padding: 1 })),
      1e-13,
    )
    const w2 = full([3, 1, 2, 2], 0.25)
    expectClose(toFlat(avgPool(x, 2)), toFlat(depthwiseConv(x, w2, { stride: 2 })), 1e-13)
  })

  it('average pooling without counting the padding divides by the windows clipped to the input', () => {
    const x = ones([1, 1, 5])
    // A window of three with padding 1: the ends cover two real cells, the others three, so every mean is 1.
    expect(plain(avgPool(x, [3], { stride: 1, padding: 1, countIncludePad: false }))).toEqual([1, 1, 1, 1, 1])
    expect(plain(avgPool(x, [3], { stride: 1, padding: 1 }))).toEqual([2 / 3, 1, 1, 1, 2 / 3])
  })

  it('the gradient of an average spreads the cotangent over its window', () => {
    const { grad } = gradientOf((v) => avgPool(v, 2), n(33, [1, 1, 4, 4]))
    expect(plain(grad)).toEqual(Array.from({ length: 16 }, () => 0.25))
  })

  it('adaptive pooling where the sizes divide is ordinary pooling, and the same size is the identity', () => {
    const x = n(34, [2, 3, 8, 6])
    expectClose(toFlat(adaptiveAvgPool(x, [4, 3])), toFlat(avgPool(x, 2)), 1e-14)
    expect(plain(adaptiveMaxPool(x, [4, 3]))).toEqual(plain(maxPool(x, 2)))
    expect(plain(adaptiveAvgPool(x, [8, 6]))).toEqual(plain(x))
  })

  it('global pooling is the mean and the maximum over the spatial axes', () => {
    const x = n(35, [2, 3, 5, 4])
    expectClose(toFlat(globalAvgPool(x)), toFlat(mean(x, [2, 3])), 1e-14)
    expect(globalAvgPool(x, true).shape).toEqual([2, 3, 1, 1])
    expect(globalMaxPool(x).shape).toEqual([2, 3])
    const maxima = toFlat(globalMaxPool(x))
    const flat = toFlat(x)
    for (let r = 0; r < 6; r++) expect(maxima[r]).toBe(Math.max(...Array.from(flat.slice(r * 20, r * 20 + 20))))
  })

  it('Lp pooling is the p-th root of the window sum of p-th powers', () => {
    const x = n(36, [2, 3, 8, 6])
    const want = sqrt(mul(avgPool(mul(x, x), 2), 4))
    expectClose(toFlat(lpPool(x, 2, 2)), toFlat(want), 1e-12)
    expect(plain(lpPool(x, Number.POSITIVE_INFINITY, 2))).toEqual(plain(maxPool(x, 2)))
  })

  it('an unbatched input is a batch of one', () => {
    const x = n(37, [3, 6, 6])
    const batched = reshape(x, [1, 3, 6, 6])
    expect(plain(maxPool(x, [2, 2]))).toEqual(plain(maxPool(batched, [2, 2])))
    expect(plain(avgPool(x, [2, 2]))).toEqual(plain(avgPool(batched, [2, 2])))
  })

  it('float32 follows float64 to single precision', () => {
    const x = n(38, [2, 3, 8, 7])
    expectClose(
      toFlat(avgPool(cast(x, 'float32'), 3, { stride: 2, padding: 1 })),
      toFlat(avgPool(x, 3, { stride: 2, padding: 1 })),
      1e-5,
    )
    expect(plain(maxPool(cast(x, 'float32'), 3, { stride: 2, padding: 1 }))).toEqual(
      plain(cast(maxPool(x, 3, { stride: 2, padding: 1 }), 'float32')),
    )
  })
})
