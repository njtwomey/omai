import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, vmap } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  einsum,
  exp,
  fromStorage,
  linspace,
  matmul,
  mul,
  reshape,
  sum,
  swapaxes,
  take,
  toFlat,
  treeLeaves,
  type Value,
  where,
} from '../../tensor/index.ts'
import {
  causalConvolve,
  directCausalConvolution,
  fftCausalConvolution,
  fftPays,
  inputAdjoint,
  kernelAdjoint,
} from './_long-convolution.ts'
import { causalConvolution, channelCausalConvolution } from './state-space.ts'

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)

// The two convolutions as the product with the dense Toeplitz matrix, the definition the direct loop replaced: their values and
// gradients are what the loop must match bit for bit. T[t, s] = K[t - s] for 0 <= t - s < taps.
function dense(l: number, taps: number, kernel: Value, axis: number, count: number): Value {
  const idx = new Int32Array(l * l)
  const valid = new Uint8Array(l * l)
  for (let t = 0; t < l; t++)
    for (let s = 0; s <= t; s++)
      if (t - s < taps) {
        idx[t * l + s] = t - s
        valid[t * l + s] = 1
      }
  return where(
    fromStorage(valid, [l, l], 'bool'),
    reshape(take(kernel, fromStorage(idx, [l * l], 'int32'), axis), count === 0 ? [l, l] : [count, l, l]),
    0,
  )
}
/** A kernel for each channel: `[B, L, C]` with `[C, taps]`. */
const denseChannels = (u: Value, kernel: Value): Value =>
  einsum('hts,bsh->bth', dense(u.shape[1] ?? 0, kernel.shape[1] ?? 0, kernel, 1, kernel.shape[0] ?? 1), u)
/** One kernel for every row: `[..., L]` with `[taps]`. */
const denseRows = (u: Value, kernel: Value): Value =>
  matmul(u, swapaxes(dense(u.shape[u.shape.length - 1] ?? 0, kernel.shape[0] ?? 0, kernel, 0, 0), 0, 1))

const sameBits = (a: Value, b: Value): void => {
  expect(a.shape).toEqual(b.shape)
  const x = toFlat(a)
  const y = toFlat(b)
  // A -0 is a 0, as in the pins of the scans.
  for (const [i, v] of x.entries()) if (v !== y[i]) expect.fail(`entry ${i}: ${v} against ${y[i]}`)
}

const closeToMax = (a: Value, b: Value, tolerance: number): void => {
  const x = toFlat(a)
  const y = toFlat(b)
  const scale = Math.max(...y.map(Math.abs), Number.MIN_VALUE)
  expect(x.length).toBe(y.length)
  for (const [i, v] of x.entries()) expect(Math.abs(v - (y[i] ?? 0)) / scale, `entry ${i}`).toBeLessThan(tolerance)
}

/** The value, and the gradients in u and in the kernel of the sum of the value times a fixed cotangent. */
function valueAndGradients(
  f: (u: Value, k: Value) => Value,
  u: Value,
  kernel: Value,
  cotangent: Value,
): readonly [Value, Value, Value] {
  const [gu, gk] = treeLeaves(grad((p: { u: Value; k: Value }) => sum(mul(f(p.u, p.k), cotangent)))({ u, k: kernel }))
  return [f(u, kernel), gu as Value, gk as Value]
}

describe('the direct convolution is the dense Toeplitz product, bit for bit', () => {
  const shapes: readonly [number, number, number, number][] = [
    // [B, L, C, taps]
    [1, 1, 1, 1],
    [1, 7, 1, 7],
    [2, 12, 3, 12],
    [2, 12, 3, 4],
    [3, 33, 5, 33],
    [5, 100, 3, 100],
    [8, 70, 2, 70],
    [17, 40, 2, 40],
    [2, 50, 2, 1],
    [2, 20, 2, 35],
    [2, 257, 3, 257],
  ]
  for (const [b, l, c, taps] of shapes)
    it(`a kernel a channel: value and gradients, B = ${b}, L = ${l}, C = ${c}, ${taps} taps`, () => {
      const u = n(b * 100 + l, [b, l, c])
      const kernel = n(7 + taps, [c, taps])
      const cotangent = n(11 + c, [b, l, c])
      const want = valueAndGradients(denseChannels, u, kernel, cotangent)
      const got = valueAndGradients(directCausalConvolution, u, kernel, cotangent)
      for (const [i, x] of got.entries()) sameBits(x, want[i] as Value)
    })

  for (const lead of [[], [3], [2, 3], [2, 2, 3], [3, 2, 2, 2]])
    it(`one kernel for every row, ${lead.length} leading axes`, () => {
      const u = n(40 + lead.length, [...lead, 9])
      const kernel = n(41, [6])
      const cotangent = n(42, [...lead, 9])
      const want = valueAndGradients(denseRows, u, kernel, cotangent)
      const got = valueAndGradients((x, k) => causalConvolution(x, k), u, kernel, cotangent)
      for (const [i, x] of got.entries()) sameBits(x, want[i] as Value)
    })

  it('the public convolution of channels is the direct one below the crossover', () => {
    const u = n(50, [2, 30, 4])
    const kernel = n(51, [4, 30])
    sameBits(channelCausalConvolution(u, kernel), denseChannels(u, kernel))
  })
})

describe('the derivative rules', () => {
  const u = n(60, [2, 6, 3])
  const kernel = n(61, [3, 4])
  const opts = { rtol: 1e-5, atol: 1e-8 }

  it('the convolution passes checkPrimitive to second order, with vmap', () => {
    const f = (a: Value, k: Value): Value => directCausalConvolution(a, k)
    expect(checkPrimitive(f, [u, kernel], { ...opts, order: 2 }).failures).toEqual([])
  })

  it('its adjoint in the input passes checkPrimitive to second order, with vmap', () => {
    const f = (g: Value, k: Value): Value => inputAdjoint(g, k, { rows: 2 })
    expect(checkPrimitive(f, [n(62, [2, 6, 3]), kernel], { ...opts, order: 2 }).failures).toEqual([])
  })

  it('its adjoint in the kernel passes checkPrimitive to second order, with vmap', () => {
    const f = (g: Value, v: Value): Value => kernelAdjoint(g, v, { rows: 2, taps: 4 })
    expect(checkPrimitive(f, [n(63, [2, 6, 3]), u], { ...opts, order: 2 }).failures).toEqual([])
  })

  it('a kernel longer than the sequence and a grouping of the examples pass too', () => {
    const long = n(64, [3, 9])
    expect(checkPrimitive((a, k) => directCausalConvolution(a, k, 1), [u, long], opts).failures).toEqual([])
  })

  it('the adjoints are the transposes: <C(u, K), w> = <u, A(w, K)> = <K, B(w, u)>', () => {
    const w = n(65, [2, 6, 3])
    const lhs = toFlat(sum(mul(directCausalConvolution(u, kernel), w)))[0] as number
    const viaInput = toFlat(sum(mul(u, inputAdjoint(w, kernel, { rows: 2 }))))[0] as number
    const viaKernel = toFlat(sum(mul(kernel, kernelAdjoint(w, u, { rows: 2, taps: 4 }))))[0] as number
    expect(viaInput).toBeCloseTo(lhs, 12)
    expect(viaKernel).toBeCloseTo(lhs, 12)
  })

  it('vmap over the examples, the kernels or both equals a loop', () => {
    const batchU = n(66, [3, 2, 6, 3])
    const batchK = n(67, [3, 3, 4])
    const loop = (xs: readonly Value[], ks: readonly Value[]): Value[] =>
      xs.map((x, i) => channelCausalConvolution(x, ks[i] as Value))
    const rowsOf = (x: Value): Value[] =>
      [0, 1, 2].map((i) => reshape(take(x, fromStorage(Int32Array.of(i), [1], 'int32'), 0), x.shape.slice(1)))
    const us = rowsOf(batchU)
    const ks = rowsOf(batchK)
    sameBits(vmap(channelCausalConvolution, [0, 0])(batchU, batchK), reshapeStack(loop(us, ks)))
    sameBits(
      vmap(channelCausalConvolution, [0, null])(batchU, kernel),
      reshapeStack(loop(us, [kernel, kernel, kernel])),
    )
    sameBits(vmap(channelCausalConvolution, [null, 0])(u, batchK), reshapeStack(loop([u, u, u], ks)))
  })
})

function reshapeStack(xs: readonly Value[]): Value {
  const flat = xs.flatMap((x) => toFlat(x))
  return fromStorage(Float64Array.from(flat), [xs.length, ...(xs[0]?.shape ?? [])], 'float64')
}

describe('the FFT route', () => {
  it('agrees with the direct loop to rounding error, in value and in gradients', () => {
    for (const [b, l, c, taps] of [
      [2, 64, 3, 64],
      [2, 100, 2, 31],
      [1, 257, 2, 257],
      [2, 512, 4, 512],
      [3, 50, 2, 90],
      [1, 1, 1, 1],
      [2, 9, 2, 1],
    ] as const) {
      const u = n(70 + l, [b, l, c])
      const kernel = n(71 + taps, [c, taps])
      const cotangent = n(72, [b, l, c])
      const want = valueAndGradients(directCausalConvolution, u, kernel, cotangent)
      const got = valueAndGradients(fftCausalConvolution, u, kernel, cotangent)
      for (const [i, x] of got.entries()) closeToMax(x, want[i] as Value, 1e-13)
    }
  })

  it('holds for a decaying kernel on a long sequence (L = 4,096, 4,096 taps: the dense matrix would be 134 MB a channel)', () => {
    const l = 4096
    const u = n(80, [1, l, 2])
    const kernel = mul(n(81, [2, l]), exp(mul(linspace(0, 1, l), -12)))
    closeToMax(fftCausalConvolution(u, kernel), directCausalConvolution(u, kernel), 1e-13)
    closeToMax(channelCausalConvolution(u, kernel), directCausalConvolution(u, kernel), 1e-13)
  })

  it('is chosen where the loop would cost more than four times the transforms, and not for short work', () => {
    expect(fftPays(32, 64, 64)).toBe(false)
    expect(fftPays(32, 256, 16)).toBe(false)
    expect(fftPays(1, 256, 256)).toBe(false) // too little work to matter: the loop keeps its bits
    expect(fftPays(32, 256, 256)).toBe(true)
    expect(fftPays(1, 4096, 4096)).toBe(true)
    expect(fftPays(1, 4096, 8)).toBe(false)
    expect(fftPays(4, 100, 0)).toBe(false)
    expect(fftPays(4, 0, 10)).toBe(false)
  })

  it('causalConvolve follows the rule', () => {
    const big = n(90, [2, 256, 16])
    const longKernel = n(91, [16, 256])
    sameBits(causalConvolve(big, longKernel), fftCausalConvolution(big, longKernel))
    const small = n(92, [2, 40, 3])
    const shortKernel = n(93, [3, 40])
    sameBits(causalConvolve(small, shortKernel), directCausalConvolution(small, shortKernel))
  })
})

describe('shapes', () => {
  it('rejects inputs that are not [B, L, C] with [C, K]', () => {
    expect(() => channelCausalConvolution(n(1, [4, 3]), n(2, [3, 2]))).toThrow(OmaiError)
    expect(() => channelCausalConvolution(n(1, [1, 4, 3]), n(2, [2, 2]))).toThrow(OmaiError)
    expect(() => fftCausalConvolution(n(1, [1, 4, 3]), n(2, [3]))).toThrow(OmaiError)
  })

  it('an empty sequence gives an empty result', () => {
    expect(channelCausalConvolution(n(1, [2, 0, 3]), n(2, [3, 2])).shape).toEqual([2, 0, 3])
    expect(causalConvolution(n(1, [3, 0]), n(2, [2])).shape).toEqual([3, 0])
  })
})
