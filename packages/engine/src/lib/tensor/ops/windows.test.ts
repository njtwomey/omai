import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, jvp, taylorCoefficients, vjp, vmap } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { key, normal } from '../../random/index.ts'
import type { Backend, WindowSpec } from '../backend.ts'
import { cpu } from '../cpu.ts'
import {
  abs,
  adaptiveAvgStage,
  add,
  avgPoolWindows,
  cast,
  depthwiseWindows,
  greater,
  less,
  max,
  maxPoolWindows,
  mul,
  ones,
  patchesOf,
  reshape,
  round,
  sliceAxis,
  sum,
  type Tensor,
  tensor,
  toArray,
  toFlat,
  treeLeaves,
  unpatchesOf,
  type Value,
  type WindowGeometry,
  where,
  zeros,
} from '../index.ts'

// The window primitives (patches and their adjoint, depthwise convolution, maximum and average pooling, one stage of adaptive
// pooling) against the chains of operations they stand for. The chain is what a backend without the kernels runs, and what the
// layers were before them: the same tensors on a backend without `window` and `adaptiveAvg` give the reference, so the kernels are
// checked to the bit (`Object.is`, values and gradients, ties, padding with minus infinity, NaN and infinity included). A few
// small cases are worked by hand, so that the chain is not its own judge, and the rules are checked at the second order, under
// vmap and in Taylor mode. The layers' values against PyTorch are in the golden tests of nn.

const { window: _window, adaptiveAvg: _adaptiveAvg, ...withoutKernels } = cpu
const plain: Backend = withoutKernels
const onPlain = (v: Value): Tensor => ({ ...(v as Tensor), backend: plain }) as Tensor

const n = (seed: number, shape: readonly number[]): Value => normal(key(seed), [...shape])
const bits = (v: Value): number[] => Array.from(toFlat(v))
const example = (v: Value, i: number): Value => reshape(sliceAxis(v, 0, i, i + 1), v.shape.slice(1))

/** Normal values rounded to a coarse grid, so that windows hold ties. */
const tied = (seed: number, shape: readonly number[]): Value => round(mul(n(seed, shape), 0.8))

/** Normal values with ties, infinities of both signs and NaN in them. */
function special(seed: number, shape: readonly number[]): Value {
  const v = n(seed, shape)
  const rounded = round(mul(v, 0.8))
  const inf = where(greater(v, 1.7), Infinity, where(less(v, -1.7), -Infinity, rounded))
  return where(greater(abs(v), 2.4), Number.NaN, inf)
}

function same(got: Value, want: Value, what: string): void {
  expect(got.shape, what).toEqual(want.shape)
  expect(got.dtype, what).toBe(want.dtype)
  const a = bits(got)
  const b = bits(want)
  for (let i = 0; i < b.length; i++)
    if (!Object.is(a[i], b[i])) expect.fail(`${what}: element ${i} is ${a[i]}, the chain gives ${b[i]}`)
}

/** The value of `f` and the cotangents it pulls back to its inputs. */
function pullbackOf(
  f: (...xs: Value[]) => Value,
  inputs: readonly Value[],
  cotangent: Value,
): { out: Value; grads: Value[] } {
  const r = vjp((p: Value[]) => f(...p), [...inputs])
  return { out: r.out as Value, grads: treeLeaves(r.pullback(cotangent)) as Value[] }
}

/** The kernels against the chain: the value and the gradients of `f` at `inputs` on the CPU, and on a backend without kernels. */
function againstChain(f: (...xs: Value[]) => Value, inputs: readonly Value[], seed: number, what: string): void {
  const cotangent = n(seed + 1000, f(...inputs).shape)
  const fused = pullbackOf(f, inputs, cotangent)
  const chained = pullbackOf(f, inputs.map(onPlain), onPlain(cotangent))
  same(fused.out, chained.out, `${what}: value`)
  expect(fused.grads.length, what).toBe(chained.grads.length)
  for (const [i, g] of fused.grads.entries()) same(g, chained.grads[i] as Value, `${what}: gradient ${i}`)
}

/** A random geometry with a padded input that holds at least one window, and a batch and channels. */
const cases = fc.integer({ min: 1, max: 3 }).chain((d) =>
  fc.record({
    kernel: fc.array(fc.integer({ min: 1, max: 3 }), { minLength: d, maxLength: d }),
    stride: fc.array(fc.integer({ min: 1, max: 3 }), { minLength: d, maxLength: d }),
    dilation: fc.array(fc.integer({ min: 1, max: 2 }), { minLength: d, maxLength: d }),
    extra: fc.array(fc.integer({ min: 0, max: d === 3 ? 2 : 4 }), { minLength: d, maxLength: d }),
    batch: fc.integer({ min: 1, max: 3 }),
    channels: fc.integer({ min: 1, max: 3 }),
    multiplier: fc.integer({ min: 1, max: 2 }),
    seed: fc.integer({ min: 0, max: 1e6 }),
  }),
)
const geometryOf = (c: { kernel: number[]; stride: number[]; dilation: number[] }): WindowGeometry => ({
  kernel: c.kernel,
  stride: c.stride,
  dilation: c.dilation,
})
const shapeOf = (c: {
  kernel: number[]
  dilation: number[]
  extra: number[]
  batch: number
  channels: number
}): number[] => [
  c.batch,
  c.channels,
  ...c.kernel.map((k, i) => (c.dilation[i] as number) * (k - 1) + 1 + (c.extra[i] as number)),
]
/** The number of windows along every spatial axis. */
const outShape = (c: {
  kernel: number[]
  stride: number[]
  dilation: number[]
  extra: number[]
  batch: number
  channels: number
}): number[] =>
  c.kernel.map(
    (k, i) =>
      Math.floor(((shapeOf(c)[i + 2] as number) - (c.dilation[i] as number) * (k - 1) - 1) / (c.stride[i] as number)) +
      1,
  )
const RUNS = 60

describe('patchesOf and unpatchesOf', () => {
  it('a window of every offset, worked by hand', () => {
    const x = tensor([
      [
        [
          [1, 2, 3],
          [4, 5, 6],
          [7, 8, 9],
        ],
      ],
    ])
    const geometry = { kernel: [2, 2], stride: [1, 1], dilation: [1, 1] }
    expect(toArray(patchesOf(x, geometry))).toEqual([
      [
        [1, 2, 4, 5],
        [2, 3, 5, 6],
        [4, 5, 7, 8],
        [5, 6, 8, 9],
      ],
    ])
    const stepped = patchesOf(x, { kernel: [2, 2], stride: [1, 1], dilation: [2, 2] })
    expect(toArray(stepped)).toEqual([[[1], [3], [7], [9]]])
  })

  it('overlapping windows add where they are put back, worked by hand', () => {
    const geometry = { kernel: [2, 2], stride: [1, 1], dilation: [1, 1] }
    const ones = patchesOf(
      tensor([
        [
          [
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
          ],
        ],
      ]),
      geometry,
    )
    expect(toArray(unpatchesOf(ones, geometry, [3, 3]))).toEqual([
      [
        [
          [1, 2, 1],
          [2, 4, 2],
          [1, 2, 1],
        ],
      ],
    ])
  })

  it('the kernels equal the chain bit for bit, values and gradients, over random geometries', () => {
    fc.assert(
      fc.property(cases, (c) => {
        const geometry = geometryOf(c)
        const shape = shapeOf(c)
        const x = n(c.seed, shape)
        againstChain((v) => patchesOf(v, geometry), [x], c.seed, 'patches')
        const cols = patchesOf(x, geometry)
        againstChain((v) => unpatchesOf(v, geometry, shape.slice(2)), [cols], c.seed + 1, 'unpatches')
      }),
      { numRuns: RUNS },
    )
  })

  it('one is the adjoint of the other: the inner products agree', () => {
    const geometry = { kernel: [3, 2], stride: [2, 1], dilation: [1, 2] }
    const x = n(1, [2, 3, 7, 6])
    const cols = patchesOf(x, geometry)
    const c = n(2, cols.shape)
    const left = bits(sum(mul(cols, c)))
    const right = bits(sum(mul(x, unpatchesOf(c, geometry, [7, 6]))))
    expect(Math.abs((left[0] as number) - (right[0] as number))).toBeLessThan(1e-12)
  })

  it('float32 keeps its dtype and gives the chain', () => {
    const geometry = { kernel: [2, 2], stride: [1, 1], dilation: [1, 1] }
    const x = cast(n(3, [1, 2, 4, 4]), 'float32')
    expect(cpu.window?.('patches', geometry, [x as Tensor])).toBeUndefined()
    const out = patchesOf(x, geometry)
    expect(out.dtype).toBe('float32')
    same(out, patchesOf(onPlain(x), geometry), 'float32')
  })

  it('says so for a kernel that does not fit, a rank that does not match and windows of the wrong size', () => {
    const geometry = { kernel: [3], stride: [1], dilation: [1] }
    expect(() => patchesOf(n(1, [1, 1, 2]), geometry)).toThrow(OmaiError)
    expect(() => patchesOf(n(1, [1, 2]), geometry)).toThrow(OmaiError)
    expect(() => patchesOf(n(1, [1, 1, 5]), { kernel: [3], stride: [0], dilation: [1] })).toThrow(OmaiError)
    expect(() => unpatchesOf(n(1, [1, 3, 4]), geometry, [5])).toThrow(OmaiError)
    expect(() => unpatchesOf(n(1, [1, 4, 3]), geometry, [5])).toThrow(OmaiError)
  })

  it('checkPrimitive to the second order, under vmap, and in Taylor mode', () => {
    const geometry = { kernel: [2, 2], stride: [1, 2], dilation: [1, 1] }
    const x = n(4, [2, 2, 3, 5])
    expect(checkPrimitive((v: Value) => patchesOf(v, geometry), [x], { order: 2 }).failures).toEqual([])
    const cols = patchesOf(x, geometry)
    expect(checkPrimitive((v: Value) => unpatchesOf(v, geometry, [3, 5]), [cols], { order: 2 }).failures).toEqual([])
    const xs = n(5, [3, 2, 2, 3, 5])
    const looped = [0, 1, 2].flatMap((i) => bits(patchesOf(example(xs, i), geometry)))
    expect(bits(vmap((v: Value) => patchesOf(v, geometry), [0])(xs))).toEqual(looped)
    const direction = n(6, x.shape)
    const series = taylorCoefficients((v: Value) => patchesOf(v, geometry), x, direction, 3)
    same(series[0] as Value, patchesOf(x, geometry), 'series 0')
    same(series[1] as Value, patchesOf(direction, geometry), 'series 1')
    expect(bits(series[2] as Value).every((v) => v === 0)).toBe(true)
  })
})

describe('depthwiseWindows', () => {
  it('each channel is convolved with its own filters, worked by hand', () => {
    const x = tensor([
      [
        [1, 2, 3],
        [1, 1, 1],
      ],
    ])
    const w = tensor([[[1, 1]], [[2, 0]]])
    expect(toArray(depthwiseWindows(x, w, { kernel: [2], stride: [1], dilation: [1] }))).toEqual([
      [
        [3, 5],
        [2, 2],
      ],
    ])
    // Two filters for each channel: output channel c m + j is channel c with filter c m + j.
    const wide = tensor([[[1, 0]], [[0, 1]], [[1, 1]], [[1, -1]]])
    expect(toArray(depthwiseWindows(x, wide, { kernel: [2], stride: [1], dilation: [1] }))).toEqual([
      [
        [1, 2],
        [2, 3],
        [2, 2],
        [0, 0],
      ],
    ])
  })

  it('equals a loop over the windows to rounding, with stride and dilation', () => {
    const geometry = { kernel: [2, 3], stride: [2, 1], dilation: [2, 1] }
    const x = n(7, [2, 3, 6, 6])
    const w = n(8, [3, 1, 2, 3])
    const got = depthwiseWindows(x, w, geometry)
    const xd = toFlat(x)
    const wd = toFlat(w)
    const out = got.shape.slice(2)
    for (let b = 0; b < 2; b++)
      for (let c = 0; c < 3; c++)
        for (let i = 0; i < (out[0] as number); i++)
          for (let j = 0; j < (out[1] as number); j++) {
            let acc = 0
            for (let p = 0; p < 2; p++)
              for (let q = 0; q < 3; q++) {
                const at = ((b * 3 + c) * 6 + (i * 2 + p * 2)) * 6 + (j + q)
                acc += (xd[at] as number) * (wd[(c * 2 + p) * 3 + q] as number)
              }
            const value = toFlat(got)[((b * 3 + c) * (out[0] as number) + i) * (out[1] as number) + j] as number
            expect(Math.abs(value - acc)).toBeLessThan(1e-12)
          }
  })

  it('the kernels and their adjoints equal the chain bit for bit, over random geometries and multipliers', () => {
    fc.assert(
      fc.property(cases, (c) => {
        const geometry = geometryOf(c)
        const x = n(c.seed, shapeOf(c))
        const w = n(c.seed + 1, [c.channels * c.multiplier, 1, ...c.kernel])
        againstChain((a, b) => depthwiseWindows(a, b, geometry), [x, w], c.seed, 'depthwise')
      }),
      { numRuns: RUNS },
    )
  })

  it('float32 keeps its dtype and gives the chain', () => {
    const geometry = { kernel: [2], stride: [1], dilation: [1] }
    const x = cast(n(9, [2, 3, 5]), 'float32')
    const w = cast(n(10, [3, 1, 2]), 'float32')
    const out = depthwiseWindows(x, w, geometry)
    expect(out.dtype).toBe('float32')
    same(out, depthwiseWindows(onPlain(x), onPlain(w), geometry), 'float32')
  })

  it('says so for a weight that does not fit', () => {
    const geometry = { kernel: [2], stride: [1], dilation: [1] }
    const x = n(1, [1, 3, 5])
    expect(() => depthwiseWindows(x, n(2, [3, 2, 2]), geometry)).toThrow(OmaiError)
    expect(() => depthwiseWindows(x, n(2, [4, 1, 2]), geometry)).toThrow(OmaiError)
    expect(() => depthwiseWindows(x, n(2, [3, 1, 3]), geometry)).toThrow(OmaiError)
    expect(() => depthwiseWindows(x, n(2, [3, 1]), geometry)).toThrow(OmaiError)
    expect(() => depthwiseWindows(n(1, [1, 3, 1]), n(2, [3, 1, 2]), geometry)).toThrow(OmaiError)
  })

  it('checkPrimitive to the second order in the input and in the weight, a multiplier of two included', () => {
    const geometry = { kernel: [2, 2], stride: [1, 2], dilation: [1, 1] }
    const x = n(11, [2, 2, 3, 5])
    const w = n(12, [4, 1, 2, 2])
    const f = (a: Value, b: Value): Value => depthwiseWindows(a, b, geometry)
    expect(checkPrimitive(f, [x, w], { order: 2 }).failures).toEqual([])
  })

  it('under vmap with shared and with batched filters, and under vmap of the gradient', () => {
    const geometry = { kernel: [2], stride: [1], dilation: [1] }
    const xs = n(13, [3, 2, 4, 6])
    const w = n(14, [4, 1, 2])
    const ws = n(15, [3, 4, 1, 2])
    const f = (a: Value, b: Value): Value => depthwiseWindows(a, b, geometry)
    const looped = (g: (i: number) => Value): number[] => [0, 1, 2].flatMap((i) => bits(g(i)))
    expect(bits(vmap((a: Value) => f(a, w), [0])(xs))).toEqual(looped((i) => f(example(xs, i), w)))
    expect(bits(vmap(f, [0, 0])(xs, ws))).toEqual(looped((i) => f(example(xs, i), example(ws, i))))
    const cotangent = n(16, [2, 4, 5])
    const loss = (a: Value, b: Value): Value => sum(mul(f(a, b), cotangent))
    const gradient = (a: Value, b: Value): Value[] => grad((p: Value[]) => loss(p[0] as Value, p[1] as Value))([a, b])
    const batched = vmap((a: Value, b: Value) => gradient(a, b)[1] as Value, [0, 0])(xs, ws)
    expect(bits(batched)).toEqual(looped((i) => gradient(example(xs, i), example(ws, i))[1] as Value))
  })

  it('the series equal those of the chain', () => {
    const geometry = { kernel: [2, 2], stride: [1, 1], dilation: [1, 1] }
    const x = n(17, [2, 2, 3, 4])
    const w = n(18, [2, 1, 2, 2])
    const direction = n(19, x.shape)
    const fused = taylorCoefficients((u: Value) => depthwiseWindows(u, w, geometry), x, direction, 3)
    const chained = taylorCoefficients(
      (u: Value) => depthwiseWindows(u, onPlain(w), geometry),
      onPlain(x),
      onPlain(direction),
      3,
    )
    fused.forEach((term, k) => {
      const a = bits(term)
      const b = bits(chained[k] as Value)
      const scale = Math.max(1, ...b.map(Math.abs))
      expect(Math.max(...a.map((v, i) => Math.abs(v - (b[i] as number)))) / scale).toBeLessThan(1e-12)
    })
  })
})

describe('maxPoolWindows', () => {
  const g1 = { kernel: [2], stride: [2], dilation: [1] }

  it('takes the maximum of each window and shares the cotangent between equal elements, worked by hand', () => {
    const x = tensor([[[1, 3, 3, 2, 5, 4]]])
    expect(toArray(maxPoolWindows(x, g1))).toEqual([[[3, 3, 5]]])
    // The cotangent of every window is one.
    const pull = (v: Value): number[] =>
      bits(vjp((u: Value) => maxPoolWindows(u, g1), v).pullback(ones(maxPoolWindows(v, g1).shape)) as Value)
    expect(pull(x)).toEqual([0, 1, 1, 0, 1, 0])
    // Tied inside a window: the cotangent is divided.
    expect(pull(tensor([[[2, 2, 0, 0, -1, -1]]]))).toEqual([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    // A window padded with minus infinity that holds only padding shares it among the padding (as the reduction does).
    expect(pull(tensor([[[-Infinity, -Infinity, 4, -Infinity]]]))).toEqual([0.5, 0.5, 1, 0])
  })

  it('all elements equal: every element takes an equal share of 1/k', () => {
    const x = zeros([1, 1, 4]) as Value
    const g = { kernel: [4], stride: [1], dilation: [1] }
    const out = vjp((u: Value) => maxPoolWindows(u, g), x).pullback(tensor([[[1]]]))
    expect(bits(out as Value)).toEqual([0.25, 0.25, 0.25, 0.25])
  })

  it('a window that holds NaN gives NaN, and its elements take NaN', () => {
    const x = tensor([[[1, Number.NaN, 3, 4]]])
    expect(bits(maxPoolWindows(x, g1))[0]).toBeNaN()
    const out = vjp((u: Value) => maxPoolWindows(u, g1), x).pullback(tensor([[[1, 1]]]))
    const got = bits(out as Value)
    expect(got[0]).toBeNaN()
    expect(got[1]).toBeNaN()
    expect(got.slice(2)).toEqual([0, 1])
  })

  it('the kernels equal the chain bit for bit over random geometries, with ties', () => {
    fc.assert(
      fc.property(cases, (c) => {
        const geometry = geometryOf(c)
        againstChain((v) => maxPoolWindows(v, geometry), [tied(c.seed, shapeOf(c))], c.seed, 'maxPool with ties')
        againstChain((v) => maxPoolWindows(v, geometry), [n(c.seed, shapeOf(c))], c.seed, 'maxPool')
      }),
      { numRuns: RUNS },
    )
  })

  it('the kernels equal the chain bit for bit with infinities and NaN in the windows', () => {
    fc.assert(
      fc.property(cases, (c) => {
        const geometry = geometryOf(c)
        againstChain((v) => maxPoolWindows(v, geometry), [special(c.seed, shapeOf(c))], c.seed, 'maxPool special')
      }),
      { numRuns: RUNS },
    )
  })

  it('float32 keeps its dtype and gives the chain', () => {
    const x = cast(tied(20, [2, 2, 6]), 'float32')
    const out = maxPoolWindows(x, g1)
    expect(out.dtype).toBe('float32')
    same(out, maxPoolWindows(onPlain(x), g1), 'float32')
  })

  it('checkPrimitive to the second order, under vmap, and the forward derivative shares at ties', () => {
    const geometry = { kernel: [2, 2], stride: [1, 1], dilation: [1, 1] }
    const x = n(21, [2, 2, 4, 4])
    expect(checkPrimitive((v: Value) => maxPoolWindows(v, geometry), [x], { order: 2 }).failures).toEqual([])
    const xs = n(22, [3, 1, 2, 4, 4])
    const looped = [0, 1, 2].flatMap((i) => bits(maxPoolWindows(example(xs, i), geometry)))
    expect(bits(vmap((v: Value) => maxPoolWindows(v, geometry), [0])(xs))).toEqual(looped)
    const cotangent = n(23, [1, 2, 3, 3])
    const gradient = (v: Value): Value =>
      grad((u: Value) => sum(mul(maxPoolWindows(u, geometry), cotangent)))(v) as Value
    const batched = vmap(gradient, [0])(xs)
    expect(bits(batched)).toEqual([0, 1, 2].flatMap((i) => bits(gradient(example(xs, i)))))
    // The tangent of a window maximum is the mean of the tangents of the tied elements.
    const t = tensor([[[10, 20, 30, 40]]])
    const tied4 = tensor([[[1, 5, 5, 2]]])
    const wide = { kernel: [4], stride: [1], dilation: [1] }
    expect(bits(jvp((u: Value) => maxPoolWindows(u, wide), tied4, t).tangent as Value)).toEqual([25])
  })

  it('the series equal those through the reduction over windows', () => {
    const geometry = { kernel: [2, 2], stride: [1, 1], dilation: [1, 1] }
    const chainMax = (v: Value): Value => {
      const cols = patchesOf(v, geometry)
      const l = cols.shape[2] ?? 0
      return max(reshape(cols, [v.shape[0] ?? 0, v.shape[1] ?? 0, 4, l]), [2])
    }
    const x = n(24, [1, 2, 3, 3])
    const direction = n(25, x.shape)
    const fused = taylorCoefficients((u: Value) => maxPoolWindows(u, geometry), x, direction, 2)
    const chained = taylorCoefficients(chainMax, x, direction, 2)
    fused.forEach((term, k) => {
      const a = bits(term)
      const b = bits(chained[k] as Value)
      expect(Math.max(...a.map((v, i) => Math.abs(v - (b[i] as number))))).toBeLessThan(1e-12)
    })
  })
})

describe('avgPoolWindows', () => {
  const g1 = { kernel: [2], stride: [2], dilation: [1] }

  it('sums each window and divides, by one number or by one for each window, worked by hand', () => {
    const x = tensor([[[1, 3, 2, 6]]])
    expect(toArray(avgPoolWindows(x, g1, 2))).toEqual([[[2, 4]]])
    expect(toArray(avgPoolWindows(x, g1, tensor([1, 4])))).toEqual([[[4, 2]]])
  })

  it('the cotangent of each window is divided and spread over it, worked by hand', () => {
    const x = tensor([[[1, 3, 2, 6]]])
    const out = vjp((u: Value) => avgPoolWindows(u, g1, tensor([2, 4])), x).pullback(tensor([[[1, 1]]]))
    expect(bits(out as Value)).toEqual([0.5, 0.5, 0.25, 0.25])
  })

  it('the kernels equal the chain bit for bit over random geometries, with a number and with divisors for each window', () => {
    fc.assert(
      fc.property(cases, fc.boolean(), (c, perWindow) => {
        const geometry = geometryOf(c)
        const x = n(c.seed, shapeOf(c))
        const divisor = perWindow ? add(abs(n(c.seed + 5, outShape(c))), 1) : 3
        againstChain((v) => avgPoolWindows(v, geometry, divisor), [x], c.seed, 'avgPool')
        againstChain(
          (v) => avgPoolWindows(v, geometry, divisor),
          [special(c.seed, shapeOf(c))],
          c.seed,
          'avgPool special',
        )
      }),
      { numRuns: RUNS },
    )
  })

  it('says so for divisors that do not fit, are not float64 or are traced', () => {
    const x = n(1, [1, 1, 4])
    expect(() => avgPoolWindows(x, g1, tensor([1, 2, 3]))).toThrow(OmaiError)
    expect(() => avgPoolWindows(x, g1, tensor([[1, 2]]))).toThrow(OmaiError)
    expect(() => avgPoolWindows(x, g1, cast(tensor([1, 2]), 'float32'))).toThrow(OmaiError)
    expect(() => avgPoolWindows(n(1, [1, 4]), g1, 2)).toThrow(OmaiError)
    expect(() => grad((d: Value) => sum(avgPoolWindows(x, g1, d)))(tensor([1, 2]))).toThrow(OmaiError)
  })

  it('checkPrimitive to the second order, under vmap, and the series are linear', () => {
    const geometry = { kernel: [2, 2], stride: [1, 2], dilation: [1, 1] }
    const x = n(26, [2, 2, 3, 5])
    const f = (v: Value): Value => avgPoolWindows(v, geometry, 4)
    expect(checkPrimitive(f, [x], { order: 2 }).failures).toEqual([])
    const xs = n(27, [3, 2, 2, 3, 5])
    expect(bits(vmap(f, [0])(xs))).toEqual([0, 1, 2].flatMap((i) => bits(f(example(xs, i)))))
    const direction = n(28, x.shape)
    const series = taylorCoefficients(f, x, direction, 3)
    same(series[1] as Value, f(direction), 'series 1')
    expect(bits(series[3] as Value).every((v) => v === 0)).toBe(true)
  })
})

describe('adaptiveAvgStage', () => {
  it('averages the windows [floor(i n / size), ceil((i + 1) n / size)), worked by hand', () => {
    const x = tensor([[[1, 2, 3, 4]]])
    expect(toArray(adaptiveAvgStage(x, 2, 2))).toEqual([[[1.5, 3.5]]])
    // Windows may overlap when the output is larger than the input.
    expect(toArray(adaptiveAvgStage(tensor([[[1, 3]]]), 2, 3))).toEqual([[[1, 2, 3]]])
  })

  it('equals the chain bit for bit over axes, sizes and shapes, infinities and NaN included, values and gradients', () => {
    fc.assert(
      fc.property(
        fc.array(fc.integer({ min: 1, max: 6 }), { minLength: 1, maxLength: 3 }),
        fc.integer({ min: 1, max: 7 }),
        fc.nat(2),
        fc.integer({ min: 0, max: 1e6 }),
        fc.boolean(),
        (spatial, size, which, seed, nonFinite) => {
          const axis = 2 + (which % spatial.length)
          const shape = [2, 2, ...spatial]
          const x = nonFinite ? special(seed, shape) : n(seed, shape)
          againstChain((v) => adaptiveAvgStage(v, axis, size), [x], seed, 'adaptive')
        },
      ),
      { numRuns: RUNS },
    )
  })

  it('float32 is taken as float64, as the product with the float64 matrix does, and the kernel declines it', () => {
    const x = cast(n(29, [1, 2, 5]), 'float32')
    expect(cpu.adaptiveAvg?.(x as Tensor, 2, 2, false)).toBeUndefined()
    const out = adaptiveAvgStage(x, 2, 2)
    expect(out.dtype).toBe('float64')
    same(out, adaptiveAvgStage(cast(x, 'float64'), 2, 2), 'float32')
  })

  it('says so for an axis or a size that does not fit', () => {
    expect(() => adaptiveAvgStage(n(1, [1, 1, 4]), 3, 2)).toThrow(OmaiError)
    expect(() => adaptiveAvgStage(n(1, [1, 1, 4]), -1, 2)).toThrow(OmaiError)
    expect(() => adaptiveAvgStage(n(1, [1, 1, 4]), 2, 0)).toThrow(OmaiError)
    expect(() => adaptiveAvgStage(n(1, [1, 1, 4]), 2, 1.5)).toThrow(OmaiError)
  })

  it('checkPrimitive to the second order, under vmap, and the series are linear', () => {
    const x = n(30, [2, 2, 5, 3])
    const f = (v: Value): Value => adaptiveAvgStage(v, 2, 3)
    expect(checkPrimitive(f, [x], { order: 2 }).failures).toEqual([])
    const xs = n(31, [3, 2, 2, 5, 3])
    expect(bits(vmap(f, [0])(xs))).toEqual([0, 1, 2].flatMap((i) => bits(f(example(xs, i)))))
    const direction = n(32, x.shape)
    const series = taylorCoefficients(f, x, direction, 2)
    same(series[1] as Value, f(direction), 'series 1')
  })
})

describe('the CPU kernels', () => {
  const spec: WindowSpec = { kernel: [2], stride: [1], dilation: [1] }

  it('are offered for float64, decline another dtype and are absent from the plain backend', () => {
    const x = n(33, [1, 1, 4]) as Tensor
    expect(cpu.window?.('patches', spec, [x])).toBeDefined()
    expect(cpu.window?.('patches', spec, [cast(x, 'float32') as Tensor])).toBeUndefined()
    expect(plain.window).toBeUndefined()
    expect(plain.adaptiveAvg).toBeUndefined()
  })
})
