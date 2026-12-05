/**
 * Convolution and pooling as primitives over windows of the spatial axes of a `[B, C, *S]` array: the patch extraction behind
 * `im2col` and its adjoint, the depthwise convolution (every channel with its own filters) and its two adjoints, the maximum
 * and the average over windows, and one stage of adaptive average pooling. Each is one kernel that reads the windows in place
 * (see `Backend.window`) in place of the chain of operations it stands for (a gather through a table of indices, a batched product,
 * a scatter, windows materialised as copies), and equals that chain bit for bit, which stays here as the value of a backend
 * without the kernel or of another dtype. The derivative rules are written with the primitives of this file, so they differentiate
 * again: the patches and the pooling sums are linear and the adjoint of each is another of the family, the depthwise
 * convolution is bilinear with its two adjoints in a closed cycle, and the maximum shares a window's cotangent equally between its
 * tied elements, as the reduction it replaces does. The layers of `omai-engine/numerics/convolution` and `omai-engine/nn` are the
 * public face of these.
 */

import { OmaiError } from '../../base/index.ts'
import type { WindowKernel, WindowSpec } from '../backend.ts'
import { moveBatchAxis } from '../batching.ts'
import { arg, type BatchDim, type BatchResult, bind, bind1, definePrimitive, type Primitive } from '../primitive.ts'
import { sizeOf } from '../shape.ts'
import { fromStorage, type Tensor } from '../tensor.ts'
import { isTraced, type Value } from '../traced.ts'
import { add, cast, div, mul } from './arithmetic.ts'
import { equal } from './compare.ts'
import { scatterAdd, take } from './indexing.ts'
import { matmul } from './linear.ts'
import { max, sum } from './reduce.ts'
import { broadcastTo, moveaxis, reshape, swapaxes } from './shape.ts'

/** The windows of a padded array: the kernel size, the stride and the dilation along every spatial axis. */
export interface WindowGeometry {
  readonly kernel: readonly number[]
  readonly stride: readonly number[]
  readonly dilation: readonly number[]
}

/** What the primitives of this file are applied with: the geometry, and what a kernel needs besides (see {@link WindowSpec}). */

// ---------------------------------------------------------------------------------------------------------------------
// Geometry

/** The number of windows along every axis of a padded size, from the plain formula; throws for a kernel too large. */
function outputSize(size: readonly number[], g: WindowGeometry, name: string): number[] {
  if (g.kernel.length !== size.length || g.stride.length !== size.length || g.dilation.length !== size.length) {
    throw new OmaiError(
      'shape',
      `${name}: the kernel, stride and dilation must have one entry for each of the ${size.length} spatial axes`,
    )
  }
  const out = size.map((n, i) => {
    const k = g.kernel[i] as number
    const s = g.stride[i] as number
    const d = g.dilation[i] as number
    if (!(k >= 1 && s >= 1 && d >= 1))
      throw new OmaiError('value', `${name}: kernel, stride and dilation must be at least one`)
    return Math.floor((n - d * (k - 1) - 1) / s) + 1
  })
  if (out.some((o) => o < 1)) throw new OmaiError('shape', 'convolution: the kernel is larger than the (padded) input')
  return out
}

/** The index of every element of every window into a flattened plane, kernel offsets major (the table of the gather chain). */
function patchIndices(size: readonly number[], g: WindowGeometry): Int32Array {
  const d = size.length
  const out = outputSize(size, g, 'patches')
  const strides = size.map((_, i) => sizeOf(size.slice(i + 1)))
  const nk = sizeOf(g.kernel)
  const nl = sizeOf(out)
  const idx = new Int32Array(nk * nl)
  const kpos = new Array<number>(d).fill(0)
  for (let a = 0; a < nk; a++) {
    let rem = a
    for (let i = d - 1; i >= 0; i--) {
      kpos[i] = rem % (g.kernel[i] as number)
      rem = Math.floor(rem / (g.kernel[i] as number))
    }
    for (let b = 0; b < nl; b++) {
      let r = b
      let flat = 0
      for (let i = d - 1; i >= 0; i--) {
        const o = r % (out[i] as number)
        r = Math.floor(r / (out[i] as number))
        flat += (o * (g.stride[i] as number) + (kpos[i] as number) * (g.dilation[i] as number)) * (strides[i] as number)
      }
      idx[a * nl + b] = flat
    }
  }
  return idx
}

/** Run a window kernel of the input's backend, or the chain of operations where it has none (or does not take the dtype). */
function runWindow(
  kind: WindowKernel,
  p: WindowSpec,
  inputs: readonly Tensor[],
  chain: () => Value,
): readonly Tensor[] {
  const fused = (inputs[0] as Tensor).backend.window?.(kind, p, inputs)
  return [fused ?? (chain() as Tensor)]
}

/** The geometry of a primitive's parameters, without what a kernel needs besides. */
const geometryOf = (p: WindowSpec): WindowGeometry => ({ kernel: p.kernel, stride: p.stride, dilation: p.dilation })

/**
 * Fold the batch of `vmap` into the leading axis of the operands that are all `[B, ...]` (`lead`), the others (`shared`) staying as
 * they are: one call over `n B` examples.
 */
function foldedBatch(
  primitive: Primitive<WindowSpec>,
  lead: readonly Value[],
  ds: readonly BatchDim[],
  p: WindowSpec,
  n: number,
  shared: readonly Value[] = [],
): BatchResult {
  const folded = lead.map((x, i) => {
    const v = moveBatchAxis(x, ds[i] ?? null, 0, n)
    return reshape(v, [n * (v.shape[1] ?? 1), ...v.shape.slice(2)])
  })
  const outs = bind(primitive, [...folded, ...shared], p)
  return {
    outputs: outs.map((o) => reshape(o, [n, (o.shape[0] ?? 0) / n, ...o.shape.slice(1)])),
    dims: outs.map(() => 0),
  }
}

/** An operand `[n, B, C, ...]` as `[B, n C, ...]`: the examples of a batch as channels of their own. */
const channelsOf = (v: Value): Value => {
  const moved = moveaxis(v, 0, 1)
  return reshape(moved, [moved.shape[0] ?? 1, (moved.shape[1] ?? 1) * (moved.shape[2] ?? 1), ...moved.shape.slice(3)])
}

/** The inverse of {@link channelsOf} for a result `[B, n C, ...]`. */
const examplesOf = (v: Value, n: number): Value =>
  moveaxis(reshape(v, [v.shape[0] ?? 1, n, (v.shape[1] ?? 1) / n, ...v.shape.slice(2)]), 1, 0)

// ---------------------------------------------------------------------------------------------------------------------
// Patches and their adjoint

/** The gather chain of {@link patchesPrimitive}: `take` through the table of indices. */
function patchesChain(x: Value, p: WindowSpec): Value {
  const [b = 0, c = 0, ...size] = x.shape
  const idx = patchIndices(size, p)
  const gathered = take(reshape(x, [b, c, sizeOf(size)]), fromStorage(idx, [idx.length], 'int32'), 2)
  return reshape(gathered, [b, c * sizeOf(p.kernel), idx.length / sizeOf(p.kernel)])
}

/** The scatter chain of {@link unpatchesPrimitive}: `scatterAdd` through the same table, for every row. */
function unpatchesChain(cols: Value, p: WindowSpec): Value {
  const size = p.size as readonly number[]
  const idx = patchIndices(size, p)
  const [b = 0, ck = 0] = cols.shape
  const c = ck / sizeOf(p.kernel)
  const full = new Int32Array(b * c * idx.length)
  for (let r = 0; r < b * c; r++) full.set(idx, r * idx.length)
  const summed = scatterAdd(
    [b, c, sizeOf(size)],
    fromStorage(full, [b, c, idx.length], 'int32'),
    reshape(cols, [b, c, idx.length]),
    2,
  )
  return reshape(summed, [b, c, ...size])
}

const patchesPrimitive: Primitive<WindowSpec> = definePrimitive<WindowSpec>({
  name: 'patches',
  linear: true,
  abstractEval: (xs, p) => {
    const x = arg(xs, 0)
    const [b = 0, c = 0, ...size] = x.shape
    return [{ shape: [b, c * sizeOf(p.kernel), sizeOf(outputSize(size, p, 'patches'))], dtype: x.dtype }]
  },
  impl: (xs, p) => runWindow('patches', p, [arg(xs, 0)], () => patchesChain(arg(xs, 0), p)),
  jvp: (_xs, ts, p) => {
    const t = arg(ts, 0)
    return [t === null ? null : bind1(patchesPrimitive, [t], p)]
  },
  vjp: (gs, xs, p) => {
    const g = arg(gs, 0)
    return [g === null ? null : bind1(unpatchesPrimitive, [g], { ...p, size: arg(xs, 0).shape.slice(2) })]
  },
  batch: (xs, ds, p, n) => foldedBatch(patchesPrimitive, xs, ds, p, n),
  describe: (p) => `kernel=[${p.kernel.join(',')}], stride=[${p.stride.join(',')}], dilation=[${p.dilation.join(',')}]`,
})

const unpatchesPrimitive: Primitive<WindowSpec> = definePrimitive<WindowSpec>({
  name: 'unpatches',
  linear: true,
  abstractEval: (xs, p) => {
    const x = arg(xs, 0)
    const [b = 0, ck = 0] = x.shape
    return [{ shape: [b, ck / sizeOf(p.kernel), ...(p.size as readonly number[])], dtype: x.dtype }]
  },
  impl: (xs, p) => runWindow('unpatches', p, [arg(xs, 0)], () => unpatchesChain(arg(xs, 0), p)),
  jvp: (_xs, ts, p) => {
    const t = arg(ts, 0)
    return [t === null ? null : bind1(unpatchesPrimitive, [t], p)]
  },
  vjp: (gs, _xs, p) => {
    const g = arg(gs, 0)
    return [g === null ? null : bind1(patchesPrimitive, [g], geometryOf(p))]
  },
  batch: (xs, ds, p, n) => foldedBatch(unpatchesPrimitive, xs, ds, p, n),
  describe: (p) => `size=[${(p.size ?? []).join(',')}], kernel=[${p.kernel.join(',')}], stride=[${p.stride.join(',')}]`,
})

/**
 * The elements of every window of a `[B, C, *S]` array: `[B, C prod(K), L]`, channels major, then the offsets in the kernel in
 * row-major order, and `L` windows. It is `im2col` of an array that is already padded, as one gather that reads the windows
 * in place, and equals the `take` through a table of indices that it replaces.
 *
 * @param x - The padded input `[B, C, *S]`.
 * @param geometry - Kernel size, stride and dilation along each spatial axis.
 * @returns The windows.
 * @throws OmaiError with code `shape` when the rank or the geometry does not match, or the kernel is larger than the input.
 * @internal
 * @example
 * ```ts
 * import { patchesOf, tensor, toArray } from 'omai-engine/tensor'
 * toArray(patchesOf(tensor([[[1, 2, 3, 4]]]), { kernel: [2], stride: [1], dilation: [1] })) // => [[[1, 2, 3], [2, 3, 4]]]
 * ```
 */
export function patchesOf(x: Value, geometry: WindowGeometry): Value {
  if (x.shape.length !== geometry.kernel.length + 2) {
    throw new OmaiError('shape', `im2col: input must be [B, C, ...${geometry.kernel.length} spatial axes]`)
  }
  outputSize(x.shape.slice(2), geometry, 'im2col')
  return bind1(patchesPrimitive, [x], geometry)
}

/**
 * The adjoint of {@link patchesOf}: windows `[B, C prod(K), L]` added back into an array `[B, C, *size]`, summing where windows
 * overlap (`col2im` onto an array that is not yet unpadded).
 *
 * @param cols - The windows.
 * @param geometry - Kernel size, stride and dilation along each spatial axis.
 * @param size - The spatial size of the result.
 * @returns The array.
 * @throws OmaiError with code `shape` when the windows do not match the geometry and the size.
 * @internal
 * @example
 * ```ts
 * import { patchesOf, tensor, toArray, unpatchesOf } from 'omai-engine/tensor'
 * const geometry = { kernel: [2], stride: [1], dilation: [1] }
 * toArray(unpatchesOf(patchesOf(tensor([[[1, 1, 1, 1]]]), geometry), geometry, [4])) // => [[[1, 2, 2, 1]]]
 * ```
 */
export function unpatchesOf(cols: Value, geometry: WindowGeometry, size: readonly number[]): Value {
  const nk = sizeOf(geometry.kernel)
  const nl = sizeOf(outputSize(size, geometry, 'col2im'))
  if (cols.shape.length !== 3 || (cols.shape[1] ?? 0) % nk !== 0 || cols.shape[2] !== nl) {
    throw new OmaiError('shape', `col2im: windows [B, C ${nk}, ${nl}] expected, got [${cols.shape.join(', ')}]`)
  }
  return bind1(unpatchesPrimitive, [cols], { ...geometry, size })
}

// ---------------------------------------------------------------------------------------------------------------------
// Depthwise convolution

/** The windows of `x` as `[B, C, nk, L]`. */
const windowed = (x: Value, p: WindowSpec): Value => {
  const cols = patchesChain(x, p)
  return reshape(cols, [x.shape[0] ?? 0, x.shape[1] ?? 0, sizeOf(p.kernel), cols.shape[2] ?? 0])
}

/** The product chain of {@link depthwisePrimitive}: the windows against the filters of each channel, one batched product. */
function depthwiseChain(x: Value, w: Value, p: WindowSpec): Value {
  const [b = 0, c = 0, ...size] = x.shape
  const cout = w.shape[0] ?? 0
  const out = matmul(reshape(w, [1, c, cout / c, sizeOf(p.kernel)]), windowed(x, p))
  return reshape(out, [b, cout, ...outputSize(size, p, 'depthwise')])
}

/** The chain of {@link depthwiseInputPrimitive}: the transposed product, then the scatter of the windows. */
function depthwiseInputChain(g: Value, w: Value, p: WindowSpec): Value {
  const c = p.channels as number
  const [b = 0, cout = 0] = g.shape
  const nk = sizeOf(p.kernel)
  const l = sizeOf(g.shape.slice(2))
  const cols = matmul(swapaxes(reshape(w, [1, c, cout / c, nk]), 2, 3), reshape(g, [b, c, cout / c, l]))
  return unpatchesChain(reshape(cols, [b, c * nk, l]), p)
}

/** The chain of {@link depthwiseWeightPrimitive}: the product of the cotangent with the windows, summed over the examples. */
function depthwiseWeightChain(g: Value, x: Value, p: WindowSpec): Value {
  const c = x.shape[1] ?? 0
  const [b = 0, cout = 0] = g.shape
  const l = sizeOf(g.shape.slice(2))
  const prod = matmul(reshape(g, [b, c, cout / c, l]), swapaxes(windowed(x, p), 2, 3))
  return reshape(b === 1 ? prod : sum(prod, [0], true), [cout, 1, ...p.kernel])
}

const depthwisePrimitive: Primitive<WindowSpec> = definePrimitive<WindowSpec>({
  name: 'depthwise',
  abstractEval: (xs, p) => {
    const x = arg(xs, 0)
    const [b = 0, , ...size] = x.shape
    return [{ shape: [b, arg(xs, 1).shape[0] ?? 0, ...outputSize(size, p, 'depthwise')], dtype: x.dtype }]
  },
  impl: (xs, p) => runWindow('depthwise', p, [arg(xs, 0), arg(xs, 1)], () => depthwiseChain(arg(xs, 0), arg(xs, 1), p)),
  jvp: (xs, ts, p) => {
    const tx = arg(ts, 0)
    const tw = arg(ts, 1)
    const dx = tx === null ? null : bind1(depthwisePrimitive, [tx, arg(xs, 1)], p)
    const dw = tw === null ? null : bind1(depthwisePrimitive, [arg(xs, 0), tw], p)
    return [dx === null ? dw : dw === null ? dx : add(dx, dw)]
  },
  vjp: (gs, xs, p, _outs, needs) => {
    const g = arg(gs, 0)
    if (g === null) return [null, null]
    const x = arg(xs, 0)
    const dx =
      needs?.[0] === false
        ? null
        : bind1(depthwiseInputPrimitive, [g, arg(xs, 1)], { ...p, size: x.shape.slice(2), channels: x.shape[1] ?? 0 })
    const dw = needs?.[1] === false ? null : bind1(depthwiseWeightPrimitive, [g, x], p)
    return [dx, dw]
  },
  // Examples that share the filters are more examples in the batch axis; examples with filters of their own are channels of their own.
  batch: (xs, ds, p, n) => {
    if (arg(ds, 1) === null) return foldedBatch(depthwisePrimitive, [arg(xs, 0)], [arg(ds, 0)], p, n, [arg(xs, 1)])
    const x = channelsOf(moveBatchAxis(arg(xs, 0), arg(ds, 0), 0, n))
    const w = moveBatchAxis(arg(xs, 1), arg(ds, 1), 0, n)
    const out = bind1(depthwisePrimitive, [x, reshape(w, [n * (w.shape[1] ?? 0), ...w.shape.slice(2)])], p)
    return { outputs: [examplesOf(out, n)], dims: [0] }
  },
  describe: (p) => `kernel=[${p.kernel.join(',')}], stride=[${p.stride.join(',')}], dilation=[${p.dilation.join(',')}]`,
})

const depthwiseInputPrimitive: Primitive<WindowSpec> = definePrimitive<WindowSpec>({
  name: 'depthwiseInput',
  abstractEval: (xs, p) => {
    const g = arg(xs, 0)
    return [{ shape: [g.shape[0] ?? 0, p.channels as number, ...(p.size as readonly number[])], dtype: g.dtype }]
  },
  impl: (xs, p) =>
    runWindow('depthwiseInput', p, [arg(xs, 0), arg(xs, 1)], () => depthwiseInputChain(arg(xs, 0), arg(xs, 1), p)),
  jvp: (xs, ts, p) => {
    const tg = arg(ts, 0)
    const tw = arg(ts, 1)
    const a = tg === null ? null : bind1(depthwiseInputPrimitive, [tg, arg(xs, 1)], p)
    const b = tw === null ? null : bind1(depthwiseInputPrimitive, [arg(xs, 0), tw], p)
    return [a === null ? b : b === null ? a : add(a, b)]
  },
  // <A(g, w), h> = <g, f(h, w)> = <w, B(g, h)>
  vjp: (gs, xs, p, _outs, needs) => {
    const h = arg(gs, 0)
    if (h === null) return [null, null]
    const geometry = geometryOf(p)
    const dg = needs?.[0] === false ? null : bind1(depthwisePrimitive, [h, arg(xs, 1)], geometry)
    const dw = needs?.[1] === false ? null : bind1(depthwiseWeightPrimitive, [arg(xs, 0), h], geometry)
    return [dg, dw]
  },
  batch: (xs, ds, p, n) => {
    if (arg(ds, 1) === null) return foldedBatch(depthwiseInputPrimitive, [arg(xs, 0)], [arg(ds, 0)], p, n, [arg(xs, 1)])
    const g = channelsOf(moveBatchAxis(arg(xs, 0), arg(ds, 0), 0, n))
    const w = moveBatchAxis(arg(xs, 1), arg(ds, 1), 0, n)
    const out = bind1(depthwiseInputPrimitive, [g, reshape(w, [n * (w.shape[1] ?? 0), ...w.shape.slice(2)])], {
      ...p,
      channels: n * (p.channels as number),
    })
    return { outputs: [examplesOf(out, n)], dims: [0] }
  },
  describe: (p) => `size=[${(p.size ?? []).join(',')}], channels=${p.channels}, kernel=[${p.kernel.join(',')}]`,
})

const depthwiseWeightPrimitive: Primitive<WindowSpec> = definePrimitive<WindowSpec>({
  name: 'depthwiseWeight',
  abstractEval: (xs, p) => [{ shape: [arg(xs, 0).shape[1] ?? 0, 1, ...p.kernel], dtype: arg(xs, 0).dtype }],
  impl: (xs, p) =>
    runWindow('depthwiseWeight', p, [arg(xs, 0), arg(xs, 1)], () => depthwiseWeightChain(arg(xs, 0), arg(xs, 1), p)),
  jvp: (xs, ts, p) => {
    const tg = arg(ts, 0)
    const tx = arg(ts, 1)
    const a = tg === null ? null : bind1(depthwiseWeightPrimitive, [tg, arg(xs, 1)], p)
    const b = tx === null ? null : bind1(depthwiseWeightPrimitive, [arg(xs, 0), tx], p)
    return [a === null ? b : b === null ? a : add(a, b)]
  },
  // <B(g, x), k> = <g, f(x, k)> = <x, A(g, k)>
  vjp: (gs, xs, p, _outs, needs) => {
    const k = arg(gs, 0)
    if (k === null) return [null, null]
    const x = arg(xs, 1)
    const dg = needs?.[0] === false ? null : bind1(depthwisePrimitive, [x, k], p)
    const dx =
      needs?.[1] === false
        ? null
        : bind1(depthwiseInputPrimitive, [arg(xs, 0), k], { ...p, size: x.shape.slice(2), channels: x.shape[1] ?? 0 })
    return [dg, dx]
  },
  batch: (xs, ds, p, n) => {
    const g = channelsOf(moveBatchAxis(arg(xs, 0), arg(ds, 0), 0, n))
    const x = channelsOf(moveBatchAxis(arg(xs, 1), arg(ds, 1), 0, n))
    const out = bind1(depthwiseWeightPrimitive, [g, x], p)
    return { outputs: [reshape(out, [n, (out.shape[0] ?? 0) / n, ...out.shape.slice(1)])], dims: [0] }
  },
  describe: (p) => `kernel=[${p.kernel.join(',')}], stride=[${p.stride.join(',')}], dilation=[${p.dilation.join(',')}]`,
})

/**
 * Depthwise convolution of a padded array: output channel `c m + j` is input channel `c` convolved with filter `c m + j` of
 * `w` (`[C m, 1, *K]`). One kernel in place of the windows, the batched product of the layers that stand for the groups, and its
 * scatter; it equals that chain bit for bit, and its two adjoints (the cotangent in the input and in the weight) are kernels too.
 *
 * @param x - The padded input `[B, C, *S]`.
 * @param w - The filters `[C m, 1, *K]`.
 * @param geometry - Stride and dilation along each spatial axis (the kernel is `K`).
 * @returns `[B, C m, *O]`.
 * @throws OmaiError with code `shape` when the weight is not `[C m, 1, *K]` or the kernel is larger than the input.
 * @internal
 * @example
 * ```ts
 * import { depthwiseWindows, tensor, toArray } from 'omai-engine/tensor'
 * const x = tensor([[[1, 2, 3], [1, 1, 1]]])
 * toArray(depthwiseWindows(x, tensor([[[1, 1]], [[2, 0]]]), { kernel: [2], stride: [1], dilation: [1] })) // => [[[3, 5], [2, 2]]]
 * ```
 */
export function depthwiseWindows(x: Value, w: Value, geometry: WindowGeometry): Value {
  const d = geometry.kernel.length
  const c = x.shape[1] ?? 0
  if (
    x.shape.length !== d + 2 ||
    w.shape.length !== d + 2 ||
    w.shape[1] !== 1 ||
    c === 0 ||
    (w.shape[0] ?? 0) % c !== 0 ||
    geometry.kernel.some((k, i) => k !== w.shape[i + 2])
  ) {
    throw new OmaiError(
      'shape',
      'depthwise: weight must be [C_in multiplier, 1, ...kernel] for an input [B, C_in, ...spatial]',
    )
  }
  outputSize(x.shape.slice(2), geometry, 'depthwise')
  return bind1(depthwisePrimitive, [x, w], geometry)
}

// ---------------------------------------------------------------------------------------------------------------------
// Maximum over windows

/** The elements of each window, the maximum of each and the share of each element in it, from operations. */
function composedShares(x: Value, y: Value, p: WindowSpec): { readonly shares: Value; readonly windows: Value } {
  const windows = windowed(x, p)
  const [b = 0, c = 0] = x.shape
  const top = reshape(y, [b, c, 1, sizeOf(y.shape.slice(2))])
  const mask = cast(equal(windows, broadcastTo(top, windows.shape)), x.dtype)
  const count = broadcastTo(sum(mask, [2], true), windows.shape)
  return { shares: div(mask, count), windows }
}

const maxPoolPrimitive: Primitive<WindowSpec> = definePrimitive<WindowSpec>({
  name: 'maxPool',
  abstractEval: (xs, p) => {
    const x = arg(xs, 0)
    const [b = 0, c = 0, ...size] = x.shape
    return [{ shape: [b, c, ...outputSize(size, p, 'maxPool')], dtype: x.dtype }]
  },
  impl: (xs, p) =>
    runWindow('maxPool', p, [arg(xs, 0)], () => {
      const x = arg(xs, 0)
      const [b = 0, c = 0, ...size] = x.shape
      return reshape(max(windowed(x, p), 2), [b, c, ...outputSize(size, p, 'maxPool')])
    }),
  jvp: (xs, ts, p, outs) => {
    const t = arg(ts, 0)
    return [t === null ? null : bind1(maxPoolSharePrimitive, [t, arg(xs, 0), arg(outs, 0)], p)]
  },
  vjp: (gs, xs, p, outs) => {
    const g = arg(gs, 0)
    return [g === null ? null : bind1(maxPoolGradPrimitive, [g, arg(xs, 0), arg(outs, 0)], p)]
  },
  batch: (xs, ds, p, n) => foldedBatch(maxPoolPrimitive, xs, ds, p, n),
  describe: (p) => `kernel=[${p.kernel.join(',')}], stride=[${p.stride.join(',')}], dilation=[${p.dilation.join(',')}]`,
})

// The cotangent of a window maximum goes to the elements equal to it, shared equally (a window with a NaN gives NaN to all of
// its elements); the shares are constant in the input (they move only at ties), so the primitive is linear in the cotangent and
// has no derivative in `x` and `y`, as the reduction's rule, with its comparison, had none.
const maxPoolGradPrimitive: Primitive<WindowSpec> = definePrimitive<WindowSpec>({
  name: 'maxPoolGrad',
  abstractEval: (xs) => [arg(xs, 1)],
  impl: (xs, p) =>
    runWindow('maxPoolGrad', p, [arg(xs, 0), arg(xs, 1), arg(xs, 2)], () => {
      const g = arg(xs, 0)
      const x = arg(xs, 1)
      const { shares, windows } = composedShares(x, arg(xs, 2), p)
      const [b = 0, c = 0, ...size] = x.shape
      const spread = mul(broadcastTo(reshape(g, [b, c, 1, sizeOf(g.shape.slice(2))]), windows.shape), shares)
      return unpatchesChain(reshape(spread, [b, c * sizeOf(p.kernel), sizeOf(g.shape.slice(2))]), { ...p, size })
    }),
  jvp: (xs, ts, p) => {
    const t = arg(ts, 0)
    return [t === null ? null : bind1(maxPoolGradPrimitive, [t, arg(xs, 1), arg(xs, 2)], p)]
  },
  vjp: (gs, xs, p, _outs, needs) => {
    const h = arg(gs, 0)
    if (h === null || needs?.[0] === false) return [null, null, null]
    return [bind1(maxPoolSharePrimitive, [h, arg(xs, 1), arg(xs, 2)], p), null, null]
  },
  batch: (xs, ds, p, n) => foldedBatch(maxPoolGradPrimitive, xs, ds, p, n),
  describe: (p) => `kernel=[${p.kernel.join(',')}], stride=[${p.stride.join(',')}], dilation=[${p.dilation.join(',')}]`,
})

const maxPoolSharePrimitive: Primitive<WindowSpec> = definePrimitive<WindowSpec>({
  name: 'maxPoolShare',
  abstractEval: (xs) => [arg(xs, 2)],
  impl: (xs, p) =>
    runWindow('maxPoolShare', p, [arg(xs, 0), arg(xs, 1), arg(xs, 2)], () => {
      const y = arg(xs, 2)
      const { shares } = composedShares(arg(xs, 1), y, p)
      return reshape(sum(mul(windowed(arg(xs, 0), p), shares), [2]), y.shape)
    }),
  jvp: (xs, ts, p) => {
    const t = arg(ts, 0)
    return [t === null ? null : bind1(maxPoolSharePrimitive, [t, arg(xs, 1), arg(xs, 2)], p)]
  },
  vjp: (gs, xs, p, _outs, needs) => {
    const h = arg(gs, 0)
    if (h === null || needs?.[0] === false) return [null, null, null]
    return [bind1(maxPoolGradPrimitive, [h, arg(xs, 1), arg(xs, 2)], p), null, null]
  },
  batch: (xs, ds, p, n) => foldedBatch(maxPoolSharePrimitive, xs, ds, p, n),
  describe: (p) => `kernel=[${p.kernel.join(',')}], stride=[${p.stride.join(',')}], dilation=[${p.dilation.join(',')}]`,
})

/**
 * The maximum of every window of a padded array, `[B, C, *S]` to `[B, C, *O]`, as one kernel that reads the windows in place.
 * Its derivative gives each window's cotangent to the elements equal to the maximum, shared equally among them (all of the
 * window's elements, as NaN, where the window holds a NaN), as the `max` over materialised windows does, bit for bit.
 *
 * @param x - The padded input `[B, C, *S]` (pad with `-Infinity` for a pooling that ignores the padding).
 * @param geometry - Kernel size, stride and dilation along each spatial axis.
 * @returns The maxima.
 * @throws OmaiError with code `shape` when the rank or the geometry does not match, or the kernel is larger than the input.
 * @internal
 * @example
 * ```ts
 * import { maxPoolWindows, tensor, toArray } from 'omai-engine/tensor'
 * toArray(maxPoolWindows(tensor([[[1, 3, 2, 5, 4]]]), { kernel: [2], stride: [2], dilation: [1] })) // => [[[3, 5]]]
 * ```
 */
export function maxPoolWindows(x: Value, geometry: WindowGeometry): Value {
  if (x.shape.length !== geometry.kernel.length + 2) {
    throw new OmaiError('shape', `maxPool: input must be [B, C, ...${geometry.kernel.length} spatial axes]`)
  }
  outputSize(x.shape.slice(2), geometry, 'maxPool')
  return bind1(maxPoolPrimitive, [x], geometry)
}

// ---------------------------------------------------------------------------------------------------------------------
// Average over windows

const avgPoolPrimitive: Primitive<WindowSpec> = definePrimitive<WindowSpec>({
  name: 'avgPool',
  linear: true,
  abstractEval: (xs, p) => {
    const x = arg(xs, 0)
    const [b = 0, c = 0, ...size] = x.shape
    return [{ shape: [b, c, ...outputSize(size, p, 'avgPool')], dtype: x.dtype }]
  },
  impl: (xs, p) =>
    runWindow('avgPool', p, [arg(xs, 0)], () => {
      const x = arg(xs, 0)
      const [b = 0, c = 0, ...size] = x.shape
      const out = outputSize(size, p, 'avgPool')
      return div(reshape(sum(windowed(x, p), [2]), [b, c, ...out]), p.divisor as number | Value)
    }),
  jvp: (_xs, ts, p) => {
    const t = arg(ts, 0)
    return [t === null ? null : bind1(avgPoolPrimitive, [t], p)]
  },
  vjp: (gs, xs, p) => {
    const g = arg(gs, 0)
    return [g === null ? null : bind1(avgPoolAdjointPrimitive, [g], { ...p, size: arg(xs, 0).shape.slice(2) })]
  },
  batch: (xs, ds, p, n) => foldedBatch(avgPoolPrimitive, xs, ds, p, n),
  describe: (p) => `kernel=[${p.kernel.join(',')}], stride=[${p.stride.join(',')}]`,
})

const avgPoolAdjointPrimitive: Primitive<WindowSpec> = definePrimitive<WindowSpec>({
  name: 'avgPoolAdjoint',
  linear: true,
  abstractEval: (xs, p) => {
    const g = arg(xs, 0)
    return [{ shape: [g.shape[0] ?? 0, g.shape[1] ?? 0, ...(p.size as readonly number[])], dtype: g.dtype }]
  },
  impl: (xs, p) =>
    runWindow('avgPoolAdjoint', p, [arg(xs, 0)], () => {
      const g = arg(xs, 0)
      const [b = 0, c = 0, ...out] = g.shape
      const share = div(g, p.divisor as number | Value)
      const l = sizeOf(out)
      const spread = broadcastTo(reshape(share, [b, c, 1, l]), [b, c, sizeOf(p.kernel), l])
      return unpatchesChain(reshape(spread, [b, c * sizeOf(p.kernel), l]), p)
    }),
  jvp: (_xs, ts, p) => {
    const t = arg(ts, 0)
    return [t === null ? null : bind1(avgPoolAdjointPrimitive, [t], p)]
  },
  vjp: (gs, _xs, p) => {
    const h = arg(gs, 0)
    return [h === null ? null : bind1(avgPoolPrimitive, [h], p)]
  },
  batch: (xs, ds, p, n) => foldedBatch(avgPoolAdjointPrimitive, xs, ds, p, n),
  describe: (p) => `size=[${(p.size ?? []).join(',')}], kernel=[${p.kernel.join(',')}], stride=[${p.stride.join(',')}]`,
})

/**
 * The average of every window of a padded array, `[B, C, *S]` to `[B, C, *O]`: each window's sum, taken in order from zero,
 * divided by its divisor. One kernel that reads the windows in place; it equals the sum over materialised windows divided by the
 * divisors bit for bit, and is linear, with the scatter of the divided cotangent as its adjoint.
 *
 * @param x - The padded input `[B, C, *S]`.
 * @param geometry - Kernel size and stride along each spatial axis (the dilation is 1).
 * @param divisor - The divisor of every window: one number, or a float64 tensor shaped like the output's spatial axes (a constant).
 * @returns The averages.
 * @throws OmaiError with code `shape` when the rank or the geometry does not match, the kernel is larger than the input, or the
 *   divisors are not one for each window.
 * @internal
 * @example
 * ```ts
 * import { avgPoolWindows, tensor, toArray } from 'omai-engine/tensor'
 * toArray(avgPoolWindows(tensor([[[1, 3, 2, 6]]]), { kernel: [2], stride: [2], dilation: [1] }, 2)) // => [[[2, 4]]]
 * ```
 */
export function avgPoolWindows(x: Value, geometry: WindowGeometry, divisor: number | Value): Value {
  if (x.shape.length !== geometry.kernel.length + 2) {
    throw new OmaiError('shape', `avgPool: input must be [B, C, ...${geometry.kernel.length} spatial axes]`)
  }
  const out = outputSize(x.shape.slice(2), geometry, 'avgPool')
  if (typeof divisor !== 'number') {
    if (isTraced(divisor)) throw new OmaiError('value', 'avgPool: the divisors are constants, not a traced value')
    if (
      divisor.dtype !== 'float64' ||
      divisor.shape.length !== out.length ||
      divisor.shape.some((s, i) => s !== out[i])
    ) {
      throw new OmaiError(
        'shape',
        `avgPool: the divisors must be a float64 tensor [${out.join(', ')}], one for each window`,
      )
    }
  }
  return bind1(avgPoolPrimitive, [x], { ...geometry, divisor })
}

// ---------------------------------------------------------------------------------------------------------------------
// Adaptive average pooling

/** What {@link adaptiveAvgPrimitive} is applied with: the axis, and the length of the result along it. */
interface AdaptiveParams {
  readonly axis: number
  readonly size: number
}

/** The product chain: the axis moved last, multiplied by the averaging matrix (or its transpose), and moved back. */
function adaptiveChain(x: Value, p: AdaptiveParams, adjoint: boolean): Value {
  const len = x.shape[p.axis] ?? 0
  const n = adjoint ? p.size : len
  const o = adjoint ? len : p.size
  const m = new Float64Array(n * o)
  for (let r = 0; r < o; r++) {
    const from = Math.floor((r * n) / o)
    const to = Math.ceil(((r + 1) * n) / o)
    for (let j = from; j < to; j++) m[j * o + r] = 1 / (to - from)
  }
  const matrix = adjoint ? swapaxes(fromStorage(m, [n, o], 'float64'), 0, 1) : fromStorage(m, [n, o], 'float64')
  return moveaxis(matmul(moveaxis(x, p.axis, -1), matrix), -1, p.axis)
}

// A stage of adaptive pooling and its transpose are one primitive in two directions; the cotangent of either is the other.
const adaptiveAvgPrimitive: Primitive<AdaptiveParams & { readonly adjoint: boolean }> = definePrimitive<
  AdaptiveParams & { readonly adjoint: boolean }
>({
  name: 'adaptiveAvg',
  linear: true,
  abstractEval: (xs, p) => {
    const x = arg(xs, 0)
    return [{ shape: x.shape.map((s, a) => (a === p.axis ? p.size : s)), dtype: x.dtype }]
  },
  impl: (xs, p) => {
    const x = arg(xs, 0)
    const fused = x.backend.adaptiveAvg?.(x, p.axis, p.size, p.adjoint)
    return [fused ?? (adaptiveChain(x, p, p.adjoint) as Tensor)]
  },
  jvp: (_xs, ts, p) => {
    const t = arg(ts, 0)
    return [t === null ? null : bind1(adaptiveAvgPrimitive, [t], p)]
  },
  vjp: (gs, xs, p) => {
    const g = arg(gs, 0)
    if (g === null) return [null]
    return [
      bind1(adaptiveAvgPrimitive, [g], { axis: p.axis, size: arg(xs, 0).shape[p.axis] ?? 0, adjoint: !p.adjoint }),
    ]
  },
  batch: (xs, ds, p, n) => {
    const v = moveBatchAxis(arg(xs, 0), arg(ds, 0), 0, n)
    const out = bind1(adaptiveAvgPrimitive, [reshape(v, [n * (v.shape[1] ?? 1), ...v.shape.slice(2)])], p)
    return { outputs: [reshape(out, [n, (out.shape[0] ?? 0) / n, ...out.shape.slice(1)])], dims: [0] }
  },
  describe: (p) => `axis=${p.axis}, size=${p.size}${p.adjoint ? ', adjoint' : ''}`,
})

/**
 * One stage of adaptive average pooling along `axis` of `x` (`[B, C, *S]`, axis 2 or more): window `i` of `size` spans
 * `[floor(i n / size), ceil((i + 1) n / size))` of the `n` entries, and the entries are scaled by `1 / width` and added in order.
 * It equals the product of the axis with the averaging matrix (what the layer was) bit for bit, Infinity and NaN included, in one
 * kernel without the matrix. The result is float64, as that product is (a float32 input is taken as float64).
 *
 * @param x - The input.
 * @param axis - The axis to pool.
 * @param size - The pooled length.
 * @returns The input with the axis `size` long.
 * @internal
 * @example
 * ```ts
 * import { adaptiveAvgStage, tensor, toArray } from 'omai-engine/tensor'
 * toArray(adaptiveAvgStage(tensor([[[1, 2, 3, 4, 5]]]), 2, 2)) // => [[[2, 4]]]
 * ```
 */
export function adaptiveAvgStage(x: Value, axis: number, size: number): Value {
  if (axis < 0 || axis >= x.shape.length || !Number.isInteger(size) || size < 1) {
    throw new OmaiError('value', `adaptiveAvg: axis ${axis} and size ${size} do not fit [${x.shape.join(', ')}]`)
  }
  return bind1(adaptiveAvgPrimitive, [x.dtype === 'float64' ? x : cast(x, 'float64')], { axis, size, adjoint: false })
}

// ---------------------------------------------------------------------------------------------------------------------
