import { OmaiError } from '../../base/index.ts'
import { cpu } from '../cpu.ts'
import type { DType, Storage } from '../dtype.ts'
import { checkShape, formatShape, type Shape, shapesEqual, sizeOf, stridesOf } from '../shape.ts'
import type { Tensor } from '../tensor.ts'

/** Wrap storage as a CPU tensor, checking the size. */
export function wrap<D extends DType>(dtype: D, shape: Shape, data: Storage<D>): Tensor<D> {
  checkShape(shape)
  if (data.length !== sizeOf(shape)) {
    throw new OmaiError('shape', `data of length ${data.length} does not fill shape ${formatShape(shape)}`, {
      shape,
      length: data.length,
    })
  }
  return { kind: 'tensor', dtype, shape: [...shape], data, backend: cpu }
}

/** For each flat index of `outShape`, the flat index of the broadcast source element of `inShape`. */
export function broadcastIndex(outShape: Shape, inShape: Shape): Int32Array {
  const size = sizeOf(outShape)
  const map = new Int32Array(size)
  if (shapesEqual(outShape, inShape)) {
    for (let i = 0; i < size; i++) map[i] = i
    return map
  }
  if (sizeOf(inShape) === 1 || size === 0) return map
  const rank = outShape.length
  const inStrides = stridesOf(inShape)
  const strides = new Array<number>(rank).fill(0)
  for (let axis = 0; axis < inShape.length; axis++) {
    const outAxis = rank - inShape.length + axis
    strides[outAxis] = (inShape[axis] ?? 1) === 1 ? 0 : (inStrides[axis] ?? 0)
  }
  const { extents, steps } = mergeAxes(outShape, strides)
  const last = extents.length - 1
  const n = extents[last] ?? 1
  const step = steps[last] ?? 0
  const counter = new Array<number>(Math.max(last, 0)).fill(0)
  let offset = 0
  for (let i = 0; i < size; ) {
    for (let k = 0, o = offset; k < n; k++, o += step) map[i++] = o
    offset += nextRow(counter, extents, steps)
  }
  return map
}

// The axes of a strided walk with the ones that can be merged merged: an axis of extent 1 is dropped, and an axis joins the
// one before it when the walk steps over the pair as one run (the stride of the outer axis is the extent times the stride of
// the inner one). A slice of whole rows becomes one run, a transpose of a matrix keeps its two axes.
export function mergeAxes(
  shape: Shape,
  strides: readonly number[],
): { readonly extents: number[]; readonly steps: number[] } {
  const extents: number[] = []
  const steps: number[] = []
  for (let a = 0; a < shape.length; a++) {
    const n = shape[a] ?? 1
    const s = strides[a] ?? 0
    if (n === 1) continue
    const last = extents.length - 1
    if (last >= 0 && steps[last] === s * n) {
      extents[last] = (extents[last] as number) * n
      steps[last] = s
    } else {
      extents.push(n)
      steps.push(s)
    }
  }
  return { extents, steps }
}

// Advance the counter of the outer axes (all but the last of `extents`) by one row; returns how far the offset moves.
export function nextRow(counter: number[], extents: readonly number[], steps: readonly number[]): number {
  let delta = 0
  for (let axis = counter.length - 1; axis >= 0; axis--) {
    const c = (counter[axis] as number) + 1
    const s = steps[axis] as number
    if (c < (extents[axis] as number)) {
      counter[axis] = c
      return delta + s
    }
    delta -= s * (c - 1)
    counter[axis] = 0
  }
  return delta
}

// A run of adjacent elements at least this long is copied with `set` (one view and a memory copy, about 40 ns) rather than
// element by element (about 1 ns each).
const RUN = 48

/**
 * Copy the elements of `src` at the offsets `base + sum(index[a] * strides[a])` of the multi-indices of `shape`, in
 * row-major order, into `out` from 0: a transpose or a slice. A loop over rows with the copy inlined (no call per element):
 * axes are merged where the walk allows, the last axis is a plain loop, and long runs of adjacent elements are one `set`.
 * An offset outside `src` reads 0, as an element read with `?? 0` does.
 */
export function gatherStrided<D extends DType>(
  out: Storage<D>,
  src: Storage<D>,
  shape: Shape,
  strides: readonly number[],
  base = 0,
): void {
  const size = sizeOf(shape)
  if (size === 0) return
  const { extents, steps } = mergeAxes(shape, strides)
  const last = extents.length - 1
  const n = extents[last] ?? 1
  const step = steps[last] ?? 0
  if (last === 1 && steps[0] === 1 && step > 1 && size >= TILED) {
    gatherTiles(out, src, extents[0] as number, n, step, base)
    return
  }
  const counter = new Array<number>(Math.max(last, 0)).fill(0)
  let offset = base
  for (let i = 0; i < size; i += n) {
    if (step === 1 && n >= RUN && offset >= 0 && offset + n <= src.length) out.set(src.subarray(offset, offset + n), i)
    else for (let k = 0, o = offset; k < n; k++, o += step) out[i + k] = src[o] ?? 0
    offset += nextRow(counter, extents, steps)
  }
}

// A transpose of a matrix with at least this many elements is copied in tiles: a row of the output reads a column of the
// source, a line of memory per element, and once the matrix outgrows the cache every line is fetched again for each of
// its eight elements (1024 x 1024: 2.5 ms plain, 1.6 ms in tiles; 2048 x 2048: 21 ms, 8 ms; 500 x 500 is the same).
const TILED = 1 << 18

// The transpose-like gather `out[i * n + k] = src[base + i + k * step]` (`rows` x `n`, the source read down columns of
// stride `step`) in tiles of 32 x 32, so the lines of a tile are used by all their elements while they are in cache.
function gatherTiles<D extends DType>(
  out: Storage<D>,
  src: Storage<D>,
  rows: number,
  n: number,
  step: number,
  base: number,
): void {
  const tile = 32
  for (let r0 = 0; r0 < rows; r0 += tile) {
    const r1 = Math.min(r0 + tile, rows)
    for (let k0 = 0; k0 < n; k0 += tile) {
      const k1 = Math.min(k0 + tile, n)
      for (let r = r0; r < r1; r++)
        for (let k = k0, o = r * n + k0, p = base + r + k0 * step; k < k1; k++, o++, p += step) out[o] = src[p] ?? 0
    }
  }
}

/**
 * The reverse of {@link gatherStrided}: element `i` of `src` (row-major over `shape`) goes to `out` at its strided offset, a
 * pad or the vjp of a slice. With `accumulate` it is added to what is there (`out[o] + src[i]`: into a zeroed buffer a -0
 * becomes +0, as it always did); without, it is copied, long runs with one `set`. An offset outside `out` is skipped.
 */
export function scatterStrided<D extends DType>(
  out: Storage<D>,
  src: Storage<D>,
  shape: Shape,
  strides: readonly number[],
  base: number,
  accumulate: boolean,
): void {
  const size = sizeOf(shape)
  if (size === 0) return
  const { extents, steps } = mergeAxes(shape, strides)
  const last = extents.length - 1
  const n = extents[last] ?? 1
  const step = steps[last] ?? 0
  const counter = new Array<number>(Math.max(last, 0)).fill(0)
  let offset = base
  for (let i = 0; i < size; i += n) {
    if (accumulate) for (let k = 0, o = offset; k < n; k++, o += step) out[o] = (out[o] ?? 0) + (src[i + k] ?? 0)
    else if (step === 1 && n >= RUN && offset >= 0 && offset + n <= out.length) out.set(src.subarray(i, i + n), offset)
    else for (let k = 0, o = offset; k < n; k++, o += step) out[o] = src[i + k] ?? 0
    offset += nextRow(counter, extents, steps)
  }
}

/**
 * Visit every multi-index of `shape` in row-major order, tracking an offset that advances by `strides` per axis.
 * `visit(i, offset)` receives the flat output index and the strided offset. A call per element: no kernel uses it any more
 * (they walk rows with {@link mergeAxes} and {@link nextRow}); it stays as the reference the tests compare the kernels with.
 */
export function walkStrided(
  shape: Shape,
  strides: readonly number[],
  visit: (i: number, offset: number) => void,
  base = 0,
): void {
  const rank = shape.length
  if (rank === 0) {
    visit(0, base)
    return
  }
  const last = rank - 1
  const n = shape[last] ?? 1
  const step = strides[last] ?? 0
  const rows = n === 0 ? 0 : sizeOf(shape) / n
  const counter = new Array<number>(last).fill(0)
  let offset = base
  let i = 0
  // The last axis is a plain loop; the counter only advances once per row.
  for (let row = 0; row < rows; row++) {
    for (let k = 0; k < n; k++) visit(i++, offset + k * step)
    for (let axis = last - 1; axis >= 0; axis--) {
      counter[axis] = (counter[axis] ?? 0) + 1
      offset += strides[axis] ?? 0
      if ((counter[axis] ?? 0) < (shape[axis] ?? 1)) break
      offset -= (strides[axis] ?? 0) * (counter[axis] ?? 0)
      counter[axis] = 0
    }
  }
}

/** Split a shape around an axis into outer, axis and inner extents (flat index = (o * n + i) * inner + k). */
export function lanes(
  shape: Shape,
  axis: number,
): { readonly outer: number; readonly n: number; readonly inner: number } {
  return { outer: sizeOf(shape.slice(0, axis)), n: shape[axis] ?? 1, inner: sizeOf(shape.slice(axis + 1)) }
}

export function assertSameDtype(a: Tensor, b: Tensor, op: string): void {
  if (a.dtype !== b.dtype) {
    throw new OmaiError('dtype', `${op}: dtypes ${a.dtype} and ${b.dtype} differ`, { a: a.dtype, b: b.dtype })
  }
}
