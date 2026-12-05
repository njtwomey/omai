/**
 * The fused normalisation kernels of the CPU backend (see `Backend.normalise` and `Backend.normaliseGrad`): the statistics of
 * each lane in one pass each, then the normalise-and-affine step in one more, and the gradient in two, over float64
 * storage. Every sum runs in storage order from zero and every step is the one the composition of `mean`, `variance`,
 * `sub`, `sqrt`, `div`, `mul` and `add` makes, so the forward value equals that chain bit for bit.
 */

import type { NormLayout, NormSpec, NormWants } from '../backend.ts'
import { allocate } from '../dtype.ts'
import type { Tensor } from '../tensor.ts'

type Rows = Extract<NormLayout, { readonly kind: 'rows' }>
type Channels = Extract<NormLayout, { readonly kind: 'channels' }>

/** The number of entries of the affine parameters of a layout, or `-1` for a layout that does not divide evenly. */
function affineLength(layout: NormLayout): number {
  if (layout.kind === 'channels') return layout.channels
  return layout.chunk > 0 && layout.rps > 0 && layout.n % layout.chunk === 0 && layout.rows % layout.rps === 0
    ? (layout.rps * layout.n) / layout.chunk
    : -1
}

/** The number of elements a layout covers, and 0 for an empty one (which the kernels leave to the composition). */
function laneCount(layout: NormLayout): { readonly size: number; readonly lanes: number } {
  if (layout.kind === 'channels') {
    return { size: layout.groups * layout.outer * layout.channels * layout.inner, lanes: layout.outer * layout.inner }
  }
  return { size: layout.rows * layout.n, lanes: layout.n }
}

/** The float64 storage of an optional operand, or `null` when it is not a float64 tensor of `length` entries. */
function storage(t: Tensor | undefined, length: number): Float64Array | undefined | null {
  if (t === undefined) return undefined
  return t.dtype === 'float64' && t.data.length === length ? (t.data as Float64Array) : null
}

/**
 * The mean and the variance of every row of `n` contiguous elements, as `[mean, variance]` pairs: the sum in order from zero over
 * `n`, then the sum of squares of the centred values over `n`; without `center` the mean is 0 and the second sum is of the values
 * themselves (the mean of the squares). Each row's sums run in the order above whatever else the loop holds: four rows go through
 * one loop so that their independent chains of additions overlap, which makes the sums three to four times faster.
 */
function rowMoments(x: Float64Array, rows: number, n: number, center: boolean): Float64Array {
  const out = allocate('float64', 2 * rows)
  let r = 0
  for (; r + 3 < rows; r += 4) {
    const b0 = r * n
    const b1 = b0 + n
    const b2 = b1 + n
    const b3 = b2 + n
    let m0 = 0
    let m1 = 0
    let m2 = 0
    let m3 = 0
    if (center) {
      let t0 = 0
      let t1 = 0
      let t2 = 0
      let t3 = 0
      for (let j = 0; j < n; j++) {
        t0 += x[b0 + j] as number
        t1 += x[b1 + j] as number
        t2 += x[b2 + j] as number
        t3 += x[b3 + j] as number
      }
      m0 = t0 / n
      m1 = t1 / n
      m2 = t2 / n
      m3 = t3 / n
    }
    let q0 = 0
    let q1 = 0
    let q2 = 0
    let q3 = 0
    if (center) {
      for (let j = 0; j < n; j++) {
        const d0 = (x[b0 + j] as number) - m0
        const d1 = (x[b1 + j] as number) - m1
        const d2 = (x[b2 + j] as number) - m2
        const d3 = (x[b3 + j] as number) - m3
        q0 += d0 * d0
        q1 += d1 * d1
        q2 += d2 * d2
        q3 += d3 * d3
      }
    } else {
      for (let j = 0; j < n; j++) {
        const v0 = x[b0 + j] as number
        const v1 = x[b1 + j] as number
        const v2 = x[b2 + j] as number
        const v3 = x[b3 + j] as number
        q0 += v0 * v0
        q1 += v1 * v1
        q2 += v2 * v2
        q3 += v3 * v3
      }
    }
    out[2 * r] = m0
    out[2 * r + 1] = q0 / n
    out[2 * r + 2] = m1
    out[2 * r + 3] = q1 / n
    out[2 * r + 4] = m2
    out[2 * r + 5] = q2 / n
    out[2 * r + 6] = m3
    out[2 * r + 7] = q3 / n
  }
  for (; r < rows; r++) {
    const base = r * n
    let mean = 0
    let q = 0
    if (center) {
      let t = 0
      for (let j = 0; j < n; j++) t += x[base + j] as number
      mean = t / n
      for (let j = 0; j < n; j++) {
        const d = (x[base + j] as number) - mean
        q += d * d
      }
    } else {
      for (let j = 0; j < n; j++) {
        const v = x[base + j] as number
        q += v * v
      }
    }
    out[2 * r] = mean
    out[2 * r + 1] = q / n
  }
  return out
}

/**
 * The mean of each channel of one group of a `[groups, outer, channels, inner]` tensor from `origin`, and the sum of the squares
 * of the centred values (the variance times the lane size `count`). A channel's sums take its elements in storage order (the
 * outer index, then the inner) from zero; four channels go through one loop so that their chains of additions overlap.
 */
function channelSums(
  x: Float64Array,
  origin: number,
  outer: number,
  channels: number,
  inner: number,
  count: number,
  mean: Float64Array,
  sq: Float64Array,
): void {
  mean.fill(0)
  for (let a = 0; a < outer; a++) {
    const row = origin + a * channels * inner
    let c = 0
    for (; c + 3 < channels; c += 4) {
      const b0 = row + c * inner
      const b1 = b0 + inner
      const b2 = b1 + inner
      const b3 = b2 + inner
      let t0 = mean[c] as number
      let t1 = mean[c + 1] as number
      let t2 = mean[c + 2] as number
      let t3 = mean[c + 3] as number
      for (let s = 0; s < inner; s++) {
        t0 += x[b0 + s] as number
        t1 += x[b1 + s] as number
        t2 += x[b2 + s] as number
        t3 += x[b3 + s] as number
      }
      mean[c] = t0
      mean[c + 1] = t1
      mean[c + 2] = t2
      mean[c + 3] = t3
    }
    for (; c < channels; c++) {
      const base = row + c * inner
      let t = mean[c] as number
      for (let s = 0; s < inner; s++) t += x[base + s] as number
      mean[c] = t
    }
  }
  for (let c = 0; c < channels; c++) mean[c] = (mean[c] as number) / count
  sq.fill(0)
  for (let a = 0; a < outer; a++) {
    const row = origin + a * channels * inner
    let c = 0
    for (; c + 3 < channels; c += 4) {
      const b0 = row + c * inner
      const b1 = b0 + inner
      const b2 = b1 + inner
      const b3 = b2 + inner
      const m0 = mean[c] as number
      const m1 = mean[c + 1] as number
      const m2 = mean[c + 2] as number
      const m3 = mean[c + 3] as number
      let t0 = sq[c] as number
      let t1 = sq[c + 1] as number
      let t2 = sq[c + 2] as number
      let t3 = sq[c + 3] as number
      for (let s = 0; s < inner; s++) {
        const d0 = (x[b0 + s] as number) - m0
        const d1 = (x[b1 + s] as number) - m1
        const d2 = (x[b2 + s] as number) - m2
        const d3 = (x[b3 + s] as number) - m3
        t0 += d0 * d0
        t1 += d1 * d1
        t2 += d2 * d2
        t3 += d3 * d3
      }
      sq[c] = t0
      sq[c + 1] = t1
      sq[c + 2] = t2
      sq[c + 3] = t3
    }
    for (; c < channels; c++) {
      const base = row + c * inner
      const m = mean[c] as number
      let t = sq[c] as number
      for (let s = 0; s < inner; s++) {
        const d = (x[base + s] as number) - m
        t += d * d
      }
      sq[c] = t
    }
  }
}

function forwardRows(
  layout: Rows,
  spec: NormSpec,
  x: Float64Array,
  w: Float64Array | undefined,
  b: Float64Array | undefined,
  out: Float64Array,
  means: Float64Array | undefined,
  variances: Float64Array | undefined,
): void {
  const { rows, n, rps, chunk } = layout
  const { center, eps } = spec
  const blocks = n / chunk
  const moments = rowMoments(x, rows, n, center)
  for (let r = 0; r < rows; r++) {
    const base = r * n
    const mean = moments[2 * r] as number
    const variance = moments[2 * r + 1] as number
    if (means !== undefined) means[r] = mean
    if (variances !== undefined) variances[r] = variance
    const sd = Math.sqrt(variance + eps)
    const first = (r % rps) * blocks
    if (chunk === 1) {
      for (let j = 0; j < n; j++) {
        const v = x[base + j] as number
        let y = center ? (v - mean) / sd : v / sd
        if (w !== undefined) y *= w[first + j] as number
        if (b !== undefined) y += b[first + j] as number
        out[base + j] = y
      }
    } else {
      for (let t = 0; t < blocks; t++) {
        const at = first + t
        const wv = w === undefined ? 1 : (w[at] as number)
        const bv = b === undefined ? 0 : (b[at] as number)
        for (let j = base + t * chunk, end = j + chunk; j < end; j++) {
          const v = x[j] as number
          let y = center ? (v - mean) / sd : v / sd
          if (w !== undefined) y *= wv
          if (b !== undefined) y += bv
          out[j] = y
        }
      }
    }
  }
}

function forwardChannels(
  layout: Channels,
  spec: NormSpec,
  x: Float64Array,
  w: Float64Array | undefined,
  b: Float64Array | undefined,
  out: Float64Array,
  means: Float64Array | undefined,
  variances: Float64Array | undefined,
): void {
  const { groups, outer, channels, inner } = layout
  const count = outer * inner
  const mean = allocate('float64', channels)
  const sum = allocate('float64', channels)
  const sd = allocate('float64', channels)
  for (let k = 0; k < groups; k++) {
    const origin = k * outer * channels * inner
    channelSums(x, origin, outer, channels, inner, count, mean, sum)
    for (let c = 0; c < channels; c++) {
      const variance = (sum[c] as number) / count
      sd[c] = Math.sqrt(variance + spec.eps)
      if (means !== undefined) means[k * channels + c] = mean[c] as number
      if (variances !== undefined) variances[k * channels + c] = variance
    }
    for (let a = 0; a < outer; a++) {
      for (let c = 0; c < channels; c++) {
        const base = origin + (a * channels + c) * inner
        const m = mean[c] as number
        const d = sd[c] as number
        const wv = w === undefined ? 1 : (w[c] as number)
        const bv = b === undefined ? 0 : (b[c] as number)
        for (let j = base, end = base + inner; j < end; j++) {
          let y = ((x[j] as number) - m) / d
          if (w !== undefined) y *= wv
          if (b !== undefined) y += bv
          out[j] = y
        }
      }
    }
  }
}

/**
 * Normalisation by given statistics of a float64 tensor (see `Backend.normaliseFixed`): the storage of the output, or `undefined`
 * where the loop does not apply (another dtype, an empty lane, statistics or parameters of another size, a layout that is not
 * `channels`). `cpu.ts` wraps the storage as a tensor.
 */
export function normaliseFixedData(
  spec: NormSpec,
  x: Tensor,
  mean: Tensor,
  variance: Tensor,
  weight: Tensor | undefined,
  bias: Tensor | undefined,
): Float64Array | undefined {
  const { layout } = spec
  if (layout.kind !== 'channels' || !spec.center) return undefined
  const { groups, outer, channels, inner } = layout
  const { size, lanes } = laneCount(layout)
  if (x.dtype !== 'float64' || size === 0 || lanes === 0 || x.data.length !== size) return undefined
  const m = storage(mean, channels)
  const v = storage(variance, channels)
  const w = storage(weight, channels)
  const b = storage(bias, channels)
  if (m === null || v === null || m === undefined || v === undefined || w === null || b === null) return undefined
  const data = x.data as Float64Array
  const out = allocate('float64', size)
  const sd = allocate('float64', channels)
  for (let c = 0; c < channels; c++) sd[c] = Math.sqrt((v[c] as number) + spec.eps)
  for (let k = 0; k < groups; k++) {
    for (let a = 0; a < outer; a++) {
      for (let c = 0; c < channels; c++) {
        const base = ((k * outer + a) * channels + c) * inner
        const mc = m[c] as number
        const d = sd[c] as number
        const wv = w === undefined ? 1 : (w[c] as number)
        const bv = b === undefined ? 0 : (b[c] as number)
        for (let j = base, end = base + inner; j < end; j++) {
          let y = ((data[j] as number) - mc) / d
          if (w !== undefined) y *= wv
          if (b !== undefined) y += bv
          out[j] = y
        }
      }
    }
  }
  return out
}

/** The storage {@link normaliseData} allocates: the output, and with statistics the mean and variance of each lane. */
export interface NormalisedData {
  readonly y: Float64Array
  readonly mean?: Float64Array
  readonly variance?: Float64Array
  /** The shape of the statistics: `[rows]`, or `[groups, channels]`. */
  readonly statsShape: readonly number[]
}

/**
 * A fused normalisation of a float64 tensor (see `Backend.normalise`): the storage of its outputs, or `undefined` where the
 * loops do not apply: another dtype, an empty lane or a layout that does not match the shapes. `weight` and `bias` are flat
 * vectors of the layout's parameter length. `cpu.ts` wraps the storage as tensors.
 */
export function normaliseData(
  spec: NormSpec,
  x: Tensor,
  weight: Tensor | undefined,
  bias: Tensor | undefined,
  stats: boolean,
): NormalisedData | undefined {
  const { layout } = spec
  const { size, lanes } = laneCount(layout)
  const length = affineLength(layout)
  if (x.dtype !== 'float64' || size === 0 || lanes === 0 || length < 0 || x.data.length !== size) return undefined
  if (layout.kind === 'channels' && !spec.center) return undefined
  const w = storage(weight, length)
  const b = storage(bias, length)
  if (w === null || b === null) return undefined
  const data = x.data as Float64Array
  const out = allocate('float64', size)
  const count = layout.kind === 'rows' ? layout.rows : layout.groups * layout.channels
  const means = stats && spec.center ? allocate('float64', count) : undefined
  const variances = stats && spec.center ? allocate('float64', count) : undefined
  if (layout.kind === 'rows') forwardRows(layout, spec, data, w, b, out, means, variances)
  else forwardChannels(layout, spec, data, w, b, out, means, variances)
  const statsShape = layout.kind === 'rows' ? [layout.rows] : [layout.groups, layout.channels]
  return means === undefined || variances === undefined
    ? { y: out, statsShape }
    : { y: out, mean: means, variance: variances, statsShape }
}

function backwardRows(
  layout: Rows,
  spec: NormSpec,
  x: Float64Array,
  g: Float64Array,
  w: Float64Array | undefined,
  dx: Float64Array | undefined,
  dw: Float64Array | undefined,
  db: Float64Array | undefined,
  single: boolean,
): void {
  const { rows, n, rps, chunk } = layout
  const { center, eps } = spec
  const blocks = n / chunk
  const moments = rowMoments(x, rows, n, center)
  for (let r = 0; r < rows; r++) {
    const base = r * n
    const mean = moments[2 * r] as number
    const sd = Math.sqrt((moments[2 * r + 1] as number) + eps)
    const first = (r % rps) * blocks
    let s1 = 0
    let s2 = 0
    for (let t = 0; t < blocks; t++) {
      const at = first + t
      const wv = w === undefined ? 1 : (w[at] as number)
      for (let u = 0; u < chunk; u++) {
        const j = t * chunk + u
        const gv = g[base + j] as number
        const xv = x[base + j] as number
        const xh = center ? (xv - mean) / sd : xv / sd
        // The normalised value waits in the gradient's own storage until the second pass.
        if (dx !== undefined) dx[base + j] = xh
        const gh = w === undefined ? gv : gv * wv
        s1 += gh
        s2 += gh * xh
        // A parameter with a single term is that term (a -0 stays -0, as when the chain has nothing to sum).
        if (dw !== undefined) dw[at] = single ? gv * xh : (dw[at] as number) + gv * xh
        if (db !== undefined) db[at] = single ? gv : (db[at] as number) + gv
      }
    }
    if (dx === undefined) continue
    const m1 = s1 / n
    const m2 = s2 / n
    for (let t = 0; t < blocks; t++) {
      const wv = w === undefined ? 1 : (w[first + t] as number)
      for (let u = 0; u < chunk; u++) {
        const j = t * chunk + u
        const gv = g[base + j] as number
        const gh = w === undefined ? gv : gv * wv
        const xh = dx[base + j] as number
        dx[base + j] = ((center ? gh - m1 : gh) - xh * m2) / sd
      }
    }
  }
}

function backwardChannels(
  layout: Channels,
  spec: NormSpec,
  x: Float64Array,
  g: Float64Array,
  w: Float64Array | undefined,
  dx: Float64Array | undefined,
  dw: Float64Array | undefined,
  db: Float64Array | undefined,
  single: boolean,
): void {
  const { groups, outer, channels, inner } = layout
  const count = outer * inner
  const mean = allocate('float64', channels)
  const sum = allocate('float64', channels)
  const sd = allocate('float64', channels)
  const s1 = allocate('float64', channels)
  const s2 = allocate('float64', channels)
  for (let k = 0; k < groups; k++) {
    const origin = k * outer * channels * inner
    channelSums(x, origin, outer, channels, inner, count, mean, sum)
    for (let c = 0; c < channels; c++) sd[c] = Math.sqrt((sum[c] as number) / count + spec.eps)
    s1.fill(0)
    s2.fill(0)
    for (let a = 0; a < outer; a++) {
      for (let c = 0; c < channels; c++) {
        const base = origin + (a * channels + c) * inner
        const m = mean[c] as number
        const d = sd[c] as number
        const wv = w === undefined ? 1 : (w[c] as number)
        let t1 = s1[c] as number
        let t2 = s2[c] as number
        let tw = dw === undefined ? 0 : (dw[c] as number)
        let tb = db === undefined ? 0 : (db[c] as number)
        for (let j = base, end = base + inner; j < end; j++) {
          const gv = g[j] as number
          const xh = ((x[j] as number) - m) / d
          if (dx !== undefined) dx[j] = xh
          const gh = w === undefined ? gv : gv * wv
          t1 += gh
          t2 += gh * xh
          tw = single ? gv * xh : tw + gv * xh
          tb = single ? gv : tb + gv
        }
        s1[c] = t1
        s2[c] = t2
        if (dw !== undefined) dw[c] = tw
        if (db !== undefined) db[c] = tb
      }
    }
    if (dx === undefined) continue
    for (let a = 0; a < outer; a++) {
      for (let c = 0; c < channels; c++) {
        const base = origin + (a * channels + c) * inner
        const m1 = (s1[c] as number) / count
        const m2 = (s2[c] as number) / count
        const d = sd[c] as number
        const wv = w === undefined ? 1 : (w[c] as number)
        for (let j = base, end = base + inner; j < end; j++) {
          const gv = g[j] as number
          const gh = w === undefined ? gv : gv * wv
          dx[j] = (gh - m1 - (dx[j] as number) * m2) / d
        }
      }
    }
  }
}

/** The storage {@link normaliseGradData} allocates, and the length of the affine parameters (that of `dweight` and `dbias`). */
export interface NormalisedGradData {
  readonly dx?: Float64Array
  readonly dweight?: Float64Array
  readonly dbias?: Float64Array
  readonly length: number
}

/**
 * The gradient of a fused normalisation (see `Backend.normaliseGrad`) of float64 tensors: the storage of the gradients it
 * `wants`, or `undefined` where the loops do not apply (as {@link normaliseData}). The gradients of `weight` and `bias` are flat
 * vectors of the parameter length. `cpu.ts` wraps the storage as tensors.
 */
export function normaliseGradData(
  spec: NormSpec,
  x: Tensor,
  g: Tensor,
  weight: Tensor | undefined,
  wants: NormWants,
): NormalisedGradData | undefined {
  const { layout } = spec
  const { size, lanes } = laneCount(layout)
  const length = affineLength(layout)
  if (x.dtype !== 'float64' || g.dtype !== 'float64' || size === 0 || lanes === 0 || length < 0) return undefined
  if (x.data.length !== size || g.data.length !== size) return undefined
  if (layout.kind === 'channels' && !spec.center) return undefined
  const w = storage(weight, length)
  if (w === null) return undefined
  const dx = wants.x ? allocate('float64', size) : undefined
  const dw = wants.weight ? allocate('float64', length) : undefined
  const db = wants.bias ? allocate('float64', length) : undefined
  const data = x.data as Float64Array
  const cot = g.data as Float64Array
  const single = size === length
  if (layout.kind === 'rows') backwardRows(layout, spec, data, cot, w, dx, dw, db, single)
  else backwardChannels(layout, spec, data, cot, w, dx, dw, db, single)
  return {
    ...(dx === undefined ? {} : { dx }),
    ...(dw === undefined ? {} : { dweight: dw }),
    ...(db === undefined ? {} : { dbias: db }),
    length,
  }
}
