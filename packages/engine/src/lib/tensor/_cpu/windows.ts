/**
 * The window kernels of the CPU backend (see `Backend.window` and `Backend.adaptiveAvg`): convolution and pooling over the spatial
 * axes of a float64 `[B, C, *S]` array, reading the windows in place from the strides of the array instead of through a table of
 * indices or a copy of every window. The loops run over the kernel offsets, then the windows, with the last axis innermost
 * (a contiguous run for a stride of one), and every sum is taken in the order of the gather, product and scatter chain the kernels
 * replace (a window's elements in row-major order from zero; where windows overlap, the offsets of the kernel first and then the
 * windows), so each result equals that chain bit for bit.
 */

import { pairwiseSumRange } from '../../base/index.ts'
import type { WindowKernel, WindowSpec } from '../backend.ts'
import { allocate } from '../dtype.ts'
import { sizeOf } from '../shape.ts'
import type { Tensor } from '../tensor.ts'

/** The storage a kernel makes and the shape it has: `cpu.ts` wraps it as a tensor (these files do not import the backend). */
export interface Windowed {
  readonly shape: readonly number[]
  readonly data: Float64Array
}

/**
 * The loop tables of one window geometry over a padded spatial size. The offsets of the first `d - 1` axes are tabulated, in
 * row-major order (`kRest` for the kernel's offsets, `oRest` for where the windows start), and the last axis, whose input stride is
 * one, is a loop of its own.
 */
interface Grid {
  /** Elements of one `[*S]` plane. */
  readonly plane: number
  /** Elements of a window and number of windows. */
  readonly nk: number
  readonly nl: number
  readonly kLast: number
  readonly oLast: number
  readonly sLast: number
  readonly dLast: number
  readonly kRest: Int32Array
  readonly oRest: Int32Array
  /** The input offset of every element of a window (`nk` entries, row-major). */
  readonly koff: Int32Array
  /** The size of the output along every axis. */
  readonly out: readonly number[]
  /** Whether no element belongs to two windows (so the order of the windows does not matter to a scatter). */
  readonly disjoint: boolean
}

/** The sums `index_i step_i` over every row-major combination of the indices of `extents`. */
function offsets(extents: readonly number[], steps: readonly number[]): Int32Array {
  let current = new Int32Array(1)
  for (let i = 0; i < extents.length; i++) {
    const e = extents[i] as number
    const s = steps[i] as number
    const next = new Int32Array(current.length * e)
    for (let t = 0; t < current.length; t++)
      for (let j = 0; j < e; j++) next[t * e + j] = (current[t] as number) + j * s
    current = next
  }
  return current
}

/** The loop tables for windows over an array of spatial size `size`, which holds at least one window along every axis. */
function grid(size: readonly number[], spec: WindowSpec): Grid {
  const { kernel, stride, dilation } = spec
  const d = size.length
  const strides = size.map((_, i) => sizeOf(size.slice(i + 1)))
  const out = size.map(
    (n, i) => Math.floor((n - (dilation[i] as number) * ((kernel[i] as number) - 1) - 1) / (stride[i] as number)) + 1,
  )
  const rest = d - 1
  const kRest = offsets(
    kernel.slice(0, rest),
    dilation.slice(0, rest).map((v, i) => v * (strides[i] as number)),
  )
  const oRest = offsets(
    out.slice(0, rest),
    stride.slice(0, rest).map((v, i) => v * (strides[i] as number)),
  )
  const kLast = kernel[rest] as number
  const dLast = dilation[rest] as number
  const koff = new Int32Array(kRest.length * kLast)
  for (let ar = 0; ar < kRest.length; ar++)
    for (let kl = 0; kl < kLast; kl++) koff[ar * kLast + kl] = (kRest[ar] as number) + kl * dLast
  let disjoint = true
  for (let i = 0; i < d; i++) {
    const span = (dilation[i] as number) * ((kernel[i] as number) - 1) + 1
    if ((out[i] as number) > 1 && (stride[i] as number) < span) disjoint = false
  }
  return {
    plane: sizeOf(size),
    nk: sizeOf(kernel),
    nl: sizeOf(out),
    kLast,
    oLast: out[rest] as number,
    sLast: stride[rest] as number,
    dLast,
    kRest,
    oRest,
    koff,
    out,
    disjoint,
  }
}

/** The elements of every window of every channel: `[B, C, *S]` to `[B, C nk, L]`. */
function patches(x: Tensor, spec: WindowSpec): Windowed {
  const [b = 0, c = 0, ...size] = x.shape
  const g = grid(size, spec)
  const src = x.data as Float64Array
  const out = allocate('float64', b * c * g.nk * g.nl)
  const { kRest, oRest, kLast, dLast, oLast, sLast } = g
  let dst = 0
  for (let bc = 0; bc < b * c; bc++) {
    const base = bc * g.plane
    for (let ar = 0; ar < kRest.length; ar++) {
      for (let kl = 0; kl < kLast; kl++) {
        const kb = base + (kRest[ar] as number) + kl * dLast
        for (let r = 0; r < oRest.length; r++) {
          const sb = kb + (oRest[r] as number)
          if (sLast === 1) for (let j = 0; j < oLast; j++) out[dst++] = src[sb + j] as number
          else for (let j = 0, s = sb; j < oLast; j++, s += sLast) out[dst++] = src[s] as number
        }
      }
    }
  }
  return { shape: [b, c * g.nk, g.nl], data: out }
}

/** The adjoint of {@link patches}: `[B, C nk, L]` to `[B, C, *size]`, adding the elements that several windows hold. */
function unpatches(cols: Tensor, spec: WindowSpec): Windowed {
  const size = spec.size as readonly number[]
  const g = grid(size, spec)
  const [b = 0, ck = 0] = cols.shape
  const c = ck / g.nk
  const src = cols.data as Float64Array
  const out = allocate('float64', b * c * g.plane)
  const { kRest, oRest, kLast, dLast, oLast, sLast } = g
  let at = 0
  for (let bc = 0; bc < b * c; bc++) {
    const base = bc * g.plane
    for (let ar = 0; ar < kRest.length; ar++) {
      for (let kl = 0; kl < kLast; kl++) {
        const kb = base + (kRest[ar] as number) + kl * dLast
        for (let r = 0; r < oRest.length; r++) {
          const sb = kb + (oRest[r] as number)
          if (sLast === 1) for (let j = 0; j < oLast; j++) out[sb + j] = (out[sb + j] as number) + (src[at++] as number)
          else for (let j = 0, s = sb; j < oLast; j++, s += sLast) out[s] = (out[s] as number) + (src[at++] as number)
        }
      }
    }
  }
  return { shape: [b, c, ...size], data: out }
}

/**
 * The depthwise convolution of `x` `[B, C, *S]` with `w` `[C m, 1, *kernel]`: output channel `c m + j` is channel `c` of the input
 * with filter `c m + j`. Each output is the sum from zero over the kernel's offsets in order of the filter's weight times the
 * element, built up one offset at a time over a whole run of outputs.
 */
function depthwise(x: Tensor, w: Tensor, spec: WindowSpec): Windowed {
  const [b = 0, c = 0, ...size] = x.shape
  const g = grid(size, spec)
  const m = (w.shape[0] ?? 0) / c
  const src = x.data as Float64Array
  const wd = w.data as Float64Array
  const out = allocate('float64', b * c * m * g.nl)
  const { kRest, oRest, kLast, dLast, oLast, sLast, nk, nl } = g
  for (let bc = 0; bc < b * c; bc++) {
    const xb = bc * g.plane
    for (let j = 0; j < m; j++) {
      const filter = ((bc % c) * m + j) * nk
      const ob = (bc * m + j) * nl
      for (let ar = 0; ar < kRest.length; ar++) {
        for (let kl = 0; kl < kLast; kl++) {
          const wa = wd[filter + ar * kLast + kl] as number
          const kb = xb + (kRest[ar] as number) + kl * dLast
          let dst = ob
          for (let r = 0; r < oRest.length; r++) {
            const sb = kb + (oRest[r] as number)
            if (sLast === 1)
              for (let q = 0; q < oLast; q++) out[dst + q] = (out[dst + q] as number) + wa * (src[sb + q] as number)
            else
              for (let q = 0, s = sb; q < oLast; q++, s += sLast)
                out[dst + q] = (out[dst + q] as number) + wa * (src[s] as number)
            dst += oLast
          }
        }
      }
    }
  }
  return { shape: [b, c * m, ...g.out], data: out }
}

/** The adjoint of {@link depthwise} in `x`: `g` `[B, C m, *O]` and `w` to `[B, C, *size]`. */
function depthwiseInput(gr: Tensor, w: Tensor, spec: WindowSpec): Windowed {
  const size = spec.size as readonly number[]
  const c = spec.channels as number
  const g = grid(size, spec)
  const [b = 0, cm = 0] = gr.shape
  const m = cm / c
  const src = gr.data as Float64Array
  const wd = w.data as Float64Array
  const out = allocate('float64', b * c * g.plane)
  const { kRest, oRest, kLast, dLast, oLast, sLast, nk, nl } = g
  for (let bc = 0; bc < b * c; bc++) {
    const base = bc * g.plane
    const filters = (bc % c) * m
    const gb = bc * m * nl
    for (let ar = 0; ar < kRest.length; ar++) {
      for (let kl = 0; kl < kLast; kl++) {
        const a = ar * kLast + kl
        const kb = base + (kRest[ar] as number) + kl * dLast
        for (let r = 0; r < oRest.length; r++) {
          const sb = kb + (oRest[r] as number)
          const at = gb + r * oLast
          if (m === 1) {
            const wa = wd[filters * nk + a] as number
            for (let q = 0, s = sb; q < oLast; q++, s += sLast)
              out[s] = (out[s] as number) + wa * (src[at + q] as number)
          } else {
            for (let q = 0, s = sb; q < oLast; q++, s += sLast) {
              let acc = 0
              for (let j = 0; j < m; j++)
                acc += (wd[(filters + j) * nk + a] as number) * (src[at + j * nl + q] as number)
              out[s] = (out[s] as number) + acc
            }
          }
        }
      }
    }
  }
  return { shape: [b, c, ...size], data: out }
}

/**
 * The adjoint of {@link depthwise} in `w`: `g` `[B, C m, *O]` and `x` `[B, C, *S]` to `[C m, 1, *kernel]`. Entry (filter, offset) is the
 * sum over the examples, from zero, of the sum over the windows, from zero, of the cotangent times the element (the sum over the
 * examples is skipped for one example, as `sumToShape` skips it); four offsets share one pass over the windows.
 */
function depthwiseWeight(gr: Tensor, x: Tensor, spec: WindowSpec): Windowed {
  const [b = 0, c = 0, ...size] = x.shape
  const g = grid(size, spec)
  const cm = gr.shape[1] ?? 0
  const m = cm / c
  const src = x.data as Float64Array
  const gd = gr.data as Float64Array
  const { oRest, oLast, sLast, nk, nl, koff } = g
  const out = allocate('float64', cm * nk)
  for (let ch = 0; ch < c; ch++) {
    for (let j = 0; j < m; j++) {
      const o = ch * m + j
      let a = 0
      for (; a + 3 < nk; a += 4) {
        const k0 = koff[a] as number
        const k1 = koff[a + 1] as number
        const k2 = koff[a + 2] as number
        const k3 = koff[a + 3] as number
        let s0 = 0
        let s1 = 0
        let s2 = 0
        let s3 = 0
        for (let e = 0; e < b; e++) {
          const xb = (e * c + ch) * g.plane
          const gb = (e * cm + o) * nl
          let t0 = 0
          let t1 = 0
          let t2 = 0
          let t3 = 0
          for (let r = 0; r < oRest.length; r++) {
            const at = gb + r * oLast
            for (let q = 0, p = xb + (oRest[r] as number); q < oLast; q++, p += sLast) {
              const gv = gd[at + q] as number
              t0 += gv * (src[p + k0] as number)
              t1 += gv * (src[p + k1] as number)
              t2 += gv * (src[p + k2] as number)
              t3 += gv * (src[p + k3] as number)
            }
          }
          if (b === 1) {
            s0 = t0
            s1 = t1
            s2 = t2
            s3 = t3
          } else {
            s0 += t0
            s1 += t1
            s2 += t2
            s3 += t3
          }
        }
        out[o * nk + a] = s0
        out[o * nk + a + 1] = s1
        out[o * nk + a + 2] = s2
        out[o * nk + a + 3] = s3
      }
      for (; a < nk; a++) {
        const k0 = koff[a] as number
        let s0 = 0
        for (let e = 0; e < b; e++) {
          const xb = (e * c + ch) * g.plane
          const gb = (e * cm + o) * nl
          let t0 = 0
          for (let r = 0; r < oRest.length; r++) {
            const at = gb + r * oLast
            for (let q = 0, p = xb + (oRest[r] as number); q < oLast; q++, p += sLast) {
              t0 += (gd[at + q] as number) * (src[p + k0] as number)
            }
          }
          s0 = b === 1 ? t0 : s0 + t0
        }
        out[o * nk + a] = s0
      }
    }
  }
  return { shape: [cm, 1, ...spec.kernel], data: out }
}

/** The maximum of every window (`Math.max`: NaN wins, +0 beats -0), `[B, C, *S]` to `[B, C, *O]`. */
function maxPool(x: Tensor, spec: WindowSpec): Windowed {
  const [b = 0, c = 0, ...size] = x.shape
  const g = grid(size, spec)
  const src = x.data as Float64Array
  const out = allocate('float64', b * c * g.nl)
  const { oRest, oLast, sLast, nk, koff } = g
  let dst = 0
  for (let bc = 0; bc < b * c; bc++) {
    const base = bc * g.plane
    for (let r = 0; r < oRest.length; r++) {
      for (let q = 0, s = base + (oRest[r] as number); q < oLast; q++, s += sLast) {
        let top = Number.NEGATIVE_INFINITY
        for (let a = 0; a < nk; a++) top = Math.max(top, src[s + (koff[a] as number)] as number)
        out[dst++] = top
      }
    }
  }
  return { shape: [b, c, ...g.out], data: out }
}

/** How many elements of the window at `s` equal `top`. */
function tiesOf(src: Float64Array, s: number, koff: Int32Array, top: number): number {
  let count = 0
  for (let a = 0; a < koff.length; a++) if (src[s + (koff[a] as number)] === top) count++
  return count
}

/**
 * The cotangent `gr` of the window maxima `y` taken back to the shape of `x`: the `gr` of a window times `1 / ties` added to every
 * element equal to the maximum. A window that holds a NaN (its maximum is NaN, equal to nothing) or a `gr` that is not finite also
 * gives NaN to the elements that are not the maximum (`gr * 0`, or `gr * NaN`), as the product with the mask did.
 */
function maxPoolGrad(gr: Tensor, x: Tensor, y: Tensor, spec: WindowSpec): Windowed {
  const [b = 0, c = 0, ...size] = x.shape
  const g = grid(size, spec)
  const src = x.data as Float64Array
  const top = y.data as Float64Array
  const cot = gr.data as Float64Array
  const out = allocate('float64', b * c * g.plane)
  const { kRest, oRest, kLast, dLast, oLast, sLast, nk, nl, koff } = g
  if (g.disjoint) {
    for (let bc = 0; bc < b * c; bc++) {
      const base = bc * g.plane
      let o = bc * nl
      for (let r = 0; r < oRest.length; r++) {
        for (let q = 0, s = base + (oRest[r] as number); q < oLast; q++, s += sLast, o++) {
          const m = top[o] as number
          const gv = cot[o] as number
          if (Number.isNaN(m)) {
            for (let a = 0; a < nk; a++) out[s + (koff[a] as number)] = Number.NaN
            continue
          }
          const count = tiesOf(src, s, koff, m)
          const v = gv * (1 / count)
          if (gv - gv === 0) {
            for (let a = 0; a < nk; a++) {
              const p = s + (koff[a] as number)
              if (src[p] === m) out[p] = (out[p] as number) + v
            }
          } else {
            for (let a = 0; a < nk; a++) {
              const p = s + (koff[a] as number)
              out[p] = src[p] === m ? (out[p] as number) + v : Number.NaN
            }
          }
        }
      }
    }
    return { shape: x.shape, data: out }
  }
  // Overlapping windows: an element takes the shares of its windows in the order of the kernel's offsets, then of the windows.
  const coef = allocate('float64', nl)
  const odd = new Uint8Array(nl)
  for (let bc = 0; bc < b * c; bc++) {
    const base = bc * g.plane
    const ob = bc * nl
    for (let r = 0; r < oRest.length; r++) {
      for (let q = 0, s = base + (oRest[r] as number); q < oLast; q++, s += sLast) {
        const o = r * oLast + q
        const m = top[ob + o] as number
        const gv = cot[ob + o] as number
        if (Number.isNaN(m)) {
          coef[o] = Number.NaN
          odd[o] = 1
        } else {
          coef[o] = gv * (1 / tiesOf(src, s, koff, m))
          odd[o] = gv - gv === 0 ? 0 : 1
        }
      }
    }
    for (let ar = 0; ar < kRest.length; ar++) {
      for (let kl = 0; kl < kLast; kl++) {
        const kb = base + (kRest[ar] as number) + kl * dLast
        for (let r = 0; r < oRest.length; r++) {
          for (let q = 0, p = kb + (oRest[r] as number); q < oLast; q++, p += sLast) {
            const o = r * oLast + q
            if (src[p] === top[ob + o]) out[p] = (out[p] as number) + (coef[o] as number)
            else if (odd[o] === 1) out[p] = Number.NaN
          }
        }
      }
    }
  }
  return { shape: x.shape, data: out }
}

/** The adjoint of {@link maxPoolGrad} in `gr`: the sum, from zero, over a window of the tangent `t` times the share of each element. */
function maxPoolShare(t: Tensor, x: Tensor, y: Tensor, spec: WindowSpec): Windowed {
  const [b = 0, c = 0, ...size] = x.shape
  const g = grid(size, spec)
  const src = x.data as Float64Array
  const top = y.data as Float64Array
  const tan = t.data as Float64Array
  const out = allocate('float64', b * c * g.nl)
  const { oRest, oLast, sLast, nk, koff } = g
  const scratch = windowScratch(g)
  let o = 0
  for (let bc = 0; bc < b * c; bc++) {
    const base = bc * g.plane
    for (let r = 0; r < oRest.length; r++) {
      for (let q = 0, s = base + (oRest[r] as number); q < oLast; q++, s += sLast, o++) {
        const m = top[o] as number
        if (Number.isNaN(m)) {
          out[o] = Number.NaN
          continue
        }
        const share = 1 / tiesOf(src, s, koff, m)
        out[o] = windowSum(nk, scratch, (a) => {
          const p = s + (koff[a] as number)
          const v = tan[p] as number
          return src[p] === m ? v * share : v * 0
        })
      }
    }
  }
  return { shape: y.shape, data: out }
}

/**
 * The scratch buffer of {@link windowSum}: `nk` entries when the sum over the window axis of the chain (`[B, C, nk, L]`, summed over
 * the third axis) is pairwise, which is when the axis is contiguous (one window per channel, `L` = 1) and holds at least eight
 * terms; empty otherwise.
 */
function windowScratch(g: Grid): Float64Array {
  return allocate('float64', g.nl === 1 && g.nk >= 8 ? g.nk : 0)
}

/**
 * The sum of the window terms `term(a)`, from zero, in the order the tensor `sum` over the window axis of the chain takes: numpy's
 * pairwise order when `scratch` holds the terms (see {@link windowScratch}), a plain pass otherwise (a strided axis, or fewer than
 * eight terms).
 */
function windowSum(nk: number, scratch: Float64Array, term: (a: number) => number): number {
  if (scratch.length === 0) {
    let acc = 0
    for (let a = 0; a < nk; a++) acc += term(a)
    return acc
  }
  for (let a = 0; a < nk; a++) scratch[a] = term(a)
  return pairwiseSumRange(scratch, 0, nk)
}

/** The divisor of the window numbered `o`: the one number, or its entry of the divisors. */
const divisorAt = (divisor: number | Float64Array, o: number): number =>
  typeof divisor === 'number' ? divisor : (divisor[o] as number)

/** The divisors of a spec as a number or the storage of the tensor. */
const divisorsOf = (spec: WindowSpec): number | Float64Array => {
  const divisor = spec.divisor as number | Tensor
  return typeof divisor === 'number' ? divisor : (divisor.data as Float64Array)
}

/** The sum of every window, from zero (in the order of the chain's `sum`, see {@link windowSum}), divided by its divisor. */
function avgPool(x: Tensor, spec: WindowSpec): Windowed {
  const [b = 0, c = 0, ...size] = x.shape
  const g = grid(size, spec)
  const src = x.data as Float64Array
  const divisor = divisorsOf(spec)
  const out = allocate('float64', b * c * g.nl)
  const { oRest, oLast, sLast, nk, nl, koff } = g
  const scratch = windowScratch(g)
  let dst = 0
  for (let bc = 0; bc < b * c; bc++) {
    const base = bc * g.plane
    for (let r = 0; r < oRest.length; r++) {
      for (let q = 0, s = base + (oRest[r] as number); q < oLast; q++, s += sLast) {
        const acc = windowSum(nk, scratch, (a) => src[s + (koff[a] as number)] as number)
        out[dst] = acc / divisorAt(divisor, dst % nl)
        dst++
      }
    }
  }
  return { shape: [b, c, ...g.out], data: out }
}

/** The adjoint of {@link avgPool}: each element of a window gets the window's cotangent divided by its divisor. */
function avgPoolAdjoint(gr: Tensor, spec: WindowSpec): Windowed {
  const size = spec.size as readonly number[]
  const g = grid(size, spec)
  const b = gr.shape[0] ?? 0
  const c = gr.shape[1] ?? 0
  const cot = gr.data as Float64Array
  const divisor = divisorsOf(spec)
  const out = allocate('float64', b * c * g.plane)
  const { kRest, oRest, kLast, dLast, oLast, sLast, nk, nl, koff } = g
  if (g.disjoint) {
    for (let bc = 0; bc < b * c; bc++) {
      const base = bc * g.plane
      let o = bc * nl
      for (let r = 0; r < oRest.length; r++) {
        for (let q = 0, s = base + (oRest[r] as number); q < oLast; q++, s += sLast, o++) {
          const v = (cot[o] as number) / divisorAt(divisor, o % nl)
          for (let a = 0; a < nk; a++) {
            const p = s + (koff[a] as number)
            out[p] = (out[p] as number) + v
          }
        }
      }
    }
    return { shape: [b, c, ...size], data: out }
  }
  const coef = allocate('float64', nl)
  for (let bc = 0; bc < b * c; bc++) {
    const base = bc * g.plane
    const ob = bc * nl
    for (let o = 0; o < nl; o++) coef[o] = (cot[ob + o] as number) / divisorAt(divisor, o)
    for (let ar = 0; ar < kRest.length; ar++) {
      for (let kl = 0; kl < kLast; kl++) {
        const kb = base + (kRest[ar] as number) + kl * dLast
        for (let r = 0; r < oRest.length; r++) {
          for (let q = 0, p = kb + (oRest[r] as number); q < oLast; q++, p += sLast) {
            out[p] = (out[p] as number) + (coef[r * oLast + q] as number)
          }
        }
      }
    }
  }
  return { shape: [b, c, ...size], data: out }
}

/**
 * A window kernel of the CPU backend (see {@link WindowKernel} for the kernels and their inputs).
 *
 * @param kind - The kernel.
 * @param spec - The windows and what the kernel needs besides.
 * @param inputs - The operands.
 * @returns The result, or `undefined` when an operand is not float64.
 */
export function windowData(kind: WindowKernel, spec: WindowSpec, inputs: readonly Tensor[]): Windowed | undefined {
  for (const t of inputs) if (t.dtype !== 'float64') return undefined
  const [first, second, third] = inputs as readonly [Tensor, Tensor, Tensor]
  switch (kind) {
    case 'patches':
      return patches(first, spec)
    case 'unpatches':
      return unpatches(first, spec)
    case 'depthwise':
      return depthwise(first, second, spec)
    case 'depthwiseInput':
      return depthwiseInput(first, second, spec)
    case 'depthwiseWeight':
      return depthwiseWeight(first, second, spec)
    case 'maxPool':
      return maxPool(first, spec)
    case 'maxPoolGrad':
      return maxPoolGrad(first, second, third, spec)
    case 'maxPoolShare':
      return maxPoolShare(first, second, third, spec)
    case 'avgPool':
      return avgPool(first, spec)
    case 'avgPoolAdjoint':
      return avgPoolAdjoint(first, spec)
  }
}

/** The bounds `[floor(i n / o), ceil((i + 1) n / o))` of the adaptive windows, with the weight `1 / width` of each. */
function adaptiveWindows(
  n: number,
  o: number,
): { readonly from: Int32Array; readonly to: Int32Array; readonly weight: Float64Array } {
  const from = new Int32Array(o)
  const to = new Int32Array(o)
  const weight = allocate('float64', o)
  for (let i = 0; i < o; i++) {
    from[i] = Math.floor((i * n) / o)
    to[i] = Math.ceil(((i + 1) * n) / o)
    weight[i] = 1 / ((to[i] as number) - (from[i] as number))
  }
  return { from, to, weight }
}

/**
 * One stage of adaptive average pooling along `axis` (see {@link Backend.adaptiveAvg}). The sum of a window runs over its
 * entries only; the product with the averaging matrix also added `0 * x` for every entry outside it, which changes nothing unless
 * an entry is not finite (`0 * Infinity` is NaN, and so is every window of the row that does not hold it). A result that is not
 * finite (every non-finite entry makes one, in the window that holds it) therefore sends the stage to the dense sums of the
 * product, entry by entry.
 */
export function adaptiveAvgData(x: Tensor, axis: number, size: number, adjoint: boolean): Windowed | undefined {
  if (x.dtype !== 'float64') return undefined
  const len = x.shape[axis] ?? 0
  const n = adjoint ? size : len
  const o = adjoint ? len : size
  if (n === 0 || o === 0) return undefined
  const outer = sizeOf(x.shape.slice(0, axis))
  const inner = sizeOf(x.shape.slice(axis + 1))
  const { from, to, weight } = adaptiveWindows(n, o)
  const src = x.data as Float64Array
  const rows = adjoint ? n : o
  const out = allocate('float64', outer * rows * inner)
  if (!adjoint) {
    for (let ou = 0; ou < outer; ou++) {
      for (let r = 0; r < o; r++) {
        const dst = (ou * o + r) * inner
        const wr = weight[r] as number
        for (let j = from[r] as number; j < (to[r] as number); j++) {
          const at = (ou * n + j) * inner
          for (let k = 0; k < inner; k++) out[dst + k] = (out[dst + k] as number) + (src[at + k] as number) * wr
        }
      }
    }
  } else {
    for (let ou = 0; ou < outer; ou++) {
      for (let r = 0; r < o; r++) {
        const at = (ou * o + r) * inner
        const wr = weight[r] as number
        for (let j = from[r] as number; j < (to[r] as number); j++) {
          const dst = (ou * n + j) * inner
          for (let k = 0; k < inner; k++) out[dst + k] = (out[dst + k] as number) + (src[at + k] as number) * wr
        }
      }
    }
  }
  let finite = true
  for (let i = 0; i < out.length && finite; i++) {
    const v = out[i] as number
    if (v - v !== 0) finite = false
  }
  if (!finite) {
    out.fill(0)
    // The matrix has weight[r] at (j, r) for j in window r and 0 elsewhere; entries are summed over its contracted axis in order.
    for (let ou = 0; ou < outer; ou++) {
      for (let t = 0; t < rows; t++) {
        for (let k = 0; k < inner; k++) {
          let acc = 0
          if (!adjoint) {
            for (let j = 0; j < n; j++) {
              const w = j >= (from[t] as number) && j < (to[t] as number) ? (weight[t] as number) : 0
              acc += (src[(ou * n + j) * inner + k] as number) * w
            }
          } else {
            for (let r = 0; r < o; r++) {
              const w = t >= (from[r] as number) && t < (to[r] as number) ? (weight[r] as number) : 0
              acc += (src[(ou * o + r) * inner + k] as number) * w
            }
          }
          out[(ou * rows + t) * inner + k] = acc
        }
      }
    }
  }
  return { shape: x.shape.map((s, a) => (a === axis ? rows : s)), data: out }
}
