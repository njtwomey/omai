/**
 * The fused recurrent cell kernels of the CPU backend (see `Backend.lstmStep` and `Backend.gruStep`): one step of an LSTM or a GRU
 * from the two parts of the gate pre-activations and the state, in the arithmetic of the chain of elementwise kernels it replaces (so the
 * value equals the chain bit for bit), and the gradient of each in the order of the chain's reverse sweep. The logistic function is
 * `1 / (1 + e)` or `e / (1 + e)` with `e = exp(-|x|)` by the sign of `x` (the one exponential that `sigmoid` forms on either side
 * of 0) and its slope `(1 / (1 + e)) (e / (1 + e))` (`sigmoidSlope`); the slope of tanh is `1 - t^2`, and beyond `|x| = 8` four times
 * the slope of the logistic function at `2x` (`tanhSlope`). Every loop holds at most one call of a library function (`exp` or
 * `tanh`) and the arithmetic around it: V8 runs a loop with two of them 1.2 to 1.6 times slower, so each call has a loop of its own.
 * The calls dominate a step (an LSTM unit has five, about 17 ns each); a forward pass that a gradient will follow keeps their results
 * in a residual array (`work`: the exponentials of the three logistic gates, the two tanh), which the gradient kernel reads in place of
 * calling them again, and a forward pass with nothing to follow lets the outputs hold the intermediate values between the loops.
 */

import { allocate } from '../dtype.ts'
import type { Tensor } from '../tensor.ts'

/** The slope of tanh beyond `|x| = 8`, `4 sigmoid'(2x)`, where `1 - tanh(x)^2` has cancelled (the `tanhSlope` kernel's second branch). */
function farSlope(x: number): number {
  const e = Math.exp(-Math.abs(x * 2))
  const d = 1 + e
  return (1 / d) * (e / d) * 4
}

/** The hidden size of an LSTM step whose operands line up (`xi` and `hp` `[..., 4H]`, `c` `[..., H]`, float64), or -1. */
function lstmHidden(xi: Tensor, hp: Tensor, c: Tensor): number {
  if (xi.dtype !== 'float64' || hp.dtype !== 'float64' || c.dtype !== 'float64') return -1
  const hidden = c.shape[c.shape.length - 1] ?? -1
  if (hidden < 0 || xi.shape[xi.shape.length - 1] !== 4 * hidden || hp.shape[hp.shape.length - 1] !== 4 * hidden)
    return -1
  return xi.data.length === 4 * c.data.length && hp.data.length === xi.data.length ? hidden : -1
}

/** The hidden size of a GRU step whose operands line up (`xi` and `hp` `[..., 3H]`, `h` `[..., H]`, float64), or -1. */
function gruHidden(xi: Tensor, hp: Tensor, h: Tensor): number {
  if (xi.dtype !== 'float64' || hp.dtype !== 'float64' || h.dtype !== 'float64') return -1
  const hidden = h.shape[h.shape.length - 1] ?? -1
  if (hidden < 0 || xi.shape[xi.shape.length - 1] !== 3 * hidden || hp.shape[hp.shape.length - 1] !== 3 * hidden)
    return -1
  return xi.data.length === 3 * h.data.length && hp.data.length === xi.data.length ? hidden : -1
}

/**
 * One LSTM step in float64 (see `Backend.lstmStep`): the storage of `h'` and `c'`, and with `keep` the residuals (per row, in
 * slots of `H`: the exponentials `exp(-|z|)` of the input, forget and output gates, `tanh(z_g)` and `tanh(c')`), or `undefined`
 * for operands that do not take the kernel.
 */
export function lstmStepData(
  xi: Tensor,
  hp: Tensor,
  c: Tensor,
  keep: boolean,
): { readonly h: Float64Array; readonly c: Float64Array; readonly work: Float64Array | undefined } | undefined {
  const hidden = lstmHidden(xi, hp, c)
  if (hidden < 0) return undefined
  const n = c.data.length
  const h2 = allocate('float64', n)
  const c2 = allocate('float64', n)
  const work = keep ? allocate('float64', 5 * n) : undefined
  if (n === 0) return { h: h2, c: c2, work }
  const xs = xi.data as Float64Array
  const hs = hp.data as Float64Array
  const cs = c.data as Float64Array
  const rows = n / hidden
  const stride = 4 * hidden
  const forget = hidden
  const cell = 2 * hidden
  const output = 3 * hidden
  if (work !== undefined) {
    const wide = 5 * hidden
    for (let r = 0; r < rows; r++) {
      for (let j = 0, k = r * stride, w = r * wide; j < hidden; j++, k++, w++)
        work[w] = Math.exp(-Math.abs((xs[k] as number) + (hs[k] as number)))
    }
    for (let r = 0; r < rows; r++) {
      for (let j = 0, k = r * stride + forget, w = r * wide + forget; j < hidden; j++, k++, w++)
        work[w] = Math.exp(-Math.abs((xs[k] as number) + (hs[k] as number)))
    }
    for (let r = 0; r < rows; r++) {
      for (let j = 0, k = r * stride + cell, w = r * wide + cell; j < hidden; j++, k++, w++)
        work[w] = Math.tanh((xs[k] as number) + (hs[k] as number))
    }
    for (let r = 0, u = 0; r < rows; r++) {
      for (let j = 0, k = r * stride, w = r * wide; j < hidden; j++, k++, w++, u++) {
        const zi = (xs[k] as number) + (hs[k] as number)
        const zf = (xs[k + forget] as number) + (hs[k + forget] as number)
        const ei = work[w] as number
        const ef = work[w + forget] as number
        const f = zf >= 0 ? 1 / (1 + ef) : ef / (1 + ef)
        const i = zi >= 0 ? 1 / (1 + ei) : ei / (1 + ei)
        c2[u] = f * (cs[u] as number) + i * (work[w + cell] as number)
      }
    }
    for (let r = 0; r < rows; r++) {
      for (let j = 0, k = r * stride + output, w = r * wide + output; j < hidden; j++, k++, w++)
        work[w] = Math.exp(-Math.abs((xs[k] as number) + (hs[k] as number)))
    }
    for (let r = 0, u = 0; r < rows; r++) {
      for (let j = 0, w = r * wide + 4 * hidden; j < hidden; j++, w++, u++) work[w] = Math.tanh(c2[u] as number)
    }
    for (let r = 0, u = 0; r < rows; r++) {
      for (let j = 0, k = r * stride + output, w = r * wide + output; j < hidden; j++, k++, w++, u++) {
        const z = (xs[k] as number) + (hs[k] as number)
        const e = work[w] as number
        h2[u] = (z >= 0 ? 1 / (1 + e) : e / (1 + e)) * (work[w + hidden] as number)
      }
    }
    return { h: h2, c: c2, work }
  }
  // h2 holds the exponential of the input gate.
  for (let r = 0, u = 0; r < rows; r++) {
    for (let j = 0, k = r * stride; j < hidden; j++, k++, u++)
      h2[u] = Math.exp(-Math.abs((xs[k] as number) + (hs[k] as number)))
  }
  // c2 holds the exponential of the forget gate, then f c.
  for (let r = 0, u = 0; r < rows; r++) {
    for (let j = 0, k = r * stride + forget; j < hidden; j++, k++, u++)
      c2[u] = Math.exp(-Math.abs((xs[k] as number) + (hs[k] as number)))
  }
  for (let r = 0, u = 0; r < rows; r++) {
    for (let j = 0, k = r * stride + forget; j < hidden; j++, k++, u++) {
      const z = (xs[k] as number) + (hs[k] as number)
      const e = c2[u] as number
      c2[u] = (z >= 0 ? 1 / (1 + e) : e / (1 + e)) * (cs[u] as number)
    }
  }
  // c2 = f c + i g.
  for (let r = 0, u = 0; r < rows; r++) {
    for (let j = 0, k = r * stride; j < hidden; j++, k++, u++) {
      const z = (xs[k] as number) + (hs[k] as number)
      const e = h2[u] as number
      const g = Math.tanh((xs[k + cell] as number) + (hs[k + cell] as number))
      c2[u] = (c2[u] as number) + (z >= 0 ? 1 / (1 + e) : e / (1 + e)) * g
    }
  }
  // h2 holds the exponential of the output gate, then o tanh(c2).
  for (let r = 0, u = 0; r < rows; r++) {
    for (let j = 0, k = r * stride + output; j < hidden; j++, k++, u++)
      h2[u] = Math.exp(-Math.abs((xs[k] as number) + (hs[k] as number)))
  }
  for (let r = 0, u = 0; r < rows; r++) {
    for (let j = 0, k = r * stride + output; j < hidden; j++, k++, u++) {
      const z = (xs[k] as number) + (hs[k] as number)
      const e = h2[u] as number
      h2[u] = (z >= 0 ? 1 / (1 + e) : e / (1 + e)) * Math.tanh(c2[u] as number)
    }
  }
  return { h: h2, c: c2, work }
}

/**
 * The gradient of one LSTM step in float64 (see `Backend.lstmStepGrad`) from the residuals of its forward pass: the storage of the
 * cotangent of `z` and of `c`, or `undefined` for operands that do not take the kernel.
 */
export function lstmStepGradData(
  xi: Tensor,
  hp: Tensor,
  c: Tensor,
  gh: Tensor | undefined,
  gc: Tensor | undefined,
  work: Tensor,
): { readonly dz: Float64Array; readonly dc: Float64Array } | undefined {
  const hidden = lstmHidden(xi, hp, c)
  if (hidden < 0) return undefined
  const n = c.data.length
  if (work.dtype !== 'float64' || work.data.length !== 5 * n) return undefined
  if (
    (gh !== undefined && (gh.dtype !== 'float64' || gh.data.length !== n)) ||
    (gc !== undefined && (gc.dtype !== 'float64' || gc.data.length !== n))
  )
    return undefined
  if (gh === undefined && gc === undefined) return undefined
  const dz = allocate('float64', 4 * n)
  const dc = allocate('float64', n)
  if (n === 0) return { dz, dc }
  const xs = xi.data as Float64Array
  const hs = hp.data as Float64Array
  const cs = c.data as Float64Array
  const ws = work.data as Float64Array
  const ghs = gh === undefined ? undefined : (gh.data as Float64Array)
  const gcs = gc === undefined ? undefined : (gc.data as Float64Array)
  const rows = n / hidden
  const stride = 4 * hidden
  const wide = 5 * hidden
  const forget = hidden
  const cell = 2 * hidden
  const output = 3 * hidden
  for (let r = 0, u = 0; r < rows; r++) {
    for (let j = 0, k = r * stride, w = r * wide; j < hidden; j++, k++, w++, u++) {
      const zi = (xs[k] as number) + (hs[k] as number)
      const zf = (xs[k + forget] as number) + (hs[k + forget] as number)
      const zg = (xs[k + cell] as number) + (hs[k + cell] as number)
      const zo = (xs[k + output] as number) + (hs[k + output] as number)
      const ei = ws[w] as number
      const ef = ws[w + forget] as number
      const g = ws[w + cell] as number
      const eo = ws[w + output] as number
      const tc = ws[w + 4 * hidden] as number
      const di = 1 + ei
      const df = 1 + ef
      const dO = 1 + eo
      const i = zi >= 0 ? 1 / di : ei / di
      const f = zf >= 0 ? 1 / df : ef / df
      const o = zo >= 0 ? 1 / dO : eo / dO
      const cprev = cs[u] as number
      let gc2: number
      // The output gate's entry: a plain zero without a cotangent for h' (the chain's symbolic zero, whatever the slope is).
      let dzo = 0
      if (ghs === undefined) {
        gc2 = gcs?.[u] as number
      } else {
        const gh2 = ghs[u] as number
        const c2 = f * cprev + i * g
        const stc = Math.abs(c2) > 8 ? farSlope(c2) : 1 - tc * tc
        const viaTanh = gh2 * o * stc
        gc2 = gcs === undefined ? viaTanh : (gcs[u] as number) + viaTanh
        dzo = gh2 * tc * ((1 / dO) * (eo / dO))
      }
      const sg = Math.abs(zg) > 8 ? farSlope(zg) : 1 - g * g
      dz[k] = gc2 * g * ((1 / di) * (ei / di))
      dz[k + forget] = gc2 * cprev * ((1 / df) * (ef / df))
      dz[k + cell] = gc2 * i * sg
      dz[k + output] = dzo
      dc[u] = gc2 * f
    }
  }
  return { dz, dc }
}

/**
 * One GRU step in float64 (see `Backend.gruStep`): the storage of `h'`, and with `keep` the residuals (per row, in slots of `H`: the
 * exponentials `exp(-|z|)` of the reset gate, the candidate `n`, the exponential of the update gate), or `undefined` for operands that
 * do not take the kernel.
 */
export function gruStepData(
  xi: Tensor,
  hp: Tensor,
  h: Tensor,
  keep: boolean,
): { readonly h: Float64Array; readonly work: Float64Array | undefined } | undefined {
  const hidden = gruHidden(xi, hp, h)
  if (hidden < 0) return undefined
  const n = h.data.length
  const out = allocate('float64', n)
  const work = keep ? allocate('float64', 3 * n) : undefined
  if (n === 0) return { h: out, work }
  const xs = xi.data as Float64Array
  const hs = hp.data as Float64Array
  const hh = h.data as Float64Array
  const rows = n / hidden
  const stride = 3 * hidden
  const update = hidden
  const candidate = 2 * hidden
  if (work !== undefined) {
    // The slots of the residuals sit where the gates do: reset, update, new.
    for (let r = 0; r < rows; r++) {
      for (let j = 0, k = r * stride; j < hidden; j++, k++)
        work[k] = Math.exp(-Math.abs((xs[k] as number) + (hs[k] as number)))
    }
    for (let r = 0; r < rows; r++) {
      for (let j = 0, k = r * stride; j < hidden; j++, k++) {
        const z = (xs[k] as number) + (hs[k] as number)
        const e = work[k] as number
        const reset = z >= 0 ? 1 / (1 + e) : e / (1 + e)
        work[k + candidate] = Math.tanh((xs[k + candidate] as number) + reset * (hs[k + candidate] as number))
      }
    }
    for (let r = 0; r < rows; r++) {
      for (let j = 0, k = r * stride + update; j < hidden; j++, k++)
        work[k] = Math.exp(-Math.abs((xs[k] as number) + (hs[k] as number)))
    }
    for (let r = 0, u = 0; r < rows; r++) {
      for (let j = 0, k = r * stride + update; j < hidden; j++, k++, u++) {
        const z = (xs[k] as number) + (hs[k] as number)
        const e = work[k] as number
        const nu = work[k + update] as number
        out[u] = nu + (z >= 0 ? 1 / (1 + e) : e / (1 + e)) * ((hh[u] as number) - nu)
      }
    }
    return { h: out, work }
  }
  // out holds the exponential of the reset gate, then the candidate n, then h'.
  for (let r = 0, u = 0; r < rows; r++) {
    for (let j = 0, k = r * stride; j < hidden; j++, k++, u++)
      out[u] = Math.exp(-Math.abs((xs[k] as number) + (hs[k] as number)))
  }
  for (let r = 0, u = 0; r < rows; r++) {
    for (let j = 0, k = r * stride; j < hidden; j++, k++, u++) {
      const z = (xs[k] as number) + (hs[k] as number)
      const e = out[u] as number
      const reset = z >= 0 ? 1 / (1 + e) : e / (1 + e)
      out[u] = Math.tanh((xs[k + candidate] as number) + reset * (hs[k + candidate] as number))
    }
  }
  for (let r = 0, u = 0; r < rows; r++) {
    for (let j = 0, k = r * stride + update; j < hidden; j++, k++, u++) {
      const z = (xs[k] as number) + (hs[k] as number)
      const e = Math.exp(-Math.abs(z))
      const nu = out[u] as number
      out[u] = nu + (z >= 0 ? 1 / (1 + e) : e / (1 + e)) * ((hh[u] as number) - nu)
    }
  }
  return { h: out, work }
}

/**
 * The gradient of one GRU step in float64 (see `Backend.gruStepGrad`) from the residuals of its forward pass: the storage of `dxi`,
 * `dhp` and `dh`, or `undefined` for operands that do not take the kernel.
 */
export function gruStepGradData(
  xi: Tensor,
  hp: Tensor,
  h: Tensor,
  g: Tensor,
  work: Tensor,
): { readonly dxi: Float64Array; readonly dhp: Float64Array; readonly dh: Float64Array } | undefined {
  const hidden = gruHidden(xi, hp, h)
  if (hidden < 0 || g.dtype !== 'float64' || g.data.length !== h.data.length) return undefined
  const n = h.data.length
  if (work.dtype !== 'float64' || work.data.length !== 3 * n) return undefined
  const dxi = allocate('float64', 3 * n)
  const dhp = allocate('float64', 3 * n)
  const dh = allocate('float64', n)
  if (n === 0) return { dxi, dhp, dh }
  const xs = xi.data as Float64Array
  const hs = hp.data as Float64Array
  const hh = h.data as Float64Array
  const gs = g.data as Float64Array
  const ws = work.data as Float64Array
  const rows = n / hidden
  const stride = 3 * hidden
  const update = hidden
  const candidate = 2 * hidden
  for (let r = 0, u = 0; r < rows; r++) {
    for (let j = 0, k = r * stride; j < hidden; j++, k++, u++) {
      const zr = (xs[k] as number) + (hs[k] as number)
      const zz = (xs[k + update] as number) + (hs[k + update] as number)
      const er = ws[k] as number
      const ez = ws[k + update] as number
      const nu = ws[k + candidate] as number
      const dr = 1 + er
      const dz = 1 + ez
      const reset = zr >= 0 ? 1 / dr : er / dr
      const gate = zz >= 0 ? 1 / dz : ez / dz
      const hn = hs[k + candidate] as number
      const pre = (xs[k + candidate] as number) + reset * hn
      const gu = gs[u] as number
      const gd = gu * gate
      const gz = gu * ((hh[u] as number) - nu)
      const gpn = (gu - gd) * (Math.abs(pre) > 8 ? farSlope(pre) : 1 - nu * nu)
      const gpr = gpn * hn * ((1 / dr) * (er / dr))
      const gpz = gz * ((1 / dz) * (ez / dz))
      dxi[k + candidate] = gpn
      dhp[k + candidate] = gpn * reset
      dxi[k] = gpr
      dhp[k] = gpr
      dxi[k + update] = gpz
      dhp[k + update] = gpz
      dh[u] = gd
    }
  }
  return { dxi, dhp, dh }
}
