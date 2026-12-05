/**
 * The fused activation kernels of the CPU backend (see `Backend.activation` and `Backend.activationGrad`): each function in one
 * pass over float64 storage, in the arithmetic of the chain of elementwise kernels it replaces (so the value equals the chain bit
 * for bit), and its slope in closed form, multiplied into the cotangent in the same pass. A loop of its own for each function and
 * each direction, with the choice of loop made outside (a branch on the function inside one loop would make it megamorphic).
 */

import type { ActivationKernel } from '../backend.ts'
import { allocate } from '../dtype.ts'
import type { Tensor } from '../tensor.ts'
import { sigmoid, softplus } from './_scalar.ts'

type Loop = (out: Float64Array, x: Float64Array, s: readonly number[]) => void
type GradLoop = (out: Float64Array, x: Float64Array, g: Float64Array, s: readonly number[]) => void

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI)

/** The cubic of the tanh form of GELU, through the same power the chain of operations used. */
const cube = (x: number, e: number): number => x ** e

const values: Record<ActivationKernel, Loop> = {
  silu: (out, x) => {
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      out[i] = v * sigmoid(v)
    }
  },
  // The softplus and the tanh go through loops of their own: with two library calls in one loop V8 runs it 1.2 times slower.
  mish: (out, x) => {
    for (let i = 0; i < out.length; i++) out[i] = softplus(x[i] as number)
    for (let i = 0; i < out.length; i++) out[i] = (x[i] as number) * Math.tanh(out[i] as number)
  },
  elu: (out, x, s) => {
    const alpha = s[0] as number
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      out[i] = v > 0 ? v : Math.expm1(Math.min(v, 0)) * alpha
    }
  },
  selu: (out, x, s) => {
    const alpha = s[0] as number
    const scale = s[1] as number
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      out[i] = (v > 0 ? v : Math.expm1(Math.min(v, 0)) * alpha) * scale
    }
  },
  celu: (out, x, s) => {
    const alpha = s[0] as number
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      out[i] = v > 0 ? v : Math.expm1(Math.min(v, 0) / alpha) * alpha
    }
  },
  leakyRelu: (out, x, s) => {
    const slope = s[0] as number
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      out[i] = v > 0 ? v : v * slope
    }
  },
  hardswish: (out, x) => {
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      out[i] = v * (Math.min(Math.max(v + 3, 0), 6) / 6)
    }
  },
  softsign: (out, x) => {
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      out[i] = v / (Math.abs(v) + 1)
    }
  },
  logsigmoid: (out, x) => {
    for (let i = 0; i < out.length; i++) out[i] = -softplus(-(x[i] as number))
  },
  softplusBeta: (out, x, s) => {
    const beta = s[0] as number
    const threshold = s[1] as number
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      const bx = v * beta
      out[i] = bx > threshold ? v : softplus(bx) / beta
    }
  },
  // The power and the tanh go through loops of their own: with both in one loop V8 runs it 1.6 times slower.
  geluTanh: (out, x) => {
    const three = 3
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      out[i] = (v + cube(v, three) * 0.044715) * SQRT_2_OVER_PI
    }
    for (let i = 0; i < out.length; i++) out[i] = (x[i] as number) * 0.5 * (Math.tanh(out[i] as number) + 1)
  },
}

// The slopes, in closed form, as PyTorch has them where the function has a kink: at 0 the ELU family and the leaky ReLU take the
// slope of their negative side, and the hard swish takes x / 3 + 1/2 at -3 and 3 (-1/2 and 3/2). The comparisons that choose a side
// are false for a NaN, so a NaN gives the negative side's slope (NaN for the ELU family, which has the exponential of it).
const slopes: Record<ActivationKernel, GradLoop> = {
  silu: (out, x, g) => {
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      const s = sigmoid(v)
      out[i] = (g[i] as number) * (s * (1 + v * (1 - s)))
    }
  },
  // tanh(softplus(x)) is n / (n + 2) with n = e^x (e^x + 2), and 1 - tanh^2 is 4 (n + 1) / (n + 2)^2: the slope needs one exponential,
  // not an exponential, a logarithm, a tanh and a second exponential. Beyond 30 the slope is 1 to the last bit (it differs from 1
  // by about 1e-24), so the argument stops there and the exponential cannot overflow.
  mish: (out, x, g) => {
    for (let i = 0; i < out.length; i++) {
      const c = Math.min(x[i] as number, 30)
      const w = Math.exp(c)
      const n = w * (w + 2)
      const d = n + 2
      out[i] = (g[i] as number) * (n / d + c * (w / (w + 1)) * ((4 * (n + 1)) / (d * d)))
    }
  },
  elu: (out, x, g, s) => {
    const alpha = s[0] as number
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      out[i] = (g[i] as number) * (v > 0 ? 1 : alpha * Math.exp(v))
    }
  },
  selu: (out, x, g, s) => {
    const alpha = s[0] as number
    const scale = s[1] as number
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      out[i] = (g[i] as number) * (v > 0 ? scale : alpha * Math.exp(v) * scale)
    }
  },
  celu: (out, x, g, s) => {
    const alpha = s[0] as number
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      out[i] = (g[i] as number) * (v > 0 ? 1 : Math.exp(v / alpha))
    }
  },
  leakyRelu: (out, x, g, s) => {
    const slope = s[0] as number
    for (let i = 0; i < out.length; i++) out[i] = (g[i] as number) * ((x[i] as number) > 0 ? 1 : slope)
  },
  hardswish: (out, x, g) => {
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      out[i] = (g[i] as number) * (v < -3 ? 0 : v > 3 ? 1 : v / 3 + 0.5)
    }
  },
  softsign: (out, x, g) => {
    for (let i = 0; i < out.length; i++) {
      const d = Math.abs(x[i] as number) + 1
      out[i] = (g[i] as number) * (1 / (d * d))
    }
  },
  logsigmoid: (out, x, g) => {
    for (let i = 0; i < out.length; i++) out[i] = (g[i] as number) * sigmoid(-(x[i] as number))
  },
  softplusBeta: (out, x, g, s) => {
    const beta = s[0] as number
    const threshold = s[1] as number
    for (let i = 0; i < out.length; i++) {
      const bx = (x[i] as number) * beta
      out[i] = (g[i] as number) * (bx > threshold ? 1 : sigmoid(bx))
    }
  },
  geluTanh: (out, x, g) => {
    for (let i = 0; i < out.length; i++) {
      const v = x[i] as number
      const v2 = v * v
      const t = Math.tanh((v + v2 * v * 0.044715) * SQRT_2_OVER_PI)
      const dinner = (v2 * (3 * 0.044715) + 1) * SQRT_2_OVER_PI
      out[i] = (g[i] as number) * ((t + 1) * 0.5 + v * 0.5 * (1 - t * t) * dinner)
    }
  },
}

/** The fused activation `kind` of a float64 tensor (see `Backend.activation`): the storage of its value, or `undefined` for another dtype. */
export function activationData(
  kind: ActivationKernel,
  x: Tensor,
  scalars: readonly number[],
): Float64Array | undefined {
  if (x.dtype !== 'float64') return undefined
  const out = allocate('float64', x.data.length)
  values[kind](out, x.data as Float64Array, scalars)
  return out
}

/** `g` times the slope of the activation `kind` at `x` (see `Backend.activationGrad`), or `undefined` for another dtype or shape. */
export function activationGradData(
  kind: ActivationKernel,
  x: Tensor,
  g: Tensor,
  scalars: readonly number[],
): Float64Array | undefined {
  if (x.dtype !== 'float64' || g.dtype !== 'float64' || x.data.length !== g.data.length) return undefined
  const out = allocate('float64', x.data.length)
  slopes[kind](out, x.data as Float64Array, g.data as Float64Array, scalars)
  return out
}
