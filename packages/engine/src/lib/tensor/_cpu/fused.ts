/**
 * The fused element-wise updates of the optimisers on the reference CPU backend: Adam and its relatives, RMSprop, Adagrad,
 * Adadelta, Lion, momentum and the decay of weights, each one pass over its operands in place of a chain of operations that
 * allocates a tensor per step. A kernel evaluates the operations of the composition it replaces, one rounding each, in the
 * same order and on the same operands, so its outputs equal the composed ones bit for bit; it takes the plain numbers of the
 * composition (`1 - b1`, the bias corrections) as given and never forms them itself.
 */

import { OmaiError } from '../../base/index.ts'
import type { FusedUpdate } from '../backend.ts'
import { allocate } from '../dtype.ts'
import type { Shape } from '../shape.ts'
import type { Tensor } from '../tensor.ts'

/** One kernel: the float64 operands of `n` elements and the plain numbers of the update, and the outputs it allocates. */
type Run = (x: readonly Float64Array[], s: readonly number[], n: number) => Float64Array[]

interface Spec {
  /** How many operand tensors and plain numbers the kernel takes. */
  readonly inputs: number
  readonly scalars: number
  readonly run: Run
}

const fresh = (n: number): Float64Array => allocate('float64', n)

// numpy's sign: -0 gives +0 and NaN stays NaN.
const sign = (x: number): number => (x > 0 ? 1 : x < 0 ? -1 : x === 0 ? 0 : x)

// mu = m b1 + g (1 - b1), nu = v b2 + g^2 (1 - b2) and the update (mu / c1) / (sqrt(nu) / c2 + eps). A loop of its own for
// each variant: a branch on the variant inside the loop doubles its time.
function adam(x: readonly Float64Array[], s: readonly number[], n: number): Float64Array[] {
  const g = x[0] as Float64Array
  const m = x[1] as Float64Array
  const v = x[2] as Float64Array
  const [b1 = 0, omb1 = 0, b2 = 0, omb2 = 0, c1 = 1, c2 = 1, eps = 0] = s
  const mu = fresh(n)
  const nu = fresh(n)
  const update = fresh(n)
  for (let i = 0; i < n; i++) {
    const gi = g[i] as number
    const mi = (m[i] as number) * b1 + gi * omb1
    const vi = (v[i] as number) * b2 + gi * gi * omb2
    mu[i] = mi
    nu[i] = vi
    update[i] = mi / c1 / (Math.sqrt(vi) / c2 + eps)
  }
  return [mu, nu, update]
}

// The same with the running maximum of nu (AMSGrad) under the square root: the update uses max(nu, vmax).
function adamMax(x: readonly Float64Array[], s: readonly number[], n: number): Float64Array[] {
  const g = x[0] as Float64Array
  const m = x[1] as Float64Array
  const v = x[2] as Float64Array
  const vmax = x[3] as Float64Array
  const [b1 = 0, omb1 = 0, b2 = 0, omb2 = 0, c1 = 1, c2 = 1, eps = 0] = s
  const mu = fresh(n)
  const nu = fresh(n)
  const top = fresh(n)
  const update = fresh(n)
  for (let i = 0; i < n; i++) {
    const gi = g[i] as number
    const mi = (m[i] as number) * b1 + gi * omb1
    const vi = (v[i] as number) * b2 + gi * gi * omb2
    const vm = Math.max(vi, vmax[i] as number)
    mu[i] = mi
    nu[i] = vi
    top[i] = vm
    update[i] = mi / c1 / (Math.sqrt(vm) / c2 + eps)
  }
  return [mu, nu, top, update]
}

// nu = v decay + g^2 (1 - decay) and the update g / (sqrt(nu) + eps).
function rms(x: readonly Float64Array[], s: readonly number[], n: number): Float64Array[] {
  const g = x[0] as Float64Array
  const v = x[1] as Float64Array
  const [decay = 0, omd = 0, eps = 0] = s
  const nu = fresh(n)
  const update = fresh(n)
  for (let i = 0; i < n; i++) {
    const gi = g[i] as number
    const vi = (v[i] as number) * decay + gi * gi * omd
    nu[i] = vi
    update[i] = gi / (Math.sqrt(vi) + eps)
  }
  return [nu, update]
}

// The same centred: the running mean mu = m + (g - m) (1 - decay) and the update g / (sqrt(nu - mu^2) + eps).
function rmsCentred(x: readonly Float64Array[], s: readonly number[], n: number): Float64Array[] {
  const g = x[0] as Float64Array
  const v = x[1] as Float64Array
  const m = x[2] as Float64Array
  const [decay = 0, omd = 0, eps = 0] = s
  const nu = fresh(n)
  const mu = fresh(n)
  const update = fresh(n)
  for (let i = 0; i < n; i++) {
    const gi = g[i] as number
    const vi = (v[i] as number) * decay + gi * gi * omd
    const mi = (m[i] as number) + (gi - (m[i] as number)) * omd
    nu[i] = vi
    mu[i] = mi
    update[i] = gi / (Math.sqrt(vi - mi * mi) + eps)
  }
  return [nu, mu, update]
}

// mu = m + (g - m) (1 - b1) and nu = v b2 + g^2 (1 - b2), the two moments of NAdam and RAdam.
function bothMoments(
  x: readonly Float64Array[],
  s: readonly number[],
  n: number,
): { mu: Float64Array; nu: Float64Array } {
  const g = x[0] as Float64Array
  const m = x[1] as Float64Array
  const v = x[2] as Float64Array
  const [omb1 = 0, b2 = 0, omb2 = 0] = s
  const mu = fresh(n)
  const nu = fresh(n)
  for (let i = 0; i < n; i++) {
    const gi = g[i] as number
    mu[i] = (m[i] as number) + (gi - (m[i] as number)) * omb1
    nu[i] = (v[i] as number) * b2 + gi * gi * omb2
  }
  return { mu, nu }
}

const specs: Record<FusedUpdate, Spec> = {
  // Scalars b1, 1 - b1, b2, 1 - b2, c1, c2 and eps. Operands g, m, v. Outputs mu, nu, update.
  adam: { inputs: 3, scalars: 7, run: adam },
  // The same with the running maximum of nu as a fourth operand and a fourth output (nuMax, before the update).
  adamMax: { inputs: 4, scalars: 7, run: adamMax },
  // Scalars b1, 1 - b1, b2, eps and c. Operands g, m, u. Outputs mu, nu = max(u b2, |g| + eps) and mu / (nu c).
  adamax: {
    inputs: 3,
    scalars: 5,

    run: (x, s, n) => {
      const g = x[0] as Float64Array
      const m = x[1] as Float64Array
      const u = x[2] as Float64Array
      const [b1 = 0, omb1 = 0, b2 = 0, eps = 0, c = 1] = s
      const mu = fresh(n)
      const nu = fresh(n)
      const update = fresh(n)
      for (let i = 0; i < n; i++) {
        const gi = g[i] as number
        const mi = (m[i] as number) * b1 + gi * omb1
        const ui = Math.max((u[i] as number) * b2, Math.abs(gi) + eps)
        mu[i] = mi
        nu[i] = ui
        update[i] = mi / (ui * c)
      }
      return [mu, nu, update]
    },
  },
  // Scalars 1 - b1, b2, 1 - b2, c2, eps, a and b. Operands g, m, v. Outputs mu, nu and
  // (g / denom) a + (mu / denom) b with denom = sqrt(nu / c2) + eps.
  nadam: {
    inputs: 3,
    scalars: 7,

    run: (x, s, n) => {
      const g = x[0] as Float64Array
      const { mu, nu } = bothMoments(x, s, n)
      const [, , , c2 = 1, eps = 0, a = 0, b = 0] = s
      const update = fresh(n)
      for (let i = 0; i < n; i++) {
        const denom = Math.sqrt((nu[i] as number) / c2) + eps
        update[i] = ((g[i] as number) / denom) * a + ((mu[i] as number) / denom) * b
      }
      return [mu, nu, update]
    },
  },
  // Scalars 1 - b1, b2, 1 - b2, c1, sqrt(c2), eps and the rectification. Operands g, m, v. Outputs mu, nu and
  // ((mu / c1) (sqrt(c2) / (sqrt(nu) + eps))) rect.
  radam: {
    inputs: 3,
    scalars: 7,

    run: (x, s, n) => {
      const { mu, nu } = bothMoments(x, s, n)
      const [, , , c1 = 1, root = 1, eps = 0, rect = 1] = s
      const update = fresh(n)
      for (let i = 0; i < n; i++)
        update[i] = ((mu[i] as number) / c1) * (root / (Math.sqrt(nu[i] as number) + eps)) * rect
      return [mu, nu, update]
    },
  },
  // The first moments of RAdam before its variance is tractable: the update is mu / c1. Scalars 1 - b1, b2, 1 - b2 and c1.
  radamWarm: {
    inputs: 3,
    scalars: 4,

    run: (x, s, n) => {
      const { mu, nu } = bothMoments(x, s, n)
      const c1 = s[3] ?? 1
      const update = fresh(n)
      for (let i = 0; i < n; i++) update[i] = (mu[i] as number) / c1
      return [mu, nu, update]
    },
  },
  // Scalars decay, 1 - decay and eps. Operands g, v. Outputs nu and the update.
  rms: { inputs: 2, scalars: 3, run: rms },
  // The same centred: a third operand m, and outputs nu, mu and the update.
  rmsCentred: { inputs: 3, scalars: 3, run: rmsCentred },
  // Scalar eps. Operands g, s. Outputs the sum s + g^2 and g / (sqrt(sum) + eps).
  adagrad: {
    inputs: 2,
    scalars: 1,

    run: (x, [eps = 0], n) => {
      const g = x[0] as Float64Array
      const acc = x[1] as Float64Array
      const total = fresh(n)
      const update = fresh(n)
      for (let i = 0; i < n; i++) {
        const gi = g[i] as number
        const t = (acc[i] as number) + gi * gi
        total[i] = t
        update[i] = gi / (Math.sqrt(t) + eps)
      }
      return [total, update]
    },
  },
  // Scalars rho, 1 - rho and eps. Operands g, v, u. Outputs v rho + g^2 (1 - rho), the update
  // (sqrt(u + eps) / sqrt(v' + eps)) g and u rho + update^2 (1 - rho).
  adadelta: {
    inputs: 3,
    scalars: 3,

    run: (x, [rho = 0, omr = 0, eps = 0], n) => {
      const g = x[0] as Float64Array
      const v = x[1] as Float64Array
      const u = x[2] as Float64Array
      const squareAvg = fresh(n)
      const update = fresh(n)
      const accDelta = fresh(n)
      for (let i = 0; i < n; i++) {
        const gi = g[i] as number
        const ui = u[i] as number
        const vi = (v[i] as number) * rho + gi * gi * omr
        const d = (Math.sqrt(ui + eps) / Math.sqrt(vi + eps)) * gi
        squareAvg[i] = vi
        update[i] = d
        accDelta[i] = ui * rho + d * d * omr
      }
      return [squareAvg, update, accDelta]
    },
  },
  // Scalars b1, 1 - b1, b2 and 1 - b2. Operands g, m. Outputs sign(g (1 - b1) + m b1) and m b2 + g (1 - b2).
  lion: {
    inputs: 2,
    scalars: 4,

    run: (x, [b1 = 0, omb1 = 0, b2 = 0, omb2 = 0], n) => {
      const g = x[0] as Float64Array
      const m = x[1] as Float64Array
      const update = fresh(n)
      const mu = fresh(n)
      for (let i = 0; i < n; i++) {
        const gi = g[i] as number
        const mi = m[i] as number
        update[i] = sign(gi * omb1 + mi * b1)
        mu[i] = mi * b2 + gi * omb2
      }
      return [update, mu]
    },
  },
  // Scalars the weight of g and decay. Operands g, t. Output the trace g keep + t decay.
  momentum: {
    inputs: 2,
    scalars: 2,

    run: (x, [keep = 1, decay = 0], n) => {
      const g = x[0] as Float64Array
      const t = x[1] as Float64Array
      const trace = fresh(n)
      for (let i = 0; i < n; i++) trace[i] = (g[i] as number) * keep + (t[i] as number) * decay
      return [trace]
    },
  },
  // The same with Nesterov's update g + trace decay as a second output.
  nesterov: {
    inputs: 2,
    scalars: 2,

    run: (x, [keep = 1, decay = 0], n) => {
      const g = x[0] as Float64Array
      const t = x[1] as Float64Array
      const trace = fresh(n)
      const update = fresh(n)
      for (let i = 0; i < n; i++) {
        const ti = (g[i] as number) * keep + (t[i] as number) * decay
        trace[i] = ti
        update[i] = (g[i] as number) + ti * decay
      }
      return [trace, update]
    },
  },
  // Scalars alpha, 1 - alpha and tau. Operands g, v. Outputs g^2 alpha + v (1 - alpha) and g / (sqrt(nu) + tau).
  advi: {
    inputs: 2,
    scalars: 3,

    run: (x, [alpha = 0, oma = 0, tau = 0], n) => {
      const g = x[0] as Float64Array
      const v = x[1] as Float64Array
      const nu = fresh(n)
      const update = fresh(n)
      for (let i = 0; i < n; i++) {
        const gi = g[i] as number
        const vi = gi * gi * alpha + (v[i] as number) * oma
        nu[i] = vi
        update[i] = gi / (Math.sqrt(vi) + tau)
      }
      return [nu, update]
    },
  },
  // Scalar the coefficient. Operands g, p. Output g + p w, the gradient with the weight decay added.
  decay: {
    inputs: 2,
    scalars: 1,

    run: (x, [w = 0], n) => {
      const g = x[0] as Float64Array
      const p = x[1] as Float64Array
      const out = fresh(n)
      for (let i = 0; i < n; i++) out[i] = (g[i] as number) + (p[i] as number) * w
      return [out]
    },
  },
}

/**
 * The fused optimiser update `kind` of float64 tensors of one shape (see {@link FusedUpdate}): the shape and the storage of the
 * outputs it allocates, or `undefined` where the loop does not apply (another dtype, shapes that differ). A wrong number of
 * operands or plain numbers is an error. No operand is written to. `cpu.ts` wraps the storage as tensors.
 */
export function fusedUpdateData(
  kind: FusedUpdate,
  inputs: readonly Tensor[],
  scalars: readonly number[],
): { readonly shape: Shape; readonly data: readonly Float64Array[] } | undefined {
  const spec = specs[kind]
  if (inputs.length !== spec.inputs || scalars.length !== spec.scalars)
    throw new OmaiError(
      'value',
      `fusedUpdate '${kind}' takes ${spec.inputs} tensors and ${spec.scalars} numbers, got ${inputs.length} and ${scalars.length}`,
    )
  const first = inputs[0] as Tensor
  const n = first.data.length
  const shape = first.shape
  for (const t of inputs) {
    if (t.dtype !== 'float64' || t.data.length !== n || t.shape.length !== shape.length) return undefined
    if (t.shape.some((extent, axis) => extent !== shape[axis])) return undefined
  }
  return {
    shape,
    data: spec.run(
      inputs.map((t) => t.data as Float64Array),
      scalars,
      n,
    ),
  }
}
