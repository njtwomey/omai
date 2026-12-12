/**
 * Optimisers that orthogonalise the update of a matrix: the Newton-Schulz iteration that maps a matrix to its nearest
 * semi-orthogonal matrix by matrix products alone (`newtonSchulzOrthogonalise`, with Jordan's tuned quintic or the
 * classical cubic as the polynomial), and Muon (Jordan et al., 2024), momentum whose direction is orthogonalised, as a
 * gradient transformation (`scaleByMuon`) and an optimiser with decoupled weight decay (`muon`). Muon is for the
 * matrices of a network; give its vectors and scalars to Adam through `multiTransform`.
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  div,
  matmul,
  mul,
  promoteFloat,
  reshape,
  sqrt,
  square,
  sum,
  type TensorLike,
  transpose,
  treeFlatten,
  treeLeaves,
  treeUnflatten,
  treeZeros,
  type Value,
} from '../tensor/index.ts'
import {
  addDecayedWeights,
  chain,
  type GradientTransformation,
  type LearningRate,
  type ParamTree,
  scaleByLearningRate,
} from './transform.ts'

/** The coefficients (a, b, c) of the odd polynomial p(s) = a s + b s^3 + c s^5 applied to every singular value per step. */
export type NewtonSchulzCoefficients = readonly [a: number, b: number, c: number]

/** Jordan's tuned quintic: it lifts small singular values fast and leaves them within about [0.7, 1.2] after five steps. */
export const newtonSchulzQuintic: NewtonSchulzCoefficients = [3.4445, -4.775, 2.0315]

/** The classical cubic p(s) = (3 s - s^3) / 2, which converges to exactly 1 for s in (0, sqrt 3) but slowly from near 0. */
export const newtonSchulzCubic: NewtonSchulzCoefficients = [1.5, -0.5, 0]

/**
 * The Newton-Schulz iteration towards the nearest semi-orthogonal matrix: scale the matrix by its Frobenius norm (so
 * every singular value is at most 1) and apply X <- a X + b (X X^T) X + c (X X^T)^2 X `steps` times. The singular
 * vectors do not change and each singular value s goes to p(s), so with M = U S V^T the result approaches U V^T
 * wherever p iterates to 1. The Gram matrix is taken on the shorter side of the matrix, which changes the cost and not
 * the result.
 *
 * @param m - The matrix `[A, B]`.
 * @param steps - Iterations (default 5; 0 returns the scaled matrix).
 * @param coefficients - The polynomial (default Jordan's quintic; `newtonSchulzCubic` is the classical iteration).
 * @returns The matrix `[A, B]`, differentiable.
 * @throws OmaiError with code `shape` unless `m` is a matrix, and `value` for a negative or fractional `steps` and
 *   coefficients that are not three finite numbers.
 * @concept optimisers
 * @index function Newton-Schulz orthogonalisation of a matrix, the core of Muon.
 * @example
 * ```ts
 * import { newtonSchulzOrthogonalise } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * // A diagonal matrix goes to a diagonal matrix with entries near 1 (the cubic converges to exactly 1).
 * const o = toArray(newtonSchulzOrthogonalise([[3, 0], [0, 1]], 20, [1.5, -0.5, 0])) as number[][]
 * o.map((row) => row.map((v) => Math.round(v * 1e6) / 1e6)) // => [[1, 0], [0, 1]]
 * ```
 */
export function newtonSchulzOrthogonalise(
  m: TensorLike,
  steps = 5,
  coefficients: NewtonSchulzCoefficients = newtonSchulzQuintic,
): Value {
  const [matrix] = promoteFloat(m) as [Value]
  if (matrix.shape.length !== 2)
    throw new OmaiError('shape', `newtonSchulzOrthogonalise: expected a matrix, got shape [${matrix.shape.join(', ')}]`)
  if (!Number.isInteger(steps) || steps < 0)
    throw new OmaiError('value', `newtonSchulzOrthogonalise: steps must be a non-negative integer, got ${steps}`)
  if (coefficients.length !== 3 || coefficients.some((c) => !Number.isFinite(c)))
    throw new OmaiError('value', 'newtonSchulzOrthogonalise: coefficients are three finite numbers [a, b, c]')
  const [a, b, c] = coefficients
  const tall = (matrix.shape[0] ?? 0) > (matrix.shape[1] ?? 0)
  const wide = tall ? transpose(matrix) : matrix
  let x = div(wide, add(sqrt(sum(square(wide))), 1e-7))
  for (let k = 0; k < steps; k++) {
    const gram = matmul(x, transpose(x))
    x = add(mul(x, a), matmul(add(mul(gram, b), mul(matmul(gram, gram), c)), x))
  }
  return tall ? transpose(x) : x
}

/** How Muon scales the orthogonalised update of an A by B matrix. */
export type MuonScale = 'jordan' | 'moonlight'

/** Options of {@link scaleByMuon}. */
export interface ScaleByMuonOptions {
  /** Momentum on the raw gradient (default 0.95). */
  readonly momentum?: number
  /** Orthogonalise the look-ahead g + momentum m instead of m (default true). */
  readonly nesterov?: boolean
  /** Newton-Schulz iterations (default 5). */
  readonly nsSteps?: number
  /** The Newton-Schulz polynomial (default Jordan's quintic). */
  readonly coefficients?: NewtonSchulzCoefficients
  /**
   * The size of the update: 'jordan' (default) scales by max(1, A / B)^(1/2), the shape factor of the reference
   * implementation, and 'moonlight' by 0.2 max(A, B)^(1/2), which matches the root-mean-square of an AdamW update so the
   * learning rate and weight decay of AdamW carry over (Liu et al., 2025).
   */
  readonly scale?: MuonScale
}

/**
 * Muon's scaling (Jordan et al., 2024): the momentum of the gradients, a Nesterov look-ahead of it, orthogonalised by
 * the Newton-Schulz iteration and scaled by the shape factor. A leaf with more than two axes is a stack of filters: its
 * trailing axes are flattened into columns (the reference implementation's treatment of convolution kernels).
 *
 * @param options - Momentum, Nesterov, iterations, polynomial and scale.
 * @returns The transformation (positive updates: apply `scaleByLearningRate` after it).
 * @throws OmaiError with code `shape` (when updating) for a leaf of rank below 2: give vectors and scalars to Adam with `multiTransform`.
 * @concept optimisers
 * @index function Muon scaling: momentum orthogonalised by Newton-Schulz.
 * @example
 * ```ts
 * import { scaleByMuon } from 'omai-engine/optim'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * const t = scaleByMuon({ nsSteps: 20, coefficients: [1.5, -0.5, 0] })
 * const g = tensor([[2, 0], [0, 0.5]])
 * const u = toArray(t.update(g, t.init(g)).updates as never) as number[][]
 * u.map((row) => row.map((v) => Math.round(v * 1e3) / 1e3)) // => [[1, 0], [0, 1]]
 * ```
 */
export function scaleByMuon(
  options: ScaleByMuonOptions = {},
): GradientTransformation<{ readonly momentum: ParamTree }> {
  const beta = options.momentum ?? 0.95
  const nesterov = options.nesterov ?? true
  const steps = options.nsSteps ?? 5
  const coefficients = options.coefficients ?? newtonSchulzQuintic
  const scale = options.scale ?? 'jordan'
  if (!(beta >= 0 && beta < 1)) throw new OmaiError('value', `scaleByMuon: momentum must be in [0, 1), got ${beta}`)
  return {
    name: 'scaleByMuon',
    init: (params) => ({ momentum: treeZeros(params) }),
    update: (grads, state) => {
      const { leaves, def } = treeFlatten(grads)
      const previous = treeLeaves(state.momentum)
      const updates: Value[] = []
      const momenta: Value[] = []
      for (const [i, g] of leaves.entries()) {
        if (g.shape.length < 2)
          throw new OmaiError(
            'shape',
            `muon: a leaf of shape [${g.shape.join(', ')}] has no matrix to orthogonalise; give vectors and scalars to adamw with multiTransform`,
          )
        const momentum = add(mul(previous[i] as Value, beta), g)
        momenta.push(momentum)
        const [rows, cols] = [g.shape[0] ?? 1, g.shape.slice(1).reduce((p, d) => p * d, 1)]
        const direction = reshape(nesterov ? add(g, mul(momentum, beta)) : momentum, [rows, cols])
        const factor =
          scale === 'moonlight' ? 0.2 * Math.sqrt(Math.max(rows, cols)) : Math.sqrt(Math.max(1, rows / cols))
        updates.push(mul(reshape(newtonSchulzOrthogonalise(direction, steps, coefficients), g.shape), factor))
      }
      return { updates: treeUnflatten(def, updates), state: { momentum: treeUnflatten(def, momenta) } }
    },
  }
}

/** Options of {@link muon}. */
export interface MuonOptions extends ScaleByMuonOptions {
  readonly learningRate: LearningRate
  /** Decoupled weight decay (default 0). */
  readonly weightDecay?: number
}

/**
 * Muon (Jordan et al., 2024), an optimiser for the matrix parameters of a network: momentum with an orthogonalised
 * direction, so every step moves all singular directions of a weight by about the same amount, with decoupled weight
 * decay. Embeddings, output heads, vectors and scalars are left to Adam through `multiTransform`.
 *
 * @param options - Learning rate, momentum, Nesterov, iterations, polynomial, scale and weight decay.
 * @returns The optimiser.
 * @throws OmaiError with code `shape` (when updating) for a leaf of rank below 2.
 * @concept optimisers
 * @index function Muon: orthogonalised momentum for matrix parameters, with weight decay.
 * @example
 * ```ts
 * import { muon } from 'omai-engine/optim'
 * muon({ learningRate: 0.02 }).name // => 'chain(scaleByMuon, addDecayedWeights, scaleByLearningRate)'
 * ```
 */
export function muon(options: MuonOptions): GradientTransformation<unknown[]> {
  return chain(
    scaleByMuon(options),
    addDecayedWeights(options.weightDecay ?? 0),
    scaleByLearningRate(options.learningRate),
  )
}
