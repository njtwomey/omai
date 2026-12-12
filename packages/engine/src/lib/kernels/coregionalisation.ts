/**
 * Kernels for several outputs that share one input space: the intrinsic coregionalisation model (ICM), in which every
 * output is a mixture of the same latent function, so k((x, p), (x', q)) = B[p, q] k(x, x') with the output
 * covariance B = W W' + diag(kappa) (rank W, plus an output-specific variance), and the linear model of
 * coregionalisation (LMC), a sum of such terms each with its own base kernel and its own B. A row is an input with the
 * index of its output as the last column, so a multi-output regression is a single-output Gaussian process on the
 * stacked rows (Alvarez, Rosasco and Lawrence 2012; Bonilla, Chai and Williams 2008).
 */

import { OmaiError } from '../base/index.ts'
import { eigvalsh } from '../numerics/linalg/index.ts'
import {
  add,
  arange,
  cast,
  concat,
  diagonal,
  expandDims,
  eye,
  matmul,
  mul,
  ones,
  primalOf,
  promoteFloat,
  repeat,
  reshape,
  round,
  sliceAxis,
  swapaxes,
  type Tensor,
  type TensorLike,
  take,
  tile,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import { defineKernel, type HyperparameterConstraint, type Kernel, type KernelParams, sumKernel } from './kernel.ts'

/** Options of {@link coregionalisationKernel}. */
export interface CoregionalisationOptions {
  /** The number of outputs P: the last input column holds an output index in 0..P-1. */
  readonly outputs: number
  /** The rank of W, so B = W W' + diag(kappa) (default 1). */
  readonly rank?: number
  /** The starting W, `[outputs, rank]` (default every entry 1 over the square root of the rank). */
  readonly w?: TensorLike
  /** The output-specific variances kappa, `[outputs]` (default 1). */
  readonly kappa?: TensorLike
  /** A fixed output covariance B, `[outputs, outputs]`, symmetric and positive semi-definite; it replaces W and kappa, which then do not exist. */
  readonly b?: TensorLike
}

/** B = W W' + diag(kappa) from the hyperparameters of a coregionalisation kernel, or the fixed B it was given. */
function outputCovariance(p: KernelParams): Value {
  if (p['b'] !== undefined) return p['b'] as Value
  const w = p['w'] as Value
  const kappa = p['kappa'] as Value
  const p0 = w.shape[0] ?? 0
  return add(matmul(w, swapaxes(w, 0, 1)), mul(eye(p0), expandDims(kappa, 0)))
}

/** The part of the input rows that is the input, and the output index of each row as integers. */
function split(x: Value, outputs: number, who: string): { input: Value; output: Tensor } {
  const columns = x.shape[1] ?? 0
  if (columns < 2)
    throw new OmaiError('shape', `${who}: rows need the input columns and the output index as the last column`)
  const index = round(sliceAxis(x, 1, columns - 1, columns))
  const values = toFlat(primalOf(index))
  if (values.some((v) => v < 0 || v >= outputs))
    throw new OmaiError('value', `${who}: output indices must be in 0..${outputs - 1}`)
  return { input: sliceAxis(x, 1, 0, columns - 1), output: cast(reshape(index, [-1]), 'int32') as Tensor }
}

/**
 * The intrinsic coregionalisation kernel, k((x, p), (x', q)) = B[p, q] k(x, x'), with B = W W' + diag(kappa) learnable
 * (or a fixed B): rows are an input followed by an output index, and the outputs share the base kernel's latent
 * function, correlated as B says. The Gram matrix of the stacked rows of P outputs at the same inputs is the Kronecker
 * product of B and the base Gram matrix. Hyperparameters `{ w, kappa, base }` (`{ b, base }` with a fixed B).
 *
 * @param base - The kernel of the inputs.
 * @param options - Outputs, rank and starting W and kappa, or a fixed B.
 * @returns The kernel on rows `[n, d + 1]`.
 * @throws OmaiError with code `value` for fewer than one output, a rank below one, W or B of the wrong shape, or a B that is not symmetric positive semi-definite.
 * @index kernel Multi-output intrinsic coregionalisation: B[p, q] times a base kernel of the inputs.
 * @example
 * ```ts
 * import { coregionalisationKernel, rbfKernel } from 'omai-engine/kernels'
 * import { toArray } from 'omai-engine/tensor'
 * const k = coregionalisationKernel(rbfKernel(), { outputs: 2, b: [[1, 0.5], [0.5, 2]] })
 * // Input 0 on output 0 against input 0 on outputs 0 and 1.
 * toArray(k.k([[0, 0]], [[0, 0], [0, 1]])) // => [[1, 0.5]]
 * ```
 */
export function coregionalisationKernel(base: Kernel, options: CoregionalisationOptions): Kernel {
  const { outputs } = options
  if (!(Number.isInteger(outputs) && outputs >= 1))
    throw new OmaiError('value', `coregionalisationKernel: outputs must be a positive integer, got ${outputs}`)
  const rank = options.rank ?? 1
  if (!(Number.isInteger(rank) && rank >= 1))
    throw new OmaiError('value', `coregionalisationKernel: rank must be a positive integer, got ${rank}`)
  const basePrefixed = Object.fromEntries(Object.entries(base.constraints).map(([path, c]) => [`base.${path}`, c]))
  let params: KernelParams
  let constraints: Record<string, HyperparameterConstraint>
  if (options.b !== undefined) {
    const b = promoteFloat(options.b)[0] as Value
    if (b.shape.length !== 2 || b.shape[0] !== outputs || b.shape[1] !== outputs)
      throw new OmaiError(
        'shape',
        `coregionalisationKernel: b must be [${outputs}, ${outputs}], got [${b.shape.join(', ')}]`,
      )
    const values = toFlat(primalOf(b))
    const asymmetry = Math.max(
      ...values.map((v, i) => Math.abs(v - (values[(i % outputs) * outputs + Math.floor(i / outputs)] ?? 0))),
    )
    const smallest = Math.min(...Array.from(toFlat(primalOf(eigvalsh(b)))))
    if (asymmetry > 1e-10 || smallest < -1e-10 * Math.max(1, ...values.map(Math.abs)))
      throw new OmaiError('domain', 'coregionalisationKernel: b must be symmetric and positive semi-definite')
    params = { b, base: base.params }
    constraints = { b: 'fixed', ...basePrefixed }
  } else {
    const w =
      options.w === undefined ? mul(ones([outputs, rank]), 1 / Math.sqrt(rank)) : (promoteFloat(options.w)[0] as Value)
    if (w.shape.length !== 2 || w.shape[0] !== outputs || w.shape[1] !== rank)
      throw new OmaiError(
        'shape',
        `coregionalisationKernel: w must be [${outputs}, ${rank}], got [${w.shape.join(', ')}]`,
      )
    const kappa = options.kappa === undefined ? ones([outputs]) : (promoteFloat(options.kappa)[0] as Value)
    if (kappa.shape.length !== 1 || kappa.shape[0] !== outputs)
      throw new OmaiError(
        'shape',
        `coregionalisationKernel: kappa must be [${outputs}], got [${kappa.shape.join(', ')}]`,
      )
    params = { w, kappa, base: base.params }
    constraints = { w: 'real', kappa: 'positive', ...basePrefixed }
  }
  return defineKernel({
    name: 'coregionalisation',
    params,
    constraints,
    stationary: false,
    ...(base.psd === 'always'
      ? { psd: 'always' as const }
      : {
          psd: 'conditional' as const,
          ...(base.psdDimension === undefined ? {} : { psdDimension: base.psdDimension }),
        }),
    config: { outputs, rank },
    parts: (p) => [base.withParams(p['base'] as KernelParams)],
    matrix: (p, x, y, parts) => {
      const a = split(x, outputs, 'coregionalisationKernel')
      const c = split(y ?? x, outputs, 'coregionalisationKernel')
      const b = take(take(outputCovariance(p), a.output, 0), c.output, 1)
      return mul((parts[0] as Kernel).k(a.input, y === undefined ? undefined : c.input), b)
    },
    diag: (p, x, parts) => {
      const a = split(x, outputs, 'coregionalisationKernel')
      return mul((parts[0] as Kernel).diag(a.input), take(diagonal(outputCovariance(p)), a.output))
    },
  })
}

/** One term of a linear model of coregionalisation: a base kernel of the inputs and the rank of its output covariance. */
export interface LmcTerm {
  readonly base: Kernel
  /** The rank of this term's W (default 1). */
  readonly rank?: number
  readonly w?: TensorLike
  readonly kappa?: TensorLike
  readonly b?: TensorLike
}

/**
 * The linear model of coregionalisation: a sum of coregionalisation kernels, one per latent function, each with its own
 * base kernel (a smooth one and a rough one, say) and its own output covariance, so outputs can share a slow trend and
 * differ in a fast component.
 *
 * @param terms - The latent functions: a base kernel and the rank (or W, kappa or fixed B) of each.
 * @param outputs - The number of outputs.
 * @returns The kernel on rows `[n, d + 1]`.
 * @throws OmaiError with code `value` for no terms, and as {@link coregionalisationKernel} for each term.
 * @index kernel Linear model of coregionalisation for multi-output Gaussian processes.
 * @example
 * ```ts
 * import { lmcKernel, rbfKernel } from 'omai-engine/kernels'
 * import { toArray } from 'omai-engine/tensor'
 * const k = lmcKernel([{ base: rbfKernel({ lengthScale: 1 }), b: [[1, 1], [1, 1]] }, { base: rbfKernel({ lengthScale: 0.1 }), b: [[0, 0], [0, 1]] }], 2)
 * toArray(k.k([[0, 1]], [[0, 0], [0, 1]])) // => [[1, 2]]
 * ```
 */
export function lmcKernel(terms: readonly LmcTerm[], outputs: number): Kernel {
  if (terms.length === 0) throw new OmaiError('value', 'lmcKernel needs at least one term')
  return sumKernel(
    ...terms.map((t) =>
      coregionalisationKernel(t.base, {
        outputs,
        ...(t.rank === undefined ? {} : { rank: t.rank }),
        ...(t.w === undefined ? {} : { w: t.w }),
        ...(t.kappa === undefined ? {} : { kappa: t.kappa }),
        ...(t.b === undefined ? {} : { b: t.b }),
      }),
    ),
  )
}

/**
 * The stacked rows of a multi-output problem observed at the same inputs: every input once per output, output by
 * output, with the output index as the last column, which is the input of {@link coregionalisationKernel}. The targets
 * of the outputs stack in the same order (output 0 first).
 *
 * @param x - Inputs `[n, d]`.
 * @param outputs - The number of outputs P.
 * @returns Rows `[n P, d + 1]`.
 * @index function Stacked input rows of a multi-output problem.
 * @example
 * ```ts
 * import { multiOutputInputs } from 'omai-engine/kernels'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(multiOutputInputs([[0.5], [1.5]], 2)) // => [[0.5, 0], [1.5, 0], [0.5, 1], [1.5, 1]]
 * ```
 */
export function multiOutputInputs(x: TensorLike, outputs: number): Value {
  const [v] = promoteFloat(x) as [Value]
  const n = v.shape[0] ?? 0
  const index = reshape(repeat(arange(outputs), n), [n * outputs, 1])
  return concat([tile(v, [outputs, 1]), cast(index, 'float64')], 1)
}
