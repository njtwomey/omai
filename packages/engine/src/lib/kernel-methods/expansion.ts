/**
 * A kernel expansion `f_o(x) = b_o + sum_j c_jo k(x, z_j)` as the steps of a query chain: the rows checked, their kernel
 * values with the rows the model keeps, the value of each output and what each kept row adds to it. The kernel
 * estimators, and the support vector machines, build their query channels on it.
 */

import { type MatrixView, matrixView } from '../estimator/index.ts'
import { type KernelChoice, kernelMatrix, type ResolvedKernel } from '../kernels/index.ts'
import { fromStorage, type Tensor, type TensorLike } from '../tensor/index.ts'
import type { Step, Steps } from '../trace/index.ts'

/** A fitted expansion `f_o(x) = b_o + sum_j c_jo k(x, z_j)`. */
export interface KernelExpansion {
  readonly who: string
  readonly options: Pick<KernelChoice, 'kernel'>
  readonly kernel: ResolvedKernel
  /** The number of features of a query; any when the model kept no row to tell it. */
  readonly d: number | undefined
  /** The rows kept `[m][d]`. */
  readonly centres: number[][]
  /** The coefficients `c_jo`, row-major `[m * outputs]`. */
  readonly coef: ArrayLike<number>
  /** The intercept of each output (its length is the number of outputs). */
  readonly intercept: ArrayLike<number>
}

/** The steps of an expansion over one input; values are plain arrays for the verbs, tensors for the channels. */
export interface ExpansionSteps {
  readonly rows: Step<MatrixView>
  /** The kernel values `[n * m]`. */
  readonly cross: Step<Float64Array>
  /** The outputs `[n * outputs]`. */
  readonly values: Step<Float64Array>
  /** The kernel values `[queries, support]`. */
  readonly kernel: Step<Tensor<'float64'>>
  /** What each kept row adds, `[queries, support]`, or `[queries, support, outputs]` with `split`. */
  readonly support: Step<Tensor<'float64'>>
}

/**
 * The steps of an expansion at `x`.
 *
 * @param x - The queries.
 * @param step - The maker of steps.
 * @param e - The expansion.
 * @param split - Keep the outputs as the last axis of `support`.
 * @returns The steps.
 * @example
 * ```ts
 * import { expansionSteps } from 'omai-engine/kernel-methods'
 * import { steps } from 'omai-engine/trace'
 * const kernel = { kernel: 'linear', gamma: 1, degree: 3, coef0: 1 } as const
 * const e = { who: 'sum', options: kernel, kernel, d: 1, centres: [[1], [2]], coef: [1, 1], intercept: [0] }
 * Array.from(expansionSteps([[3]], steps(), e, false).values()) // => [9]
 * ```
 */
export function expansionSteps(x: TensorLike, step: Steps, e: KernelExpansion, split: boolean): ExpansionSteps {
  const m = e.centres.length
  const k = e.intercept.length
  const rows = step('rows', () => matrixView(x, e.who, e.d === undefined ? {} : { nFeatures: e.d }))
  const cross = step('kernel', () => {
    rows()
    return m === 0 ? new Float64Array(0) : kernelMatrix(e.options, e.kernel, x, e.centres)
  })
  const values = step('score', () => {
    const { n } = rows()
    const c = cross()
    const out = new Float64Array(n * k)
    for (let i = 0; i < n; i++)
      for (let o = 0; o < k; o++) {
        let s = e.intercept[o] ?? 0
        for (let j = 0; j < m; j++) s += (c[i * m + j] ?? 0) * (e.coef[j * k + o] ?? 0)
        out[i * k + o] = s
      }
    return out
  })
  const kernel = step('query/kernel', () => fromStorage(cross(), [rows().n, m], 'float64') as Tensor<'float64'>)
  const support = step('query/support', () => {
    const { n } = rows()
    const c = cross()
    const out = new Float64Array(n * m * k)
    for (let i = 0; i < n; i++)
      for (let j = 0; j < m; j++)
        for (let o = 0; o < k; o++) out[(i * m + j) * k + o] = (c[i * m + j] ?? 0) * (e.coef[j * k + o] ?? 0)
    return fromStorage(out, split ? [n, m, k] : [n, m], 'float64') as Tensor<'float64'>
  })
  return { rows, cross, values, kernel, support }
}
