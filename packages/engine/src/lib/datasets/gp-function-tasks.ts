/**
 * Functions drawn from a Gaussian process, the standard benchmark of neural processes (Garnelo et al., 2018; Kim et al.,
 * 2019): each draw is one task, a function f from the prior of a kernel observed at random inputs with Gaussian noise.
 * The draw carries the noiseless function values too, and the exact posterior given any subset of the points is the
 * Bayes-optimal predictor to compare a trained model with.
 */

import { OmaiError } from '../base/index.ts'
import { gram, type Kernel, rbfKernel } from '../kernels/index.ts'
import { choleskyJitter } from '../numerics/linalg/index.ts'
import { foldIn, type Key, normal, uniform } from '../random/index.ts'
import { add, asTensor, matmul, mul, reshape, type Tensor, type TensorLike } from '../tensor/index.ts'

/** The options of {@link gpFunctionTasks}. */
export interface GpFunctionTaskOptions {
  /** The covariance of the functions (default an RBF kernel with length scale 1 and unit variance). */
  readonly kernel?: Kernel
  /** The standard deviation of the noise added to the observations (default 0.05). */
  readonly noise?: number
  /** The interval the inputs are uniform on (default [-2, 2]). */
  readonly range?: readonly [number, number]
  /** The number of points of a task (default 24). */
  readonly n?: number
  /** The input dimension; every coordinate is uniform on `range` (default 1). */
  readonly dim?: number
}

/** One draw: the inputs, the noisy observations and the function the observations are of. */
export interface GpTask {
  /** The inputs `[n, dim]`. */
  readonly x: Tensor
  /** The observations `[n, 1]`. */
  readonly y: Tensor
  /** The noiseless function values `[n, 1]`. */
  readonly f: Tensor
}

/** A distribution over functions from a Gaussian process. */
export interface GpFunctionTasks {
  readonly kernel: Kernel
  readonly noise: number
  readonly range: readonly [number, number]
  readonly n: number
  readonly dim: number
  /**
   * One task from a key: the function at `n` random inputs, or at the given inputs `at` `[m, dim]`, plus noise.
   */
  sample(key: Key, options?: { readonly at?: TensorLike }): GpTask
}

/**
 * Functions drawn from a Gaussian-process prior, observed with noise at random inputs: the task distribution of neural
 * processes. The draw is `f = L z` for the Cholesky factor `L` of the kernel's Gram matrix (a small jitter added for a
 * smooth kernel) and a standard normal `z`.
 *
 * @param options - The kernel, the noise, the input range, the number of points and the input dimension.
 * @returns The distribution: its `sample`.
 * @throws OmaiError with code `value` for a negative noise, an empty range or fewer than one point.
 * @concept meta-learning
 * @index dataset Functions drawn from a Gaussian-process prior, the neural-process benchmark.
 * @example
 * ```ts
 * import { gpFunctionTasks } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * const task = gpFunctionTasks({ n: 10 }).sample(key(0))
 * [task.x.shape, task.y.shape] // => [[10, 1], [10, 1]]
 * ```
 */
export function gpFunctionTasks(options: GpFunctionTaskOptions = {}): GpFunctionTasks {
  const kernel = options.kernel ?? rbfKernel({ lengthScale: 1 })
  const noise = options.noise ?? 0.05
  const range = options.range ?? ([-2, 2] as const)
  const n = options.n ?? 24
  const dim = options.dim ?? 1
  if (!(noise >= 0)) throw new OmaiError('value', 'gpFunctionTasks: the noise must be non-negative')
  if (!(range[1] > range[0])) throw new OmaiError('value', 'gpFunctionTasks: the range must have positive width')
  if (!(Number.isInteger(n) && n >= 1 && Number.isInteger(dim) && dim >= 1)) {
    throw new OmaiError('value', 'gpFunctionTasks: n and dim must be positive integers')
  }
  return {
    kernel,
    noise,
    range,
    n,
    dim,
    sample: (key, sampleOptions = {}) => {
      const x =
        sampleOptions.at === undefined
          ? (uniform(foldIn(key, 0), [n, dim], { low: range[0], high: range[1] }) as Tensor)
          : (asTensor(sampleOptions.at) as Tensor)
      const m = x.shape[0] ?? 0
      const { l } = choleskyJitter(gram(kernel, x))
      const f = matmul(l, normal(foldIn(key, 1), [m, 1])) as Tensor
      const y = noise === 0 ? f : (add(f, mul(normal(foldIn(key, 2), [m, 1]), noise)) as Tensor)
      return { x, y: reshape(y, [m, 1]) as Tensor, f }
    },
  }
}
