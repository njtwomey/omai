/**
 * A conditional Gaussian mixture from paired samples by kernel weighting (Nadaraya and Watson 1964): the distribution of
 * `y` given `x` is the mixture of the observed `y`s, each a Gaussian of a fixed spread, with weights that decay with the
 * distance of its `x` from the query. The result is a `GaussianMixtureTruth`, so its noised score is exact at every level
 * of a diffusion schedule: an exact conditional denoiser that stands in for a trained diffusion policy, while its mean is
 * the policy a network trained with squared error would converge to.
 */

import { OmaiError } from '../base/index.ts'
import {
  asTensor,
  exp,
  min,
  mul,
  square,
  sub,
  sum,
  type TensorLike,
  take,
  tensor,
  toArray,
  toFlat,
  toVector,
} from '../tensor/index.ts'
import { type GaussianMixtureTruth, gaussianMixtureTruth } from './diffusion-models.ts'

/** Options of {@link kernelConditionalMixture}. */
export interface KernelConditionalOptions {
  /** The bandwidth `h` of the Gaussian kernel `exp(-|x_i - x|^2 / (2 h^2))` on the conditioning variable. */
  readonly bandwidth: number
  /** Keep only this many components, those with the largest weights (default all). */
  readonly neighbours?: number
  /** The standard deviation of every component around its observed `y`. */
  readonly std: number
}

/** The conditional mixture of {@link kernelConditionalMixture}: a Gaussian mixture truth that also exposes its components. */
export interface KernelConditionalMixture extends GaussianMixtureTruth {
  /** The component means: the observed `y`s that were kept, `[K][D]`. */
  readonly means: number[][]
  /** Their weights, summing to one. */
  readonly weights: number[]
  /** The mean of the mixture, `sum w_k y_k`: the Nadaraya-Watson regression of `y` on `x`. */
  mean(): number[]
}

/** Components lighter than this share of the heaviest one are dropped (their kernel weight underflows anyway). */
const NEGLIGIBLE = 1e-12

/**
 * The distribution of `y` given `x` as a Gaussian mixture, from pairs `(x_i, y_i)`: component `i` has mean `y_i`, standard
 * deviation `std` and weight proportional to `exp(-|x_i - x|^2 / (2 bandwidth^2))` (computed relative to the nearest, so a
 * query far from every sample still has a distribution). With `neighbours` only the heaviest components are kept.
 *
 * @param pairs - The samples: conditioning variable `x` and outcome `y` of each.
 * @param x - The query.
 * @param options - Kernel bandwidth, the number of components to keep and their spread.
 * @returns The mixture: a `GaussianMixtureTruth` with its `means`, `weights` and `mean()`.
 * @throws OmaiError with code `value` for no pairs, a non-positive bandwidth, spread or neighbour count, and `shape` for pairs or a query of different dimensions.
 * @concept diffusion-models
 * @index function Kernel-weighted Gaussian mixture of y given x from pairs: an exact conditional denoiser.
 * @example
 * ```ts
 * import { kernelConditionalMixture } from 'omai-engine/stochastic'
 * const pairs = [{ x: [0], y: [-1] }, { x: [0], y: [1] }, { x: [5], y: [3] }]
 * const m = kernelConditionalMixture(pairs, [0], { bandwidth: 1, neighbours: 2, std: 0.1 })
 * [m.means, m.weights.map((w) => Math.round(w * 1e6) / 1e6), m.mean()] // => [[[-1], [1]], [0.5, 0.5], [0]]
 * ```
 */
export function kernelConditionalMixture(
  pairs: readonly { readonly x: readonly number[]; readonly y: readonly number[] }[],
  x: TensorLike,
  options: KernelConditionalOptions,
): KernelConditionalMixture {
  const xFlat = toVector(x, 'kernelConditionalMixture')
  const { bandwidth, std } = options
  if (pairs.length === 0) throw new OmaiError('value', 'kernelConditionalMixture: need at least one pair')
  if (!(bandwidth > 0) || !(std > 0))
    throw new OmaiError('value', 'kernelConditionalMixture: bandwidth and std must be positive')
  const keep = options.neighbours ?? pairs.length
  if (!(Number.isInteger(keep) && keep >= 1))
    throw new OmaiError('value', 'kernelConditionalMixture: neighbours must be a positive integer')
  const dx = xFlat.length
  const dy = pairs[0]?.y.length ?? 0
  if (pairs.some((p) => p.x.length !== dx || p.y.length !== dy) || dy === 0)
    throw new OmaiError(
      'shape',
      'kernelConditionalMixture: every pair needs the dimensions of the query and of the first y',
    )
  // Kernel weights relative to the nearest sample: exp(-(d2 - min d2) / (2 h^2)).
  const d2 = sum(square(sub(tensor(pairs.map((p) => [...p.x])), asTensor([...xFlat]))), -1)
  const relative = toFlat(exp(mul(sub(d2, min(d2)), -1 / (2 * bandwidth * bandwidth))))
  const order = relative
    .map((w, i) => [w, i] as const)
    .filter(([w]) => w > NEGLIGIBLE)
    .sort((a, b) => b[0] - a[0] || a[1] - b[1])
    .slice(0, keep)
  const total = order.reduce((acc, [w]) => acc + w, 0)
  const weights = order.map(([w]) => w / total)
  const means = toArray(
    take(
      tensor(pairs.map((p) => [...p.y])),
      order.map(([, i]) => i),
      0,
    ),
  ) as number[][]
  const truth = gaussianMixtureTruth({ means, stds: std, weights })
  return {
    ...truth,
    means,
    weights,
    mean: () => means[0]?.map((_, d) => means.reduce((acc, m, k) => acc + (weights[k] ?? 0) * (m[d] ?? 0), 0)) ?? [],
  }
}
