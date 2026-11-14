/**
 * What the target files share: a Gaussian density written as a model (a latent vector with a known covariance, whose marginals
 * and whose mean-field optimum are closed forms), the oracles of its coordinates, and the exact amount by which a mean-field
 * fit is too narrow on it. Written with tensor operations; the names of the coordinates are the only list built by hand.
 */

import { inv } from '../../../../numerics/linalg/index.ts'
import type { Key } from '../../../../random/index.ts'
import {
  abs,
  add,
  arange,
  diagonal,
  div,
  eye,
  item,
  matmul,
  max,
  min,
  mul,
  ones,
  pow,
  reshape,
  sqrt,
  sub,
  type Tensor,
  toFlat,
  transpose,
  type Value,
  zeros,
} from '../../../../tensor/index.ts'
import { dists as d, defineModel } from '../../../model/index.ts'
import type { BenchmarkData, BenchmarkModel } from '../../../models/benchmark.ts'
import { defineBenchmark } from '../../../models/benchmark.ts'
import { mixtureOracle } from '../../../models/truth.ts'
import type { MarginalOracle } from '../../../validation/index.ts'
import type { ViFamily } from '../vi-settings.ts'
import type { ViExpectation } from '../vi-target-types.ts'

/** The data of a target with no data: nothing, and the parameters that define it. */
export const noData = (generating: BenchmarkData['generating']): BenchmarkData => ({ data: {}, generating })

/**
 * The names `name[0]` to `name[n - 1]` of the coordinates of a vector site.
 *
 * @param name - The site.
 * @param n - The number of coordinates.
 * @returns The names.
 */
export const coordinates = (name: string, n: number): readonly string[] => toFlat(arange(n)).map((i) => `${name}[${i}]`)

/**
 * The covariance with equal correlation `rho` between every pair and unit variances.
 *
 * @param n - The dimension.
 * @param rho - The correlation.
 * @returns The `n x n` matrix.
 */
export const equicorrelation = (n: number, rho: number): Tensor =>
  add(mul(eye(n), 1 - rho), mul(ones([n, n]), rho)) as Tensor

/**
 * The covariance of a stationary first-order autoregression with unit variance: `rho` to the distance between the coordinates.
 *
 * @param n - The dimension.
 * @param rho - The lag-one correlation.
 * @returns The `n x n` matrix.
 */
export function autoregressiveCovariance(n: number, rho: number): Tensor {
  const lag = abs(sub(reshape(arange(n), [n, 1]), arange(n)))
  return pow(rho, lag) as Tensor
}

/**
 * The Gaussian posterior of Bayesian linear regression with known noise and independent normal priors on the weights: the
 * covariance `(X^T X / s^2 + I / t^2)^-1` and the mean `covariance X^T y / s^2`.
 *
 * @param X - The design, one row per observation.
 * @param y - The responses.
 * @param noise - The known noise sd `s`.
 * @param priorSd - The prior sd `t` of every weight.
 * @returns The posterior covariance and mean.
 */
export function gaussianRegressionPosterior(
  X: number[][],
  y: number[],
  noise: number,
  priorSd: number,
): { readonly covariance: Value; readonly mean: Value } {
  const Xt = transpose(X as never)
  const size = X[0]?.length ?? 0
  const precision = add(div(matmul(Xt, X), noise ** 2), mul(eye(size), 1 / priorSd ** 2))
  const covariance = inv(precision)
  return { covariance, mean: matmul(covariance, div(matmul(Xt, y), noise ** 2)) }
}

/**
 * The ratio of the standard deviation of the optimal mean-field Gaussian to that of the marginal, for each coordinate of a
 * Gaussian with this covariance: the mean-field optimum has the mean of the target and the precision `Lambda_ii` on the
 * diagonal (Bishop 2006, section 10.1.2), so its sd is `1 / sqrt(Lambda_ii)`.
 *
 * @param covariance - The covariance of the target.
 * @returns The smallest and the largest ratio over the coordinates.
 */
export function meanFieldSdRatio(covariance: Value): { readonly min: number; readonly max: number } {
  const ratio = div(1, sqrt(mul(diagonal(inv(covariance)), diagonal(covariance))))
  return { min: item(min(ratio)), max: item(max(ratio)) }
}

/**
 * The marginal oracles of a Gaussian vector `name`: coordinate `i` is normal with the square root of the diagonal of the
 * covariance as its sd.
 *
 * @param name - The site.
 * @param covariance - The covariance.
 * @param mean - The mean (default zero).
 * @returns The oracles by coordinate name.
 */
export function gaussianOracles(name: string, covariance: Value, mean?: Value): Record<string, MarginalOracle> {
  const sd = toFlat(sqrt(diagonal(covariance)))
  const m = mean === undefined ? toFlat(zeros([sd.length])) : toFlat(mean)
  return Object.fromEntries(
    coordinates(name, sd.length).map((q, i) => [q, mixtureOracle(q, [{ weight: 1, mean: m[i] ?? 0, sd: sd[i] ?? 1 }])]),
  )
}

/**
 * A zero-mean Gaussian density as a benchmark model with no data: one latent vector `x` with the covariance, and the exact
 * marginals as its truth.
 *
 * @param parts - The name, title, description, tags and the covariance.
 * @returns The model.
 */
export function gaussianDensity(parts: {
  readonly name: string
  readonly title: string
  readonly description: string
  readonly tags: readonly string[]
  readonly covariance: Tensor
}): BenchmarkModel {
  const size = parts.covariance.shape[0] ?? 1
  return defineBenchmark({
    name: parts.name,
    title: parts.title,
    description: parts.description,
    tags: parts.tags,
    references: [
      'Bishop (2006), Pattern Recognition and Machine Learning, section 10.1.2 (a correlated Gaussian, factorised)',
    ],
    target: 'density',
    definition: defineModel(parts.name, (m) => {
      m.latent('x', d.multivariateNormal(zeros([size]), { covariance: parts.covariance }), {
        doc: 'the Gaussian vector',
      })
    }),
    generate: (_key: Key) => noData({ dimension: size }),
    truth: () => ({
      kind: 'exact',
      source: `each coordinate is normal with the square root of the diagonal of the covariance as its sd (${size} coordinates): the marginals of a Gaussian are closed forms`,
      marginals: gaussianOracles('x', parts.covariance),
    }),
    plans: () => [],
  })
}

/**
 * The expectation of a Gaussian target for the settings that fit independent coordinates: the mean is right and every sd is the
 * exact fraction of the marginal's that {@link meanFieldSdRatio} gives, so some quantity is narrower than the target by a stated
 * amount and none is narrower than a bit more than half of that amount.
 *
 * @param covariance - The covariance of the target.
 * @param why - What makes the dependence unrepresentable here.
 * @param families - The families it applies to (default the mean-field guide and the mixture of diagonal Gaussians).
 * @param meanErrorBelow - The largest mean error the fit may have and still be the declared one (default 0.4; the largest of many coordinates is larger).
 * @returns The expectation.
 */
export function meanFieldNarrow(
  covariance: Value,
  why: string,
  families: readonly ViFamily[] = ['mean-field', 'mixture'],
  meanErrorBelow = 0.4,
): ViExpectation {
  const ratio = meanFieldSdRatio(covariance)
  return {
    settings: { families },
    deviation: {
      shows: { sdRatioBelow: Math.min(0.9, ratio.min + 0.3) },
      within: { meanErrorBelow, sdRatioFloor: ratio.min * 0.6 },
    },
    reason: `a mean-field fit of a Gaussian has its mean and the precision on the diagonal of the target's, so its sd is ${ratio.min.toFixed(2)} to ${ratio.max.toFixed(2)} of the marginal's (Bishop 2006, section 10.1.2): ${why}`,
  }
}
