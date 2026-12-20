// The posterior over the first feature that a Gaussian-process estimator offers as its `model/posterior` probe: a grid
// of inputs along the first feature (padded a little beyond the data, the other features at their means), the latent
// mean and variance there and the observations. Written with tensors and shared by the estimators built after it. Not
// exported from the barrel.

import { maxOf, minOf } from '../base/index.ts'
import { type PosteriorGrid, posteriorGrid } from '../exposition/index.ts'
import { type IntSpace, int } from '../space/index.ts'
import {
  add,
  eye,
  linspace,
  mean,
  mul,
  ones,
  reshape,
  sliceAxis,
  sub,
  type Tensor,
  toArray,
  toFlat,
  type Value,
} from '../tensor/index.ts'

/** The latent mean and variance of a fitted estimator at inputs `[m, d]`, each `[m]`. */
/** The argument of a posterior grid probe, as a space: the points along the first feature, 2 to 400 (100 by default). */
export const RESOLUTION_ARG: { readonly resolution: IntSpace } = {
  resolution: int(2, 400, { default: 100, description: 'points along the first feature' }),
}

export type LatentAt = (inputs: Tensor) => { readonly mean: Value; readonly variance: Value }

/**
 * The posterior over the first feature: `resolution` inputs from a little below the data to a little above, the other
 * features at their mean, with the latent mean and variance there, and the training points.
 *
 * @param x - The training inputs `[n, d]`.
 * @param y - The training targets `[n]`.
 * @param latent - The latent mean and variance at inputs.
 * @param resolution - The number of grid points (2 to 400, default 100).
 * @returns The posterior grid record.
 */
export function posteriorOverFirstFeature(x: Tensor, y: Tensor, latent: LatentAt, resolution = 100): PosteriorGrid {
  const d = x.shape[1] ?? 1
  const m = Math.max(2, Math.min(resolution, 400))
  const first = toFlat(sliceAxis(x, 1, 0, 1))
  const lo = minOf(first)
  const hi = maxOf(first)
  const pad = 0.15 * (hi - lo || 1)
  const centre = mean(x, 0)
  const along = reshape(sub(linspace(lo - pad, hi + pad, m), sliceAxis(centre, 0, 0, 1)), [m, 1])
  const inputs = add(mul(ones([m, d]), centre), mul(along, sliceAxis(eye(d), 0, 0, 1)))
  const at = latent(inputs as Tensor)
  return posteriorGrid({
    inputs: toArray(inputs) as number[][],
    mean: Array.from(toFlat(at.mean)),
    variance: Array.from(toFlat(at.variance)),
    observed: { inputs: toArray(x) as number[][], targets: Array.from(toFlat(y)) },
  })
}
