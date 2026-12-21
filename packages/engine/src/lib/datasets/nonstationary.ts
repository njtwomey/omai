/**
 * Nonstationary sources seen through a nonlinear mixing: the data of nonlinear independent component analysis. Each
 * source keeps one variance within a segment of time and changes it between segments, and the observations are the
 * sources passed through an invertible network (rotations with leaky rectifiers between them). The sources are the truth,
 * so what a method recovers can be compared with them.
 */

import { OmaiError } from '../base/index.ts'
import type { DatasetGenerator, NoTruthFields, RegressionData, Truth } from '../data/index.ts'
import { xy } from '../data/index.ts'
import { qr } from '../numerics/linalg/index.ts'
import { foldIn, laplace, normal, uniform } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  arange,
  cast,
  div,
  floor,
  matmul,
  maximum,
  mul,
  primalOf,
  reshape,
  type Tensor,
  take,
} from '../tensor/index.ts'
import { stamp } from './_util.ts'

/** The truth of {@link nonstationaryMixture}. */
export type NonstationaryMixtureTruth = Truth<
  {
    readonly sources: Tensor
    readonly scales: Tensor
  },
  NoTruthFields
>

/**
 * Sources whose variance changes between segments, mixed by a small invertible network. The data's `x` is the observation
 * `[n, d]` in time order and `y` the segment of each row `[n]`; the truth's `latents` hold `sources` `[n, d]` and
 * `scales` `[segments, d]`, the standard deviation of each source in each segment.
 *
 * @concept datasets
 * @reference A. Hyvarinen and H. Morioka, Unsupervised feature extraction by time-contrastive learning and nonlinear ICA
 *   (NIPS 2016).
 * @index dataset Segment-wise nonstationary sources through an invertible nonlinear mixing.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { nonstationaryMixture } from 'omai-engine/datasets'
 * const { data, truth } = generate(nonstationaryMixture, { knobs: { n: 200, segments: 10 } })
 * ;[data.x.shape, truth.latents?.['sources']?.shape] // => [[200, 2], [200, 2]]
 * ```
 */
export const nonstationaryMixture: DatasetGenerator<RegressionData, NonstationaryMixtureTruth> = {
  name: 'nonstationaryMixture',
  kind: 'regression',
  description: 'Sources whose variance changes by segment, observed through an invertible nonlinear mixing.',
  knobs: dict({
    n: int(2, 200_000, { default: 2048, label: 'samples', description: 'The number of time points.' }),
    segments: int(2, 1000, {
      default: 16,
      label: 'segments',
      description: 'The number of stretches of time, each with its own source variances.',
    }),
    nSources: int(2, 20, {
      default: 2,
      label: 'sources',
      description: 'The number of sources and of observed channels.',
    }),
    layers: int(1, 5, {
      default: 2,
      label: 'mixing layers',
      description: 'The number of rotations of the mixing; one is linear.',
    }),
    slope: real(0.05, 1, {
      default: 0.2,
      label: 'leaky slope',
      description: 'The slope of the rectifier below zero; 1 makes the mixing linear.',
    }),
  }),
  generate: (k, knobValues) => {
    const n = knobValues['n'] as number
    const segments = knobValues['segments'] as number
    const d = knobValues['nSources'] as number
    const layers = knobValues['layers'] as number
    const slope = knobValues['slope'] as number
    if (segments > n) throw new OmaiError('value', 'nonstationaryMixture: more segments than samples')
    const segment = cast(floor(div(mul(arange(n), segments), n)), 'int32') as Tensor
    const scales = uniform(foldIn(k, 0), [segments, d], { low: 0.1, high: 3 })
    const sources = mul(laplace(foldIn(k, 1), [n, d]), take(scales, segment, 0)) as Tensor
    let h: Tensor = sources
    for (let l = 0; l < layers; l++) {
      // A random rotation, which keeps the channels on one scale; the rectifier between rotations is invertible.
      const rotation = primalOf(qr(normal(foldIn(k, 2 + l), [d, d])).q) as Tensor
      if (l > 0) h = maximum(h, mul(h, slope)) as Tensor
      h = matmul(h, rotation) as Tensor
    }
    const truth = { latents: { sources, scales: reshape(scales, [segments, d]) as Tensor } } satisfies Truth
    return {
      data: xy(h, segment, stamp('nonstationaryMixture', nonstationaryMixture.description, knobValues)),
      truth,
    }
  },
}
