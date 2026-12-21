/**
 * What a quantile regression model hands over, with its calibration known: the predicted conditional quantiles at several
 * levels for data whose true conditional distribution is known, the predictions too narrow or too wide and shifted by
 * chosen amounts, so that the true coverage of every level is an exact number to compare a calibration check, a conformal
 * correction or a recalibration against.
 */

import { type DatasetGenerator, generate, type RegressionData, type Truth, xy } from '../data/index.ts'
import { foldIn } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  div,
  mul,
  reshape,
  sub,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import { stamp } from './_util.ts'
import { noiseDistribution, quantileCurves } from './regression-curves.ts'

/** The truth of {@link quantileModelOutputs}. */
export type QuantileModelOutputsTruth = Truth<
  {
    readonly covariate: Tensor
  },
  {
    readonly levels: Tensor
    readonly trueQuantiles: Tensor
    readonly coverage: Tensor
    readonly quantileAt: (x: Value, level: TensorLike) => Value
    readonly recalibrated: (target: TensorLike) => Value
    readonly noise: string
    readonly width: number
    readonly bias: number
  }
>

/**
 * The outputs of a quantile model with known calibration. The data are those of `quantileCurves` (`y = f(x) + s(x) e` on
 * [0, 10], `e` Gaussian, Laplace, Student t or Gumbel with unit variance), and the model predicts, at each of `levels`
 * levels `tau` equally spaced in (0, 1), the quantile `f(x) + s(x) (bias + width F^-1(tau))`: `width` 1 and `bias` 0 is the
 * true quantile, a smaller width makes the model overconfident (its intervals too narrow), a larger one underconfident, and
 * a bias shifts it. `x` is the predicted quantiles `[n, levels]` and `y` the outcomes. The coverage of the level `tau` is
 * the same at every input, `F(bias + width F^-1(tau))`, and the truth has it for every level (`coverage`), the true
 * quantiles (`trueQuantiles`), the covariates (`latents.covariate`), `quantileAt(x, level)` (the model's quantile at any
 * level and input), and `recalibrated(target)`, the level to ask of the model so that its quantile covers `target`.
 *
 * @index dataset Quantile predictions of a miscalibrated model with known true coverage.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { quantileModelOutputs } from 'omai-engine/datasets'
 * generate(quantileModelOutputs, { knobs: { n: 20, levels: 3 } }).data.x.shape // => [20, 3]
 * ```
 */
export const quantileModelOutputs: DatasetGenerator<RegressionData, QuantileModelOutputsTruth> = {
  name: 'quantileModelOutputs',
  kind: 'regression',
  description:
    'The quantiles a model predicts at several levels, too narrow, too wide or biased, with their true coverage.',
  knobs: dict({
    n: int(2, 100_000, { default: 500, label: 'samples', description: 'The number of rows.' }),
    levels: int(1, 49, {
      default: 9,
      label: 'quantile levels',
      description: 'The number of levels, equally spaced in (0, 1): 9 gives the deciles.',
    }),
    noise: choice(['gaussian', 'laplace', 'student-t', 'gumbel'], {
      default: 'gaussian',
      label: 'noise distribution',
      description: 'The distribution of the noise around the curve, standardised to unit variance.',
    }),
    width: real(0.1, 10, {
      default: 0.6,
      label: 'width of the predictions',
      description: 'The model’s spread as a multiple of the true one: below 1 overconfident, above 1 underconfident.',
    }),
    bias: real(-3, 3, {
      default: 0,
      label: 'bias',
      description: 'The shift of the model’s quantiles, in units of the noise standard deviation.',
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const count = knobs['levels'] as number
    const noise = knobs['noise'] as string
    const width = knobs['width'] as number
    const bias = knobs['bias'] as number
    const base = generate(quantileCurves, { key: foldIn(k, 0), knobs: { n, noise } })
    const curve = base.truth.regressionFunction as (x: Value) => Value
    const spread = base.truth.extra?.['scale'] as (x: Value) => Value
    const dist = noiseDistribution(noise)
    const levels = div(arange(1, count + 1), count + 1)
    const standard = dist.ppf(levels)
    const modelled = add(mul(standard, width), bias)
    const centre = reshape(curve(base.data.x), [n, 1])
    const scale = reshape(spread(base.data.x), [n, 1])
    const predicted = add(centre, mul(scale, reshape(modelled, [1, count]))) as Tensor
    return {
      data: xy(predicted, base.data.y, {
        ...stamp('quantileModelOutputs', quantileModelOutputs.description, knobs),
        featureNames: toFlat(levels).map((tau) => `q${Math.round(tau * 1000) / 1000}`),
        targetNames: ['y'],
      }),
      truth: {
        latents: { covariate: base.data.x },
        ...(base.truth.quantile === undefined ? {} : { quantile: base.truth.quantile }),
        extra: {
          levels: levels as Tensor,
          trueQuantiles: add(centre, mul(scale, reshape(standard, [1, count]))) as Tensor,
          coverage: dist.cdf(modelled) as Tensor,
          quantileAt: (x: Value, level: TensorLike): Value =>
            add(curve(x), mul(spread(x), add(mul(dist.ppf(level), width), bias))),
          recalibrated: (target: TensorLike): Value => dist.cdf(div(sub(dist.ppf(target), bias), width)),
          noise,
          width,
          bias,
        },
      },
    }
  },
}
