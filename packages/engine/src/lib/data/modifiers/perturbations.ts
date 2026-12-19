/**
 * Modifiers that disturb the features of a dataset in a known way: a fixed linear map of the features (their truth is
 * pushed through the inverse, so it stays exact), Gaussian jitter of the inputs and dropout of feature values. The
 * jitter and the dropout keep the clean features in the truth, and the truth's functions stay those of the clean
 * features. Each comes as a function and as a recipe modifier.
 *
 * @index function Linear-map, input-jitter and feature-dropout modifiers.
 */

import { OmaiError } from '../../base/index.ts'
import { inv, slogdet } from '../../numerics/linalg/index.ts'
import { foldIn, type Key, uniform } from '../../random/index.ts'
import { bool, dict, real } from '../../space/index.ts'
import {
  add,
  asTensor,
  full,
  item,
  less,
  matmul,
  minimum,
  mul,
  oneHot,
  reshape,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  transpose,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'
import type { Generated } from '../generator.ts'
import type { Modifier } from '../recipes.ts'
import type { TabularData } from '../schema/tabular.ts'
import { columnsOf, mapColumns, reparameterised, requireTabular, withoutProgram } from './_shared.ts'
import { withJitter } from './augment.ts'

/** Options of {@link withLinearTransform}. */
export interface LinearTransformOptions {
  /** The invertible matrix `M`, square with a side of the number of columns it acts on. */
  readonly matrix: TensorLike
  /** A shift `b` added after the map, one value per column it acts on (default none). */
  readonly offset?: TensorLike
  /** The columns to map (default all). */
  readonly columns?: readonly number[]
}

/**
 * Map the features by a fixed invertible linear map, `x' = M x + b` for each row. The truth is pushed through the
 * inverse (the regression function, posterior and quantiles are composed with it, and the log density gains the
 * constant `-log |det M|`), so it stays exact for the transformed features. It is the data of whitening, PCA,
 * feature scaling and invariance to rotation or shear.
 *
 * @param input - Data with a feature matrix and its truth.
 * @param options - The matrix, the shift and the columns.
 * @returns The transformed data; `truth.latents.untransformed` keeps the original features and `truth.extra.linearTransform` the map.
 * @throws OmaiError with code `value` for a matrix that is not square, does not fit the columns or is singular.
 * @index function Map the features by an invertible linear map, keeping the truth exact.
 * @example
 * ```ts
 * import { asGenerated, xy } from 'omai-engine/data'
 * import { withLinearTransform } from 'omai-engine/data'
 * import { toFlat } from 'omai-engine/tensor'
 * const g = withLinearTransform(asGenerated(xy([[1, 2]], [0])), { matrix: [[2, 0], [1, 1]] })
 * toFlat(g.data.x) // => [2, 3]
 * ```
 */
export function withLinearTransform<D extends TabularData>(
  input: Generated<D>,
  options: LinearTransformOptions,
): Generated<D> {
  const { data, truth } = requireTabular(input, 'withLinearTransform') as Generated<D>
  const d = data.x.shape[1] ?? 1
  const cols = columnsOf(options.columns, d, 'withLinearTransform')
  const k = cols.length
  const m = asTensor(options.matrix)
  if (m.shape.length !== 2 || m.shape[0] !== k || m.shape[1] !== k)
    throw new OmaiError(
      'shape',
      `withLinearTransform: the matrix must be [${k}, ${k}] for ${k} columns, got [${m.shape}]`,
    )
  const sign = item(slogdet(m).sign)
  if (sign === 0) throw new OmaiError('value', 'withLinearTransform: the matrix is singular')
  const logAbsDet = item(slogdet(m).logabsdet)
  const b = options.offset === undefined ? zeros([k]) : asTensor(options.offset)
  if (b.shape.length !== 1 || b.shape[0] !== k)
    throw new OmaiError('shape', `withLinearTransform: the offset needs ${k} values`)
  const mInverseT = transpose(inv(m))
  const x2 = mapColumns(data.x, cols, (block) => add(matmul(block, transpose(m)), b)) as Tensor
  const inverseX = (v: Value): Value => mapColumns(v, cols, (block) => matmul(sub(block, b), mInverseT))
  const logDet = (v: Value): Value => full([v.shape[0] ?? 0], -logAbsDet)
  return {
    data: { ...data, x: x2 },
    truth: reparameterised(truth, inverseX, logDet, data.x, {
      linearTransform: { matrix: m, offset: b, columns: cols },
    }),
  }
}

/** Options of {@link withInputJitter}. */
export interface InputJitterOptions {
  /** The standard deviation of the Gaussian noise added to each value. */
  readonly scale: number
  /** The columns to jitter (default all). */
  readonly columns?: readonly number[]
  readonly key: Key
}

/**
 * Add independent Gaussian noise to the features, `x' = x + scale * z`, the errors-in-variables setting in which a
 * model sees noisy inputs while the target depends on the clean ones. The truth keeps the clean features
 * (`truth.latents.cleanX`) and its functions are those of the clean features, so the best prediction from the jittered
 * ones is worse than they say, by an amount the jitter sets. The noise is {@link withJitter}'s with an absolute deviation
 * (`sd: scale`); this modifier adds the errors-in-variables truth.
 *
 * @param input - Data with a feature matrix and its truth.
 * @param options - The noise scale, the columns and the key.
 * @returns The data with jittered features; `truth.extra.inputJitter` has the scale and columns.
 * @throws OmaiError with code `value` for a negative scale.
 * @index function Add Gaussian noise to the input features, keeping the clean ones in the truth.
 * @example
 * ```ts
 * import { asGenerated, withInputJitter, xy } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * const g = withInputJitter(asGenerated(xy([[1, 2]], [0])), { scale: 0, key: key(0) })
 * toFlat(g.data.x) // => [1, 2]
 * ```
 */
export function withInputJitter<D extends TabularData>(input: Generated<D>, options: InputJitterOptions): Generated<D> {
  const { data, truth } = requireTabular(input, 'withInputJitter') as Generated<D>
  if (!(options.scale >= 0)) throw new OmaiError('value', 'withInputJitter: scale must be at least 0')
  const d = data.x.shape[1] ?? 1
  const cols = columnsOf(options.columns, d, 'withInputJitter')
  // The noise is withJitter's, with an absolute deviation; what differs is the truth, which keeps the clean features.
  const jittered = withJitter({ data, truth }, { sd: options.scale, columns: cols, key: options.key })
  return {
    data: { ...data, x: jittered.data.x },
    truth: {
      ...withoutProgram(truth),
      latents: { ...(truth.latents ?? {}), cleanX: data.x },
      extra: { ...(truth.extra ?? {}), inputJitter: { scale: options.scale, columns: cols } },
    },
  }
}

/** Options of {@link withFeatureDropout}. */
export interface FeatureDropoutOptions {
  /** The chance that a value is set to zero (default 0.2). */
  readonly rate?: number
  /** The columns that lose values (default all). */
  readonly columns?: readonly number[]
  /** Divide the values that stay by `1 - rate`, as dropout in a network does (default false). */
  readonly rescale?: boolean
  readonly key: Key
}

/**
 * Set feature values to zero independently with probability `rate` (the dropout of a network, applied to the data),
 * optionally scaling the rest by `1 / (1 - rate)` so that the mean is kept. Unlike `withMissing` the value is not
 * marked missing and the chance does not depend on anything. The truth keeps the clean features and the mask
 * (`truth.latents.cleanX`, `truth.latents.dropped`, 1 where a value was set to zero), and its functions are those of the
 * clean features.
 *
 * @param input - Data with a feature matrix and its truth.
 * @param options - The rate, the columns, the rescaling and the key.
 * @returns The data with dropped values; `truth.extra.featureDropout` has the rate and columns.
 * @throws OmaiError with code `value` for a rate outside [0, 1], or a rate of 1 with rescaling.
 * @index function Set feature values to zero at random, as dropout, keeping the mask in the truth.
 * @example
 * ```ts
 * import { asGenerated, withFeatureDropout, xy } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * const g = withFeatureDropout(asGenerated(xy([[1, 2]], [0])), { rate: 1, key: key(0) })
 * toFlat(g.data.x) // => [0, 0]
 * ```
 */
export function withFeatureDropout<D extends TabularData>(
  input: Generated<D>,
  options: FeatureDropoutOptions,
): Generated<D> {
  const { data, truth } = requireTabular(input, 'withFeatureDropout') as Generated<D>
  const rate = options.rate ?? 0.2
  if (!(rate >= 0 && rate <= 1)) throw new OmaiError('value', 'withFeatureDropout: rate must be in [0, 1]')
  if (options.rescale === true && rate === 1)
    throw new OmaiError('value', 'withFeatureDropout: cannot rescale at rate 1')
  const [n = 0, d = 1] = data.x.shape
  const cols = columnsOf(options.columns, d, 'withFeatureDropout')
  const selected = reshape(minimum(sum(oneHot(tensor(cols as number[], { dtype: 'int32' }), d), 0), 1), [1, d])
  const dropped = mul(where(less(uniform(options.key, [n, d]), rate), 1, 0), selected) as Tensor
  const keepScale = options.rescale === true ? add(1, mul(selected, 1 / (1 - rate) - 1)) : 1
  const x2 = mul(mul(data.x, sub(1, dropped)), keepScale) as Tensor
  return {
    data: { ...data, x: x2 },
    truth: {
      ...withoutProgram(truth),
      latents: { ...(truth.latents ?? {}), cleanX: data.x, dropped },
      extra: { ...(truth.extra ?? {}), featureDropout: { rate, columns: cols, rescale: options.rescale === true } },
    },
  }
}

/**
 * {@link withLinearTransform} as a recipe modifier: a rotation by `angle` and a stretch of the first axis by `stretch`
 * in the plane of the first two features.
 *
 * @example
 * ```ts
 * import { linearTransformModifier } from 'omai-engine/data'
 * linearTransformModifier.name // => 'linearTransform'
 * ```
 */
export const linearTransformModifier: Modifier = {
  name: 'linearTransform',
  description: 'Rotate and stretch the first two features by a fixed invertible map.',
  knobs: dict({
    angle: real(-Math.PI, Math.PI, { default: 0.5, label: 'rotation angle' }),
    stretch: real(0.1, 10, { default: 2, log: true, label: 'stretch of the first axis' }),
  }),
  apply: (_key, input, knobs) => {
    const angle = knobs['angle'] as number
    const stretch = knobs['stretch'] as number
    const [c, s] = [Math.cos(angle), Math.sin(angle)]
    return withLinearTransform(input as Generated<TabularData>, {
      matrix: [
        [c * stretch, -s],
        [s * stretch, c],
      ],
      columns: [0, 1],
    })
  },
}

/**
 * {@link withInputJitter} as a recipe modifier.
 *
 * @example
 * ```ts
 * import { inputJitterModifier } from 'omai-engine/data'
 * inputJitterModifier.name // => 'inputJitter'
 * ```
 */
export const inputJitterModifier: Modifier = {
  name: 'inputJitter',
  description: 'Add Gaussian noise to the input features.',
  knobs: dict({ scale: real(0, 10, { default: 0.2, label: 'jitter standard deviation' }) }),
  apply: (key, input, knobs) =>
    withInputJitter(input as Generated<TabularData>, { scale: knobs['scale'] as number, key: foldIn(key, 0) }),
}

/**
 * {@link withFeatureDropout} as a recipe modifier.
 *
 * @example
 * ```ts
 * import { featureDropoutModifier } from 'omai-engine/data'
 * featureDropoutModifier.name // => 'featureDropout'
 * ```
 */
export const featureDropoutModifier: Modifier = {
  name: 'featureDropout',
  description: 'Set feature values to zero at random.',
  knobs: dict({
    rate: real(0, 0.99, { default: 0.2, label: 'dropout rate' }),
    rescale: bool({ default: false, label: 'rescale the rest' }),
  }),
  apply: (key, input, knobs) =>
    withFeatureDropout(input as Generated<TabularData>, {
      rate: knobs['rate'] as number,
      rescale: knobs['rescale'] === true,
      key: foldIn(key, 0),
    }),
}
