/**
 * Augmentations of tabular and point data that keep each row's target: Gaussian jitter, a rotation in a plane and a
 * scaling, each row with its own draw, kept in `truth.latents`. They take any data with a feature matrix.
 */

import { OmaiError } from '../../base/index.ts'
import { type Key, normal, uniform } from '../../random/index.ts'
import {
  add,
  asTensor,
  concat,
  cos,
  expandDims,
  mean,
  mul,
  oneHot,
  reshape,
  sin,
  sliceAxis,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
} from '../../tensor/index.ts'
import type { Generated } from '../generator.ts'
import type { TabularData } from '../schema/tabular.ts'
import { requireTabular, withoutProgram } from './_shared.ts'
import { withLatents } from './images.ts'

/** The data with new features: the labels, the posterior and the rest of the truth stay, the program goes. */
function moved(
  input: Generated<TabularData>,
  x: Tensor,
  latents: Readonly<Record<string, unknown>>,
): Generated<TabularData> {
  return {
    data: { ...input.data, x } as TabularData,
    truth: withoutProgram({ ...input.truth, latents: withLatents(input, latents).latents ?? {} }),
  }
}

const shapeOf = (data: TabularData): [number, number] => [data.x.shape[0] ?? 0, data.x.shape[1] ?? 0]

/** The centre rows turn and scale about: given, or the mean of the data. */
function centreOf(x: Tensor, given: TensorLike | undefined, d: number, who: string): Tensor {
  if (given === undefined) return mean(x, 0) as Tensor
  const c = asTensor(given, 'float64') as Tensor
  if (c.shape.length !== 1 || c.shape[0] !== d) throw new OmaiError('shape', `${who}: the centre needs ${d} values`)
  return c
}

/** Options of {@link withJitter}. */
export interface JitterOptions {
  /** The standard deviation of the noise: one value, or one per jittered column. */
  readonly sd: number | readonly number[]
  /** The columns jittered (default all). */
  readonly columns?: readonly number[]
  readonly key: Key
}

/**
 * Gaussian jitter: independent noise of the given standard deviation added to the chosen columns of every row.
 *
 * @param input - Data with a feature matrix, and its truth.
 * @param options - The noise, the columns and a key.
 * @returns The jittered data; `truth.latents.jitter` is the noise `[n, d]`.
 * @throws OmaiError `value` for a negative deviation or a column out of range.
 * @index function Gaussian jitter augmentation of rows.
 * @example
 * ```ts
 * import { asGenerated, xy, withJitter } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * const d = asGenerated(xy([[1, 2], [3, 4]], [0, 1]))
 * withJitter(d, { sd: 0.1, columns: [0], key: key(0) }).data.x.data[1] // => 2
 * ```
 */
export function withJitter(input: Generated, options: JitterOptions): Generated<TabularData> {
  const given = requireTabular(input, 'withJitter')
  const [n, d] = shapeOf(given.data)
  const columns = options.columns ?? Array.from({ length: d }, (_, j) => j)
  if (columns.some((j) => !(Number.isInteger(j) && j >= 0 && j < d)))
    throw new OmaiError('value', `withJitter: columns must lie in 0..${d - 1}`)
  const sds = typeof options.sd === 'number' ? columns.map(() => options.sd as number) : [...options.sd]
  if (sds.length !== columns.length || sds.some((s) => !(s >= 0)))
    throw new OmaiError('value', 'withJitter: one non-negative deviation per column')
  // [columns, d]: which column each deviation belongs to; summed down, [d], 0 for the columns left alone.
  const picks = oneHot(tensor([...columns], { dtype: 'int32' }), d)
  const scale = sum(mul(picks, reshape(tensor(sds), [-1, 1])), 0)
  const noise = mul(normal(options.key, [n, d]), scale) as Tensor
  return moved(given, add(given.data.x, noise) as Tensor, { jitter: noise })
}

/** Options of {@link withPointRotation}. */
export interface PointRotationOptions {
  /** Each row turns by an angle drawn uniformly from `[-maxAngle, maxAngle]` degrees. */
  readonly maxAngle: number
  /** The two columns of the plane of rotation (default `[0, 1]`). */
  readonly plane?: readonly [number, number]
  /** The point turned about (default the mean of the data). */
  readonly centre?: TensorLike
  readonly key: Key
}

/**
 * Random rotations of rows in a plane, each row by its own angle.
 *
 * @param input - Data with a feature matrix, and its truth.
 * @param options - The largest angle, the plane, the centre and a key.
 * @returns The rotated data; `truth.latents.angles` is `[n]` in degrees.
 * @throws OmaiError `value` for a plane that is not two different columns.
 * @index function Random rotation augmentation of rows.
 * @example
 * ```ts
 * import { asGenerated, xy, withPointRotation } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * const d = asGenerated(xy([[1, 0]], [0]))
 * const [x = 0, y = 0] = withPointRotation(d, { maxAngle: 180, centre: [0, 0], key: key(0) }).data.x.data
 * Math.round(Math.hypot(x, y) * 1e9) / 1e9 // => 1
 * ```
 */
export function withPointRotation(input: Generated, options: PointRotationOptions): Generated<TabularData> {
  const given = requireTabular(input, 'withPointRotation')
  const [n, d] = shapeOf(given.data)
  const [i, j] = options.plane ?? [0, 1]
  if (!(i !== j && [i, j].every((c) => Number.isInteger(c) && c >= 0 && c < d)))
    throw new OmaiError('value', `withPointRotation: the plane needs two different columns of ${d}`)
  const centre = centreOf(given.data.x, options.centre, d, 'withPointRotation')
  const angles = mul(sub(mul(uniform(options.key, [n]), 2), 1), options.maxAngle) as Tensor
  const radians = mul(angles, Math.PI / 180)
  const offset = sub(given.data.x, centre) as Tensor
  const column = (c: number): Tensor => reshape(sliceAxis(offset, 1, c, c + 1), [n]) as Tensor
  const [a, b] = [column(i), column(j)]
  const first = sub(mul(a, cos(radians)), mul(b, sin(radians)))
  const second = add(mul(a, sin(radians)), mul(b, cos(radians)))
  const columns = Array.from({ length: d }, (_, c) =>
    reshape(c === i ? first : c === j ? second : column(c), [n, 1]),
  ) as Tensor[]
  return moved(given, add(concat(columns, 1), centre) as Tensor, { angles })
}

/** Options of {@link withRandomScaling}. */
export interface RandomScalingOptions {
  /** Each row's factor is drawn uniformly from this range (default `[0.8, 1.2]`). */
  readonly range?: readonly [number, number]
  /** The point scaled about (default the mean of the data). */
  readonly centre?: TensorLike
  readonly key: Key
}

/**
 * Random scaling of rows about a centre, each row by its own factor.
 *
 * @param input - Data with a feature matrix, and its truth.
 * @param options - The range of the factor, the centre and a key.
 * @returns The scaled data; `truth.latents.factors` is `[n]`.
 * @throws OmaiError `value` for a range that is not ordered.
 * @index function Random scaling augmentation of rows.
 * @example
 * ```ts
 * import { asGenerated, xy, withRandomScaling } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * const d = asGenerated(xy([[1, 1]], [0]))
 * Array.from(withRandomScaling(d, { range: [2, 2], centre: [0, 0], key: key(0) }).data.x.data) // => [2, 2]
 * ```
 */
export function withRandomScaling(input: Generated, options: RandomScalingOptions): Generated<TabularData> {
  const given = requireTabular(input, 'withRandomScaling')
  const [n, d] = shapeOf(given.data)
  const [lo, hi] = options.range ?? [0.8, 1.2]
  if (!(lo <= hi)) throw new OmaiError('value', 'withRandomScaling: the range must be ordered')
  const centre = centreOf(given.data.x, options.centre, d, 'withRandomScaling')
  const factors = add(mul(uniform(options.key, [n]), hi - lo), lo) as Tensor
  const x = add(mul(sub(given.data.x, centre), expandDims(factors, 1)), centre) as Tensor
  return moved(given, x, { factors })
}
