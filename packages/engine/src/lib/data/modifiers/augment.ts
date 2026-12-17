/**
 * Augmentations of point sets and tables, as data modifiers: a random rotation, scaling, shift, per-point jitter and
 * point dropout of a two- or three-dimensional point cloud (the PointNet recipe), Gaussian jitter scaled by each
 * column's spread, and swap noise (cells replaced by another row's value of the same column, as in SCARF and VIME).
 * Each takes a key and keeps the draws it made in `truth.latents`, so the change can be undone or checked.
 */

import { OmaiError } from '../../base/index.ts'
import { foldIn, type Key, normal, randint, uniform } from '../../random/index.ts'
import { dict, real } from '../../space/index.ts'
import {
  add,
  clip,
  div,
  equal,
  less,
  matmul,
  mean,
  mul,
  primalOf,
  reshape,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  takeAlongAxis,
  tensor,
  toFlat,
  transpose,
  type Value,
  where,
} from '../../tensor/index.ts'
import type { Generated } from '../generator.ts'
import type { Modifier } from '../recipes.ts'
import { take } from '../rows.ts'
import type { TableColumn, TableData, TabularData } from '../schema/tabular.ts'
import { withLatents } from './images.ts'

const concrete = (x: Value): Tensor => primalOf(x) as Tensor

/** The standard deviation of each column over its values that are not missing (0 for fewer than two). */
function columnSd(x: Tensor): Tensor {
  const present = equal(x, x)
  const count = sum(where(present, 1, 0), 0, true)
  const centre = div(sum(where(present, x, 0), 0, true), count)
  const squares = sum(where(present, square(sub(x, centre)), 0), 0, true)
  return concrete(where(less(count, 2), 0, sqrt(div(squares, sub(count, 1)))))
}

/** A table's columns that are augmented: the numeric ones (or every one but text) that are not the target. */
function featureNames(data: TableData, numericOnly: boolean): string[] {
  return Object.entries(data.columns)
    .filter(([name, column]) => name !== data.target && column.kind !== 'text')
    .filter(([, column]) => !numericOnly || column.kind === 'numeric')
    .map(([name]) => name)
}

/** Options of {@link withJitter}. */
export interface JitterOptions {
  /** The noise's standard deviation as a share of each column's (default 0.1). */
  readonly scale?: number
  readonly key: Key
}

/**
 * Jitter: Gaussian noise added to the numeric features, its standard deviation a share of each column's own, so columns
 * in different units are shaken alike. In a table (as `readTable` gives) only the numeric columns other than the target
 * change; in feature data every column of `x`. Missing values stay missing.
 *
 * @param input - A table or feature data and its truth.
 * @param options - The share of each column's spread, and the key.
 * @returns The jittered data; `truth.latents.jitterNoise` is the noise added, `[n, d]` for feature data and a column
 *   name to `[n]` record for a table.
 * @throws OmaiError with code `value` for a negative scale.
 * @concept data-augmentation
 * @index function Jitter numeric features by a share of each column's spread.
 * @example
 * ```ts
 * import { asGenerated, withJitter, xy } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * const d = asGenerated(xy([[1, 100], [2, 200]], [0, 1]))
 * withJitter(d, { scale: 0, key: key(0) }).data.x.data // => Float64Array [1, 100, 2, 200]
 * ```
 */
export function withJitter<D extends TabularData | TableData>(
  input: Generated<D>,
  options: JitterOptions,
): Generated<D> {
  const share = options.scale ?? 0.1
  if (!(share >= 0)) throw new OmaiError('value', `withJitter: scale must not be negative, got ${share}`)
  const data = input.data
  if (data.kind !== 'table') {
    const x = data.x
    const noise = concrete(mul(normal(options.key, x.shape), mul(columnSd(x), share)))
    return {
      data: { ...data, x: concrete(add(x, noise)) },
      truth: withLatents(input, { jitterNoise: noise }),
    }
  }
  const columns: Record<string, TableColumn> = { ...data.columns }
  const noises: Record<string, Tensor> = {}
  for (const [j, name] of featureNames(data, true).entries()) {
    const column = data.columns[name] as Extract<TableColumn, { kind: 'numeric' }>
    const sd = columnSd(concrete(reshape(column.values, [column.values.shape[0] ?? 0, 1])))
    const noise = concrete(mul(normal(foldIn(options.key, j), column.values.shape), share * (toFlat(sd)[0] as number)))
    noises[name] = noise
    columns[name] = { ...column, values: concrete(add(column.values, noise)) as Tensor<'float64'> }
  }
  return { data: { ...data, columns } as D, truth: withLatents(input, { jitterNoise: noises }) }
}

/** Options of {@link withSwapNoise}. */
export interface SwapNoiseOptions {
  /** The chance that a cell is replaced (default 0.15). */
  readonly rate?: number
  readonly key: Key
}

/**
 * Swap noise (Vincent's salt-and-pepper for tables; SCARF's and VIME's corruption): each feature cell is replaced, with
 * probability `rate`, by the value of the same column in a row drawn at random. Every value stays one the column really
 * takes, so it works on categories as on numbers. The target is never touched.
 *
 * @param input - A table or feature data and its truth.
 * @param options - The share of cells replaced, and the key.
 * @returns The corrupted data; `truth.latents` holds `swapped` (which cells) and `swapDonors` (the row each was taken
 *   from): `[n, d]` tensors for feature data, column-name records for a table.
 * @throws OmaiError with code `value` for a rate outside [0, 1].
 * @concept data-augmentation
 * @reference Bahri et al. (2022), SCARF: self-supervised contrastive learning using random feature corruption.
 * @index function Swap noise: replace cells with other rows' values of the column.
 * @example
 * ```ts
 * import { asGenerated, withSwapNoise, xy } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * const d = asGenerated(xy([[1], [2], [3]], [0, 1, 0]))
 * withSwapNoise(d, { rate: 0, key: key(0) }).data.x.data // => Float64Array [1, 2, 3]
 * ```
 */
export function withSwapNoise<D extends TabularData | TableData>(
  input: Generated<D>,
  options: SwapNoiseOptions,
): Generated<D> {
  const rate = options.rate ?? 0.15
  if (!(rate >= 0 && rate <= 1)) throw new OmaiError('value', `withSwapNoise: rate must be in [0, 1], got ${rate}`)
  const data = input.data
  if (data.kind !== 'table') {
    const x = data.x
    const n = x.shape[0] ?? 0
    const swapped = concrete(less(uniform(foldIn(options.key, 0), x.shape), rate)) as Tensor<'bool'>
    const donors = randint(foldIn(options.key, 1), x.shape, 0, n)
    const out = concrete(where(swapped, takeAlongAxis(x, donors, 0), x))
    return { data: { ...data, x: out }, truth: withLatents(input, { swapped, swapDonors: donors }) }
  }
  const columns: Record<string, TableColumn> = { ...data.columns }
  const swaps: Record<string, Tensor<'bool'>> = {}
  const taken: Record<string, Tensor<'int32'>> = {}
  for (const [j, name] of featureNames(data, false).entries()) {
    const column = data.columns[name] as Exclude<TableColumn, { kind: 'text' }>
    const values = column.kind === 'categorical' ? column.codes : column.values
    const n = values.shape[0] ?? 0
    const swapped = concrete(less(uniform(foldIn(options.key, 2 * j), [n]), rate)) as Tensor<'bool'>
    const donors = randint(foldIn(options.key, 2 * j + 1), [n], 0, n)
    const out = concrete(where(swapped, takeAlongAxis(values, donors, 0), values))
    swaps[name] = swapped
    taken[name] = donors
    columns[name] = (
      column.kind === 'categorical' ? { ...column, codes: out } : { ...column, values: out }
    ) as TableColumn
  }
  return { data: { ...data, columns } as D, truth: withLatents(input, { swapped: swaps, swapDonors: taken }) }
}

/** Options of {@link withPointAugmentation}. */
export interface PointAugmentationOptions {
  /** The largest rotation either way, in degrees (default 0). */
  readonly rotation?: number
  /** The axis a three-dimensional cloud turns about (default 'z'). */
  readonly axis?: 'x' | 'y' | 'z'
  /** The range of one scale factor for the whole cloud (default [1, 1]). */
  readonly scale?: readonly [number, number]
  /** The largest shift either way along each axis (default 0). */
  readonly shift?: number
  /** The standard deviation of the noise added to each point (default 0). */
  readonly jitter?: number
  /** The largest noise either way (default 5 times `jitter`, PointNet's 0.05 at 0.01). */
  readonly clip?: number
  /** The largest share of points dropped; the share is drawn uniformly below it (default 0). */
  readonly dropout?: number
  readonly key: Key
}

/** The rotation by `degrees` in the plane of axes `a` and `b` of a `d`-dimensional space. */
function planeRotation(d: number, a: number, b: number, degrees: number): Tensor {
  const t = (degrees * Math.PI) / 180
  const [c, s] = [Math.cos(t), Math.sin(t)]
  const row = (i: number): number[] => {
    if (i === a) return Array.from({ length: d }, (_, j) => (j === a ? c : j === b ? -s : 0))
    if (i === b) return Array.from({ length: d }, (_, j) => (j === a ? s : j === b ? c : 0))
    return Array.from({ length: d }, (_, j) => (j === i ? 1 : 0))
  }
  return tensor(Array.from({ length: d }, (_, i) => row(i)))
}

/**
 * Augment a point cloud (the recipe of PointNet and its successors): one random rotation, scale and shift for the whole
 * cloud, applied about its centroid, then clipped Gaussian noise on each point and random point dropout. Rows are
 * points and the columns of `x` their two or three coordinates; a dropped point leaves with its target.
 *
 * @param input - Points `[n, 2]` or `[n, 3]` as feature data, and their truth.
 * @param options - Rotation, scale, shift, jitter, dropout and the key.
 * @returns The new cloud; `truth.latents` holds `rotation` (`[d, d]`), `angle` in degrees, `scale`, `shift` (`[d]`),
 *   `noise` (`[n, d]`, before any point is dropped) and `kept` (the rows that remain), so that a kept point `i` is
 *   `scale rotation (x_i - centroid) + centroid + shift + noise_i`.
 * @throws OmaiError with code `shape` for points that are not 2-D or 3-D, `value` for bad ranges.
 * @concept data-augmentation
 * @reference Qi et al. (2017), PointNet: deep learning on point sets for 3D classification and segmentation.
 * @index function Rotate, scale, shift, jitter and drop the points of a cloud.
 * @example
 * ```ts
 * import { asGenerated, withPointAugmentation, xy } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * const d = asGenerated(xy([[1, 0], [-1, 0], [0, 1], [0, -1]], [0, 0, 1, 1]))
 * withPointAugmentation(d, { rotation: 30, jitter: 0.01, key: key(0) }).data.x.shape // => [4, 2]
 * ```
 */
export function withPointAugmentation<D extends TabularData>(
  input: Generated<D>,
  options: PointAugmentationOptions,
): Generated<D> {
  const x = input.data.x
  const [n = 0, d = 0] = x.shape
  if (d !== 2 && d !== 3)
    throw new OmaiError('shape', `withPointAugmentation: points are [n, 2] or [n, 3], got d = ${d}`)
  const [lo, hi] = options.scale ?? [1, 1]
  const sigma = options.jitter ?? 0
  const limit = options.clip ?? 5 * sigma
  const drop = options.dropout ?? 0
  if (!(lo > 0 && lo <= hi) || !(sigma >= 0 && limit >= 0) || !(drop >= 0 && drop < 1))
    throw new OmaiError(
      'value',
      'withPointAugmentation: scale is a positive ordered range, noise not negative, dropout below 1',
    )
  const u = toFlat(uniform(foldIn(options.key, 0), [3 + d])) as readonly number[]
  const angle = (2 * (u[0] as number) - 1) * (options.rotation ?? 0)
  const scale = lo + (hi - lo) * (u[1] as number)
  const plane: readonly [number, number] =
    d === 2 || options.axis === undefined || options.axis === 'z' ? [0, 1] : options.axis === 'x' ? [1, 2] : [2, 0]
  const rotation = planeRotation(d, plane[0], plane[1], angle)
  const shift = tensor(u.slice(3).map((v) => (2 * v - 1) * (options.shift ?? 0)))
  const noise = concrete(clip(mul(normal(foldIn(options.key, 1), [n, d]), sigma), -limit, limit))
  const centre = concrete(mean(x, 0, true))
  const turned = mul(matmul(sub(x, centre), transpose(rotation)), scale)
  const moved = concrete(add(add(add(turned, centre), shift), noise))
  // The share dropped is drawn, then that many points with the smallest draws leave.
  const count = Math.floor((u[2] as number) * drop * n)
  const draws = toFlat(uniform(foldIn(options.key, 2), [n])) as readonly number[]
  const gone = new Set(
    draws
      .map((v, i) => [v, i] as const)
      .sort((a, b) => a[0] - b[0])
      .slice(0, count)
      .map(([, i]) => i),
  )
  const kept = Array.from({ length: n }, (_, i) => i).filter((i) => !gone.has(i))
  const all = { ...input.data, x: moved }
  return {
    data: count === 0 ? all : take(all, kept),
    truth: withLatents(input, {
      rotation,
      angle,
      scale,
      shift,
      noise,
      kept: tensor(kept, { dtype: 'int32' }),
    }),
  }
}

/**
 * {@link withJitter} as a recipe modifier.
 *
 * @example
 * ```ts
 * import { jitterModifier } from 'omai-engine/data'
 * jitterModifier.name // => 'jitter'
 * ```
 */
export const jitterModifier: Modifier = {
  name: 'jitter',
  description: "Shake numeric features by a share of each column's spread.",
  knobs: dict({ scale: real(0, 2, { default: 0.1 }) }),
  apply: (key, input, knobs) => withJitter(input as Generated<TabularData>, { scale: knobs['scale'] as number, key }),
}

/**
 * {@link withSwapNoise} as a recipe modifier.
 *
 * @example
 * ```ts
 * import { swapNoiseModifier } from 'omai-engine/data'
 * swapNoiseModifier.name // => 'swapNoise'
 * ```
 */
export const swapNoiseModifier: Modifier = {
  name: 'swapNoise',
  description: "Replace cells with other rows' values of the same column.",
  knobs: dict({ rate: real(0, 1, { default: 0.15 }) }),
  apply: (key, input, knobs) => withSwapNoise(input as Generated<TabularData>, { rate: knobs['rate'] as number, key }),
}
