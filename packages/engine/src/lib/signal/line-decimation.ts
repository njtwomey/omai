/**
 * Decimation of a long line for drawing: largest-triangle-three-buckets (LTTB), which keeps the points that carry the shape
 * of the line, and min-max decimation, which keeps the extremes of every bucket. Both keep the first and last points and
 * return the indices they kept, so that a figure can draw the short line and a learner can see which points survived;
 * neither is a resampling (see `decimate` for the signal-processing kind).
 */

import { OmaiError } from '../base/index.ts'
import { type TraceOptions, tracingOf } from '../numerics/_trace.ts'
import {
  abs,
  add,
  all,
  arange,
  argmax,
  argmin,
  cast,
  concat,
  div,
  floor,
  full,
  greaterEqual,
  isfinite,
  item,
  max,
  mean,
  mul,
  primalOf,
  sliceAxis,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  unique,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type RealSteps,
  runAlgorithm,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { vector } from './_shared.ts'

/** A decimated line: the kept points, their indices in the original and the buckets they were taken from. */
export interface Decimated {
  /** The x of the kept points `[m]`. */
  readonly x: Tensor
  /** The y of the kept points `[m]`. */
  readonly y: Tensor
  /** The indices of the kept points in the original line, ascending `[m]`. */
  readonly index: Tensor<'int32'>
  /**
   * The buckets as boundaries in the original line `[buckets + 1]`: bucket b holds the points from `edges[b]` up to
   * `edges[b + 1]` (exclusive). For LTTB these cover the points between the first and the last, which are kept on their
   * own.
   */
  readonly edges: Tensor<'int32'>
}

interface Line {
  readonly xs: Tensor
  readonly ys: Tensor
  readonly n: number
}

/** The line as float64 tensors, checked: same length, finite, x not decreasing. */
function lineOf(x: TensorLike, y: TensorLike, who: string): Line {
  const xs = primalOf(vector(x, who)) as Tensor
  const ys = primalOf(vector(y, who)) as Tensor
  const n = xs.shape[0] as number
  if (ys.shape[0] !== n) throw new OmaiError('shape', `${who}: x and y must have the same length`)
  if (!item(all(isfinite(xs))) || !item(all(isfinite(ys))))
    throw new OmaiError('value', `${who}: x and y must be finite`)
  if (n > 1 && !item(all(greaterEqual(sub(sliceAxis(xs, 0, 1, n), sliceAxis(xs, 0, 0, n - 1)), 0))))
    throw new OmaiError('value', `${who}: x must not decrease`)
  return { xs, ys, n }
}

const int32 = (v: TensorLike): Tensor<'int32'> => cast(v, 'int32') as Tensor<'int32'>

/** The result for the kept indices. */
function decimated(line: Line, index: Tensor<'int32'>, edges: Tensor<'int32'>): Decimated {
  return { x: take(line.xs, index), y: take(line.ys, index), index, edges }
}

/** The edges of the LTTB buckets over the points 1 .. n - 2: bucket b starts at floor(b every) + 1, the last one ends at n - 1. */
function lttbEdges(n: number, threshold: number): Tensor<'int32'> {
  const buckets = threshold - 2
  const every = (n - 2) / buckets
  return int32(add(floor(mul(arange(buckets + 1), every)), 1))
}

/** What {@link lttbAlgorithm} carries from one bucket to the next. */
export interface LttbState {
  /** The indices kept so far, ascending. */
  readonly kept: Tensor<'int32'>
  /** The index of the last point kept. */
  readonly last: number
  /** The number of buckets done. */
  readonly bucket: number
  /** The area of the triangle of the point chosen in the last bucket. */
  readonly area: number
  /** The index chosen in the last bucket. */
  readonly chosen: number
  /** How many points the last bucket held. */
  readonly size: number
  /** The corners of the last triangle `[3, 2]`, as (x, y): the point before, the point chosen, the mean of the next bucket. */
  readonly triangle: Tensor
}

/** What {@link lttbAlgorithm} writes. */
export interface LttbChannels {
  readonly area: RealSteps
  readonly chosen: RealSteps
  readonly bucketSize: RealSteps
  readonly kept: TensorSteps<'int32'>
  readonly triangle: TensorSteps<'float64'>
}

/**
 * The channels of {@link lttbAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { lttbChannels } from 'omai-engine/signal'
 * Object.keys(lttbChannels) // => ['area', 'chosen', 'bucketSize', 'kept', 'triangle']
 * ```
 */
export const lttbChannels: ChannelTable<LttbChannels> = {
  area: stepChannels.real('the area of the triangle of the point chosen in the bucket', 'higher'),
  chosen: stepChannels.real('the index of the point chosen in the bucket'),
  bucketSize: stepChannels.real('the number of points in the bucket'),
  kept: stepChannels.int32('the indices kept so far', 'kept'),
  triangle: stepChannels.float64(
    'the corners of the triangle: the point before, the point chosen, the mean of the next bucket',
    'corners',
    'coordinates',
  ),
}

/**
 * Largest-triangle-three-buckets as a stepped algorithm, one bucket per step (Steinarsson 2013, "Downsampling time series
 * for visual representation", section 4.2). The points between the first and the last are cut into `threshold - 2` buckets
 * of equal width in index. Each step looks at one bucket: every point in it forms a triangle with the point kept before
 * and the mean of the next bucket (the last point for the last bucket), and the point with the largest triangle is kept.
 * The last step also keeps the last point. A step records the triangle, so the choice can be drawn.
 *
 * @param x - The abscissa `[n]`, not decreasing.
 * @param y - The values `[n]`.
 * @param threshold - The number of points to keep, a whole number from 3 up to `n - 1`.
 * @returns The algorithm; its state ends with all the `threshold` indices in `kept`.
 * @throws OmaiError with code `shape` unless x and y are vectors of the same length, and `value` for values that are not
 *   finite, an x that decreases and a threshold that is not a whole number between 3 and `n - 1`.
 * @concept line-decimation
 * @index algorithm Largest-triangle-three-buckets line decimation, one bucket per step
 * @example
 * ```ts
 * import { lttbAlgorithm } from 'omai-engine/signal'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
 * const y = [0, 0, 0, 0, 9, 0, 0, 0, 0, 0]
 * // Two buckets: the spike is the point of its bucket that spans the largest triangle.
 * toFlat(runAlgorithm(lttbAlgorithm(x, y, 4), { maxSteps: 10 }).state.kept) // => [0, 4, 5, 9]
 * ```
 */
export function lttbAlgorithm(
  x: TensorLike,
  y: TensorLike,
  threshold: number,
): Algorithm<LttbState, keyof LttbChannels> {
  const line = lineOf(x, y, 'lttb')
  const { xs, ys, n } = line
  if (!Number.isInteger(threshold) || threshold < 3 || threshold >= n)
    throw new OmaiError('value', `lttb: the threshold must be a whole number from 3 to ${n - 1}`)
  const buckets = threshold - 2
  const every = (n - 2) / buckets
  const edge = (b: number): number => Math.floor(b * every) + 1
  const at = (v: Tensor, i: number): Tensor => sliceAxis(v, 0, i, i + 1) as Tensor
  return {
    name: 'lttb',
    config: { threshold, n },
    schema: channels({
      metrics: {
        area: { description: lttbChannels.area.description, direction: 'higher' },
        chosen: { description: lttbChannels.chosen.description },
        bucketSize: { description: lttbChannels.bucketSize.description },
      },
      tensors: {
        kept: { role: 'output', description: lttbChannels.kept.description, shape: ['kept'] },
        triangle: {
          role: 'state',
          description: lttbChannels.triangle.description,
          shape: ['corners', 'coordinates'],
        },
      },
    }),
    init: () => ({
      kept: int32(full([1], 0)),
      last: 0,
      bucket: 0,
      area: Number.NaN,
      chosen: Number.NaN,
      size: Number.NaN,
      triangle: full([3, 2], Number.NaN) as Tensor,
    }),
    step: (s) => {
      const b = s.bucket
      const start = edge(b)
      const end = edge(b + 1)
      const nextEnd = Math.min(edge(b + 2), n)
      const ax = mean(sliceAxis(xs, 0, end, nextEnd))
      const ay = mean(sliceAxis(ys, 0, end, nextEnd))
      const xa = at(xs, s.last)
      const ya = at(ys, s.last)
      const xb = sliceAxis(xs, 0, start, end)
      const yb = sliceAxis(ys, 0, start, end)
      // Half the cross product of the two sides from the previous point: the area of the triangle of each candidate.
      const area = mul(abs(sub(mul(sub(xa, ax), sub(yb, ya)), mul(sub(xa, xb), sub(ay, ya)))), 0.5)
      const chosen = start + (item(argmax(area)) as number)
      const last = b === buckets - 1
      const kept = concat([s.kept, int32(full([1], chosen)), ...(last ? [int32(full([1], n - 1))] : [])])
      return {
        kept: kept as Tensor<'int32'>,
        last: chosen,
        bucket: b + 1,
        area: item(max(area)) as number,
        chosen,
        size: end - start,
        triangle: stack([concat([xa, ya]), concat([at(xs, chosen), at(ys, chosen)]), stack([ax, ay])]) as Tensor,
      }
    },
    done: (s) => (s.bucket >= buckets ? 'completed' : undefined),
    reason: (s) => (s.bucket >= buckets ? 'every bucket has its point' : undefined),
    observe: (s) => ({
      metrics: s.bucket === 0 ? {} : { area: s.area, chosen: s.chosen, bucketSize: s.size },
      tensors: {
        kept: { role: 'output', value: s.kept },
        ...(s.bucket === 0 ? {} : { triangle: { role: 'state' as const, value: s.triangle } }),
      },
    }),
    serialise: stateToJson,
    deserialise: (j) => stateFromJson(j) as LttbState,
  }
}

/**
 * Largest-triangle-three-buckets downsampling of a line to `threshold` points: the shape of the line survives far better
 * than with every k-th point, because each bucket keeps the point that sticks out most from its neighbours. The first and
 * last points are kept. A threshold of `n` or more keeps everything. Runs {@link lttbAlgorithm}, so a recorder given as
 * `tracer` sees one step per bucket.
 *
 * @param x - The abscissa `[n]`, not decreasing.
 * @param y - The values `[n]`.
 * @param threshold - The number of points to keep (a whole number of 3 or more).
 * @param options - A tracer, its policy and a parent run.
 * @returns The kept points, their indices and the buckets.
 * @throws OmaiError with code `shape` unless x and y are vectors of the same length, and `value` for values that are not
 *   finite, an x that decreases and a threshold that is not a whole number of 3 or more.
 * @concept line-decimation
 * @index function Largest-triangle-three-buckets line decimation to a number of points
 * @example
 * ```ts
 * import { lttb } from 'omai-engine/signal'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
 * const y = [0, 0, 0, 0, 9, 0, 0, 0, 0, 0]
 * toFlat(lttb(x, y, 4).index) // => [0, 4, 5, 9]
 * ```
 */
export function lttb(x: TensorLike, y: TensorLike, threshold: number, options: TraceOptions = {}): Decimated {
  const line = lineOf(x, y, 'lttb')
  const { n } = line
  if (!Number.isInteger(threshold) || threshold < 3)
    throw new OmaiError('value', 'lttb: the threshold must be a whole number of 3 or more')
  if (threshold >= n) return decimated(line, int32(arange(n)), int32(arange(1, Math.max(n, 2))))
  const run = runAlgorithm(lttbAlgorithm(line.xs, line.ys, threshold), { maxSteps: threshold, ...tracingOf(options) })
  return decimated(line, run.state.kept, lttbEdges(n, threshold))
}

/**
 * Min-max decimation: the points are cut into `buckets` ranges of equal width in index and each range keeps its lowest
 * and its highest point (the first of each, on a tie), plus the first and last points of the line. Every extreme survives,
 * so a spike is never lost, and at most `2 buckets + 2` points are kept; fewer where the lowest and highest points
 * coincide or are the ends. A line of at most that many points is kept whole.
 *
 * @param x - The abscissa `[n]`, not decreasing.
 * @param y - The values `[n]`.
 * @param buckets - The number of buckets (a whole number of 1 or more).
 * @returns The kept points, their indices and the buckets.
 * @throws OmaiError with code `shape` unless x and y are vectors of the same length, and `value` for values that are not
 *   finite, an x that decreases and a bucket count that is not a whole number of 1 or more.
 * @concept line-decimation
 * @index function Min-max line decimation: the extremes of every bucket
 * @example
 * ```ts
 * import { minMaxDecimate } from 'omai-engine/signal'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
 * const y = [0, 1, 5, 2, 1, 0, 0, -4, 1, 2, 3, 1]
 * // Two buckets of six: the first holds the spike 5 (and its start, 0, as the low), the second the dip -4 and the high 3.
 * toFlat(minMaxDecimate(x, y, 2).index) // => [0, 2, 7, 10, 11]
 * ```
 */
export function minMaxDecimate(x: TensorLike, y: TensorLike, buckets: number): Decimated {
  const line = lineOf(x, y, 'minMaxDecimate')
  const { ys, n } = line
  if (!Number.isInteger(buckets) || buckets < 1)
    throw new OmaiError('value', 'minMaxDecimate: the number of buckets must be a whole number of 1 or more')
  const edges = int32(floor(div(mul(arange(buckets + 1), n), buckets)))
  if (2 * buckets + 2 >= n) return decimated(line, int32(arange(n)), edges)
  const bounds = toFlat(edges)
  const extremes = Array.from({ length: buckets }, (_, b) => {
    const start = bounds[b] as number
    const part = sliceAxis(ys, 0, start, bounds[b + 1] as number)
    return add(stack([argmin(part), argmax(part)]), start)
  })
  const candidates = concat([int32(full([1], 0)), ...extremes.map(int32), int32(full([1], n - 1))])
  return decimated(line, int32(unique(candidates).values), edges)
}
