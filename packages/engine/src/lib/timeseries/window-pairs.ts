/**
 * Windows of a series for temporal contrastive learning: pairs of an anchor window and a positive that starts nearby
 * (the temporal neighbourhood of TNC, the neighbours of T-Loss), with distant windows as negatives on request. The
 * windows come back as tensors, with the starts and offsets that made them.
 */

import { OmaiError } from '../base/index.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import {
  add,
  arange,
  asTensor,
  cast,
  clip,
  floor,
  less,
  mul,
  primalOf,
  reshape,
  sub,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  where,
} from '../tensor/index.ts'

/** Options of {@link windowPairs}. */
export interface WindowPairOptions {
  /** The length of each window in steps. */
  readonly window: number
  /** The number of pairs. */
  readonly batch: number
  /** A positive's start lies within this many steps of its anchor's (the start is clamped to the series). */
  readonly neighbourhood: number
  /** `'batch'` (default): the other pairs' windows are the negatives, nothing more is drawn. `'far'`: also draw one window per anchor at least `minDistance` steps away. */
  readonly negatives?: 'batch' | 'far'
  /** For far negatives, the least distance between the starts of an anchor and its negative (default `window + neighbourhood`). */
  readonly minDistance?: number
}

/** The result of {@link windowPairs}. */
export interface WindowPairs {
  /** The anchor windows `[batch, window]` or `[batch, window, d]`. */
  readonly anchors: Tensor
  /** The positive windows, same shape. */
  readonly positives: Tensor
  /** The first step of each anchor `[batch]`. */
  readonly starts: Tensor<'int32'>
  /** The realised start of each positive minus its anchor's `[batch]`, after clamping (at most `neighbourhood` in size). */
  readonly offsets: Tensor<'int32'>
  /** With `negatives: 'far'`: the negative windows, same shape. */
  readonly negatives?: Tensor
  /** With `negatives: 'far'`: the first step of each negative `[batch]`. */
  readonly negativeStarts?: Tensor<'int32'>
}

/**
 * Pairs of windows for temporal contrastive learning: anchors start at uniform random steps, each positive starts a
 * uniform random number of steps in `[-neighbourhood, neighbourhood]` away (clamped so the window stays inside), and with
 * `negatives: 'far'` each anchor also gets a window drawn uniformly from the starts at least `minDistance` away.
 *
 * @param series - The series `[T]` or `[T, d]`.
 * @param options - Window length, batch, neighbourhood, negatives and minimum distance.
 * @param key - The key of the draws.
 * @returns The windows with their starts and offsets.
 * @throws OmaiError with code `value` for a window longer than the series, a non-positive batch or window, a negative
 *   neighbourhood, or far negatives that no start can satisfy.
 * @concept contrastive-learning
 * @index function Anchor and neighbouring windows of a series for temporal contrastive learning.
 * @example
 * ```ts
 * import { windowPairs } from 'omai-engine/timeseries'
 * import { key } from 'omai-engine/random'
 * import { arange, toArray } from 'omai-engine/tensor'
 * const pairs = windowPairs(arange(20), { window: 4, batch: 2, neighbourhood: 0 }, key(0))
 * // With no neighbourhood the positive is the anchor.
 * toArray(pairs.anchors).length // => 2
 * toArray(pairs.offsets) // => [0, 0]
 * ```
 */
export function windowPairs(series: TensorLike, options: WindowPairOptions, key: Key): WindowPairs {
  const x = asTensor(series)
  if (x.shape.length !== 1 && x.shape.length !== 2)
    throw new OmaiError('shape', `windowPairs: expected [T] or [T, d], got [${x.shape.join(', ')}]`)
  const T = x.shape[0] ?? 0
  const { window, batch, neighbourhood } = options
  if (!(Number.isInteger(window) && window >= 1 && Number.isInteger(batch) && batch >= 1))
    throw new OmaiError('value', 'windowPairs: window and batch must be positive integers')
  if (!(Number.isInteger(neighbourhood) && neighbourhood >= 0))
    throw new OmaiError('value', 'windowPairs: neighbourhood must be a non-negative integer')
  if (window > T) throw new OmaiError('value', `windowPairs: a window of ${window} does not fit a series of ${T}`)
  const last = T - window
  const draw = (stream: number): Tensor => uniform(foldIn(key, stream), [batch])
  const starts = cast(floor(mul(draw(0), last + 1)), 'int32')
  const shift = sub(floor(mul(draw(1), 2 * neighbourhood + 1)), neighbourhood)
  const positionOfPositive = cast(clip(add(starts, shift), 0, last), 'int32')
  const offsets = sub(positionOfPositive, starts)
  const windowsAt = (first: TensorLike): Tensor =>
    primalOf(take(x, add(reshape(first, [batch, 1]), arange(window)), 0)) as Tensor
  const result = {
    anchors: windowsAt(starts),
    positives: windowsAt(positionOfPositive),
    starts: primalOf(starts) as Tensor<'int32'>,
    offsets: primalOf(offsets) as Tensor<'int32'>,
  }
  if ((options.negatives ?? 'batch') === 'batch') return result
  const minDistance = options.minDistance ?? window + neighbourhood
  // Starts at least minDistance below (0 .. s - minDistance) or above (s + minDistance .. last): count, then pick uniformly.
  const below = clip(add(sub(starts, minDistance), 1), 0, last + 1)
  const above = clip(sub(last - minDistance + 1, starts), 0, last + 1)
  const total = add(below, above)
  if (toFlat(less(total, 1)).some((flag) => flag === 1))
    throw new OmaiError(
      'value',
      `windowPairs: no window starts at least ${minDistance} steps from every anchor in a series of ${T}`,
    )
  const pick = floor(mul(draw(2), total))
  const negativeStarts = cast(where(less(pick, below), pick, add(add(starts, minDistance), sub(pick, below))), 'int32')
  return {
    ...result,
    negatives: windowsAt(negativeStarts),
    negativeStarts: primalOf(negativeStarts) as Tensor<'int32'>,
  }
}
