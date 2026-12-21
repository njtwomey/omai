/**
 * Series with something missing or shifted, and the truth of what: a series with stretches removed (`withGaps`, the
 * gaps and the complete series kept in the truth) and a pair of series where one is the other delayed by a known number
 * of steps (`delayedPair`, with the cross-correlation it has at every lag).
 */

import { OmaiError } from '../base/index.ts'
import {
  type DatasetGenerator,
  type Generated,
  type NoTruthFields,
  type TimeSeriesData,
  type Truth,
  timeSeries,
} from '../data/index.ts'
import { foldIn, type Key, normal, uniform } from '../random/index.ts'
import { lfilter } from '../signal/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  add,
  concat,
  equal,
  item,
  mul,
  reshape,
  sliceAxis,
  stack,
  sum,
  type Tensor,
  take,
  tensor,
  where,
} from '../tensor/index.ts'
import { labels, stamp } from './_util.ts'

/** Options of {@link withGaps}. */
export interface GapOptions {
  /** The expected fraction of steps removed (default 0.2). */
  readonly fraction?: number
  /** The mean length of a gap in steps (default 10). */
  readonly meanGap?: number
  /** `rows` (default) drops the removed steps, leaving uneven times; `nan` keeps every time and sets the values to NaN. */
  readonly as?: 'rows' | 'nan'
  readonly key: Key
}

/**
 * Remove stretches of a series: a two-state chain over the steps (in a gap or not), with gap lengths geometric with mean
 * `meanGap` and the long-run fraction of steps in a gap equal to `fraction`. The gaps come in stretches, as sensors drop
 * out, which is harder than removing steps at random (`subsampleSeries`). The truth has the gaps as `[start, length]`
 * rows in the original steps, the kept indices, the removal mask, and the complete series with its times.
 *
 * @param data - The series.
 * @param options - Fraction, mean gap length, how to remove (rows or NaN) and the key.
 * @returns The series with gaps and the truth of what was removed.
 * @throws OmaiError with code `value` for a fraction outside [0, 1) or a mean gap below 1.
 * @index function Remove stretches of a series, keeping the gaps and the complete series as truth.
 * @example
 * ```ts
 * import { timeSeries } from 'omai-engine/data'
 * import { withGaps } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * withGaps(timeSeries([1, 2, 3, 4]), { fraction: 0, key: key(0) }).data.values.shape // => [4, 1]
 * ```
 */
export function withGaps(data: TimeSeriesData, options: GapOptions): Generated<TimeSeriesData> {
  const fraction = options.fraction ?? 0.2
  const meanGap = options.meanGap ?? 10
  if (!(fraction >= 0 && fraction < 1)) throw new OmaiError('value', 'withGaps: fraction must be in [0, 1)')
  if (!(meanGap >= 1)) throw new OmaiError('value', 'withGaps: meanGap must be at least 1')
  const n = data.times.shape[0] ?? 0
  const enter = fraction === 0 ? 0 : Math.min(1, fraction / (meanGap * (1 - fraction)))
  const stay = 1 - 1 / meanGap
  const u = uniform(options.key, [n + 1]).data
  const missing: number[] = []
  const gaps: { start: number; length: number }[] = []
  let inGap = (u[n] ?? 1) < fraction
  for (let i = 0; i < n; i++) {
    inGap = (u[i] ?? 1) < (inGap ? stay : enter)
    if (i === 0 && n > 0 && inGap) inGap = false
    missing.push(inGap ? 1 : 0)
    if (inGap) {
      const last = gaps[gaps.length - 1]
      if (last !== undefined && last.start + last.length === i) last.length += 1
      else gaps.push({ start: i, length: 1 })
    }
  }
  const keptIdx = missing.flatMap((m, i) => (m === 0 ? [i] : []))
  const kept = labels(keptIdx)
  const mask = labels(missing)
  const { samplingRate: rate, ...rest } = data
  const out: TimeSeriesData =
    options.as === 'nan'
      ? {
          ...data,
          values: where(equal(reshape(mask, [n, 1]), 1), Number.NaN, data.values) as Tensor,
        }
      : {
          ...rest,
          times: take(data.times, kept),
          values: take(data.values, kept, 0),
          ...(data.segments === undefined ? {} : { segments: take(data.segments, kept) }),
        }
  const removed = item(sum(mask))
  return {
    data: rate !== undefined && options.as === 'nan' ? { ...out, samplingRate: rate } : out,
    truth: {
      latents: {
        gaps: reshape(
          tensor(
            gaps.flatMap((g) => [g.start, g.length]),
            { dtype: 'int32' },
          ),
          [gaps.length, 2],
        ) as Tensor<'int32'>,
        kept,
        missing: mask,
        complete: data.values,
        completeTimes: data.times,
      },
      extra: {
        fraction: n === 0 ? 0 : removed / n,
        meanGap: gaps.length === 0 ? 0 : removed / gaps.length,
        requestedFraction: fraction,
        requestedMeanGap: meanGap,
      },
    },
  }
}

/** The truth of {@link delayedPair}. */
export type DelayedPairTruth = Truth<
  NoTruthFields,
  {
    readonly lag: number
    readonly gain: number
    readonly phi: number
    readonly crossCorrelation: (h: number) => number
  }
>

/**
 * Two series where the second is the first delayed: `x` is a unit-variance AR(1) with coefficient `phi`, and `y_t = gain
 * x_{t - lag} + noise`. It is the case for cross-correlation, lag estimation, transfer entropy and Granger tests, with the
 * delay known. The truth has the lag, the gain and the cross-correlation `corr(x_t, y_{t+h}) = gain phi^|h - lag| /
 * sqrt(gain^2 + noise^2)` as a function of `h`; its largest value is at `h = lag`.
 *
 * @index dataset Two series, one the other delayed by a known lag, with their cross-correlation.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { delayedPair } from 'omai-engine/datasets'
 * generate(delayedPair, { knobs: { n: 100, lag: 5 } }).data.values.shape // => [100, 2]
 * ```
 */
export const delayedPair: DatasetGenerator<TimeSeriesData, DelayedPairTruth> = {
  name: 'delayedPair',
  kind: 'timeseries',
  description: 'A smooth series and a noisy, scaled copy of it delayed by a known number of steps.',
  knobs: dict({
    n: int(10, 1_000_000, { default: 1000, label: 'length', description: 'The number of time steps.' }),
    lag: int(0, 100, { default: 5, label: 'lag', description: 'How many steps the second series trails the first.' }),
    gain: real(-5, 5, { default: 1, label: 'gain', description: 'The factor the delayed copy is scaled by.' }),
    phi: real(0, 0.99, {
      default: 0.7,
      label: 'smoothness',
      description: 'The AR(1) coefficient of the first series.',
    }),
    noise: real(0, 5, {
      default: 0.5,
      label: 'noise',
      description: 'The standard deviation of noise added to the second.',
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const lag = knobs['lag'] as number
    const gain = knobs['gain'] as number
    const phi = knobs['phi'] as number
    const noise = knobs['noise'] as number
    const z = normal(foldIn(k, 0), [n + lag])
    // A stationary AR(1) path: the first value is a draw, each next one is phi times the last plus fresh noise.
    const innovations = concat([sliceAxis(z, 0, 0, 1), mul(sliceAxis(z, 0, 1, n + lag), Math.sqrt(1 - phi * phi))])
    const path = lfilter([1], [1, -phi], innovations) as Tensor
    const x = sliceAxis(path, 0, lag, n + lag) as Tensor
    const y = add(mul(sliceAxis(path, 0, 0, n), gain), mul(normal(foldIn(k, 1), [n]), noise)) as Tensor
    const scale = Math.sqrt(gain * gain + noise * noise)
    return {
      data: timeSeries(stack([x, y], 1), {
        channelNames: ['x', 'y'],
        samplingRate: 1,
        meta: stamp('delayedPair', delayedPair.description, knobs),
      }),
      truth: {
        noiseScale: noise,
        extra: {
          lag,
          gain,
          phi,
          crossCorrelation: (h: number): number => (scale === 0 ? 0 : (gain * phi ** Math.abs(h - lag)) / scale),
        },
      },
    }
  },
}
