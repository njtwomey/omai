/**
 * Series with several motifs planted, each at known places: the data of motif discovery with the matrix profile, where
 * the question is which stretches of a noisy series are copies of one another once their level and size are set aside.
 * It differs from `plantedSeries`, which has one motif, a discord and a change of regime, in having several distinct
 * motifs, each copy with its own scale and offset, and the truth of which sample belongs to which motif.
 */

import { type DatasetGenerator, type TimeSeriesData, type Truth, timeSeries } from '../data/index.ts'
import { foldIn, normal, permutation, uniform } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  concat,
  cumsum,
  div,
  full,
  mean,
  mul,
  reshape,
  sin,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  tensor,
  toFlat,
  zeros,
} from '../tensor/index.ts'
import { labels, stamp } from './_util.ts'

/** A planted copy of a motif: which motif, where it starts, and the scale and offset it was given. */
export interface MotifOccurrence {
  readonly motif: number
  readonly start: number
  readonly scale: number
  readonly offset: number
}

/** The truth of {@link motifSeries}. */
export type MotifSeriesTruth = Truth<
  {
    readonly planted: Tensor
    readonly labels: Tensor<'int32'>
  },
  {
    readonly occurrences: MotifOccurrence[]
    readonly motifStarts: number[][]
    readonly motifLength: number
    readonly motifs: Tensor
  }
>

/**
 * A noisy series of `n` samples (more if the copies need the room) with `motifs` motifs each planted `occurrences` times at
 * non-overlapping places. A motif is a smooth
 * pattern of three sine waves under a window with unit standard deviation; each copy is multiplied by `1 + scaleJitter z`
 * and shifted by `offsetJitter z`, so that copies agree only after each is z-normalised, and everything sits in white
 * noise of standard deviation `noise` on a slow random walk of step `wander`. The truth has every copy
 * (`occurrences`: motif, start, scale and offset), the starts of each motif, the motif shapes `[motifs, length]`, the
 * planted signal without the noise and the walk, and the motif of every sample (`labels`, 0 for none).
 *
 * @index dataset Series with several motifs planted at known places, with scale and offset varying between copies.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { motifSeries } from 'omai-engine/datasets'
 * generate(motifSeries, { knobs: { n: 1000, motifs: 2, occurrences: 3 } }).data.values.shape // => [1000, 1]
 * ```
 */
export const motifSeries: DatasetGenerator<TimeSeriesData, MotifSeriesTruth> = {
  name: 'motifSeries',
  kind: 'timeseries',
  description: 'Noise with several motifs planted at known places, each copy with its own scale and offset.',
  knobs: dict({
    n: int(100, 1_000_000, { default: 2000, label: 'length', description: 'The number of samples.' }),
    motifs: int(1, 6, { default: 2, label: 'motifs', description: 'The number of distinct motifs.' }),
    occurrences: int(2, 12, { default: 3, label: 'copies', description: 'How many times each motif is planted.' }),
    motifLength: int(8, 500, { default: 60, label: 'motif length', description: 'The length of each motif.' }),
    noise: real(0, 2, { default: 0.1, label: 'noise', description: 'The standard deviation of the white noise.' }),
    scaleJitter: real(0, 0.9, {
      default: 0.2,
      label: 'scale jitter',
      description: 'The standard deviation of the relative size of each copy.',
    }),
    offsetJitter: real(0, 5, {
      default: 0.5,
      label: 'offset jitter',
      description: 'The standard deviation of the level of each copy.',
    }),
    wander: real(0, 1, {
      default: 0.02,
      label: 'wander',
      description: 'The step of the slow random walk under it all.',
    }),
  }),
  generate: (k, knobs) => {
    const motifs = knobs['motifs'] as number
    const copies = knobs['occurrences'] as number
    const length = knobs['motifLength'] as number
    const noise = knobs['noise'] as number
    const planted = motifs * copies
    // The series is made as long as the copies need, each with room of twice its length.
    const n = Math.max(knobs['n'] as number, 2 * length * planted)
    const cells = Math.floor(n / (2 * length))
    // Each motif: three sine waves under a window, standardised to zero mean and unit deviation.
    const along = div(arange(length), length)
    const orders = tensor([1, 2, 3])
    const weights = normal(foldIn(k, 0), [motifs, 3, 1])
    const turns = mul(uniform(foldIn(k, 1), [motifs, 3, 1]), 2 * Math.PI)
    const waves = sin(add(mul(mul(reshape(along, [1, 1, length]), reshape(orders, [1, 3, 1])), 2 * Math.PI), turns))
    const raw = mul(sum(mul(weights, waves), 1), sqrt(sin(mul(along, Math.PI))))
    const shapes = div(
      sub(raw, mean(raw, 1, true)),
      sqrt(mean(square(sub(raw, mean(raw, 1, true))), 1, true)),
    ) as Tensor
    // Copy p is of motif p mod motifs, in the cell the random order gives it.
    const cell = toFlat(permutation(foldIn(k, 2), cells))
    const jitter = toFlat(normal(foldIn(k, 3), [planted, 2]))
    const placed: MotifOccurrence[] = cell
      .slice(0, planted)
      .map((c, p) => ({
        motif: p % motifs,
        start: c * 2 * length + Math.floor(length / 2),
        scale: 1 + (knobs['scaleJitter'] as number) * (jitter[2 * p] ?? 0),
        offset: (knobs['offsetJitter'] as number) * (jitter[2 * p + 1] ?? 0),
      }))
      .sort((a, b) => a.start - b.start)
    const pieces: Tensor[] = []
    const marks: Tensor[] = []
    let at = 0
    for (const { motif, start, scale, offset } of placed) {
      const shape = reshape(sliceAxis(shapes, 0, motif, motif + 1), [length])
      pieces.push(zeros([start - at]), add(mul(shape, scale), offset) as Tensor)
      marks.push(zeros([start - at]), full([length], motif + 1))
      at = start + length
    }
    pieces.push(zeros([n - at]))
    marks.push(zeros([n - at]))
    const signal = concat(pieces, 0) as Tensor
    const walk = mul(cumsum(normal(foldIn(k, 4), [n])), knobs['wander'] as number)
    const y = add(add(signal, walk), mul(normal(foldIn(k, 5), [n]), noise)) as Tensor
    return {
      data: timeSeries(y, { samplingRate: 1, meta: stamp('motifSeries', motifSeries.description, knobs) }),
      truth: {
        latents: { planted: signal, labels: labels(toFlat(concat(marks, 0))) },
        noiseScale: noise,
        extra: {
          occurrences: placed,
          motifStarts: toFlat(arange(motifs)).map((m) => placed.filter((o) => o.motif === m).map((o) => o.start)),
          motifLength: length,
          motifs: shapes,
        },
      },
    }
  },
}
