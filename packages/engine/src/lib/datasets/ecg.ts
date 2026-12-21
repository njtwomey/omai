/**
 * A synthetic electrocardiogram with its annotations: beats built from the P, Q, R, S and T waves as Gaussian bumps,
 * placed at the times of known R peaks whose intervals vary with the breath, on a drifting baseline and white noise,
 * and optionally with premature ectopic beats of another shape. The truth is what a detector is asked to find: the R
 * peak of each beat, the interval between beats, which beats are ectopic, and the signal without noise or drift.
 */

import { type DatasetGenerator, type TimeSeriesData, type Truth, timeSeries } from '../data/index.ts'
import { foldIn, normal, uniform } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  cast,
  div,
  equal,
  exp,
  item,
  less,
  maskedSelect,
  mul,
  reshape,
  round,
  sin,
  sliceAxis,
  square,
  sub,
  sum,
  type Tensor,
  tensor,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import { stamp, vector } from './_util.ts'

/** One wave of a beat: where it peaks relative to the R peak, how high, and how wide (seconds and millivolts). */
interface Wave {
  readonly offset: number
  readonly height: number
  readonly width: number
}

/** The waves of a normal beat: P, Q, R, S and T. */
const NORMAL: readonly Wave[] = [
  { offset: -0.2, height: 0.15, width: 0.025 },
  { offset: -0.04, height: -0.12, width: 0.01 },
  { offset: 0, height: 1, width: 0.012 },
  { offset: 0.04, height: -0.2, width: 0.012 },
  { offset: 0.28, height: 0.3, width: 0.045 },
]

/** The waves of an ectopic beat: no P wave, a taller and wider R, a wide deep S and an inverted T. */
const ECTOPIC: readonly Wave[] = [
  { offset: 0, height: 1.4, width: 0.028 },
  { offset: 0.07, height: -0.35, width: 0.03 },
  { offset: 0.3, height: -0.35, width: 0.06 },
]

/** The seconds before the R peak where a template beat starts, and the seconds after it where it ends. */
const BEFORE = 0.3
const AFTER = 0.5

/** The sum of the waves of a beat at each of the centres, at the times `t` (a vector). */
function wavesAt(t: Tensor, centres: Tensor, waves: readonly Wave[]): Tensor {
  const m = centres.shape[0] ?? 0
  const n = t.shape[0] ?? 0
  if (m === 0) return vector(toFlat(sub(t, t)))
  const d = sub(reshape(t, [n, 1]), reshape(centres, [1, m]))
  const terms = waves.map((w) => sum(mul(exp(mul(square(div(sub(d, w.offset), w.width)), -0.5)), w.height), 1))
  return terms.reduce((a, b) => add(a, b)) as Tensor
}

/**
 * One normal heartbeat as a template: the P, Q, R, S and T waves sampled from 0.3 s before the R peak to 0.5 s after
 * it. The R peak has height 1 (to within a thousandth, from the neighbouring waves) and sits at index `round(0.3 * rate)`. It is the shape `syntheticEcg` repeats, so a
 * matched filter built from it finds the beats.
 *
 * @param rate - Samples per second (default 250).
 * @returns The beat, a vector of `round(0.8 * rate)` values.
 * @index function One synthetic heartbeat as a template, R peak at height 1.
 * @example
 * ```ts
 * import { syntheticBeat } from 'omai-engine/datasets'
 * import { argmax, item } from 'omai-engine/tensor'
 * item(argmax(syntheticBeat(250))) // => 75
 * ```
 */
export function syntheticBeat(rate = 250): Tensor {
  const n = Math.round((BEFORE + AFTER) * rate)
  const t = sub(div(arange(n), rate), BEFORE) as Tensor
  return wavesAt(t, tensor([0]), NORMAL)
}

/** The truth of {@link syntheticEcg}. */
export type SyntheticEcgTruth = Truth<
  {
    readonly clean: Tensor
    readonly wander: Tensor
    readonly rPeaks: Tensor<'int32'>
    readonly rPeakTimes: Value
    readonly beatIntervals: Value
    readonly ectopic: Tensor<'int32'>
  },
  {
    readonly heartRate: number
    readonly rate: number
    readonly beat: Tensor
    readonly meanInterval: number
  }
>

/**
 * A synthetic electrocardiogram. Beats follow each other at the mean interval of the heart rate, stretched and
 * shrunk by the breath (a sine of 0.25 Hz of relative size `variability`) and a little random jitter; each is the
 * template of {@link syntheticBeat}. Some beats (`ectopicRate`) come early (at 0.7 of the interval) and
 * look different (no P wave, a taller and wider R, an inverted T), annotated `V` where the others are `N`, as in the
 * MIT-BIH arrhythmia annotations; an early beat is followed by the compensatory pause, and two never follow each other
 * (`ectopicRate` is the chance that a beat after a normal one is ectopic; `ectopicPattern` can fix the rhythm instead:
 * bigeminy is a normal beat and an ectopic one in turn, trigeminy two normal beats and an ectopic one, in the runs
 * the MIT-BIH record 208 is known for). A baseline drifts slowly (0.3 Hz, amplitude `wander`) and white noise of standard
 * deviation `noise` is added. The annotations are the series' events; the truth has the R-peak sample indices and times,
 * the intervals, the ectopic flags, the clean signal and the drift.
 *
 * @index dataset An electrocardiogram with R peaks, ectopic beats and drift known.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { syntheticEcg } from 'omai-engine/datasets'
 * generate(syntheticEcg, { knobs: { duration: 10, rate: 100 } }).data.values.shape // => [1000, 1]
 * ```
 */
export const syntheticEcg: DatasetGenerator<TimeSeriesData, SyntheticEcgTruth> = {
  name: 'syntheticEcg',
  kind: 'timeseries',
  description:
    'A synthetic ECG: P, Q, R, S, T waves at known R peaks, with breathing variability, drift, noise and ectopic beats.',
  knobs: dict({
    duration: real(2, 600, { default: 10, label: 'duration (s)', description: 'The length of the record in seconds.' }),
    rate: int(50, 1000, { default: 250, label: 'sampling rate (Hz)', description: 'The samples per second.' }),
    heartRate: real(30, 200, { default: 70, label: 'heart rate (bpm)', description: 'The mean beats per minute.' }),
    variability: real(0, 0.3, {
      default: 0.05,
      label: 'breathing variability',
      description: 'How much the breath stretches and shrinks the beat interval, as a fraction of it.',
    }),
    ectopicRate: real(0, 0.5, {
      default: 0,
      label: 'ectopic beats',
      description: 'The chance that a beat after a normal one comes early and looks different (annotated V).',
    }),
    ectopicPattern: choice(['random', 'bigeminy', 'trigeminy'], {
      default: 'random',
      label: 'ectopic rhythm',
      description:
        'Random ectopic beats at the ectopic rate, or one in every second (bigeminy) or third (trigeminy) beat, whatever the rate.',
    }),
    noise: real(0, 0.5, { default: 0.02, label: 'noise', description: 'The standard deviation of white noise (mV).' }),
    wander: real(0, 1, {
      default: 0.1,
      label: 'baseline drift',
      description: 'The amplitude of the slow baseline drift (mV).',
    }),
  }),
  generate: (k, knobs) => {
    const duration = knobs['duration'] as number
    const rate = knobs['rate'] as number
    const meanRR = 60 / (knobs['heartRate'] as number)
    const variability = knobs['variability'] as number
    const ectopicRate = knobs['ectopicRate'] as number
    const pattern = knobs['ectopicPattern'] as 'random' | 'bigeminy' | 'trigeminy'
    const noise = knobs['noise'] as number
    const wander = knobs['wander'] as number
    const n = Math.round(duration * rate)
    const room = Math.ceil(duration / (0.25 * meanRR)) + 2
    const jitter = normal(foldIn(k, 0), [room]).data
    const flip = uniform(foldIn(k, 1), [room]).data
    const [start = 0.5, phase = 0] = uniform(foldIn(k, 2), [2]).data
    const drift = uniform(foldIn(k, 4), [1], { low: 0, high: 2 * Math.PI }).data[0] ?? 0
    // The beat times are a chain: each interval depends on where in the breath the last beat fell. An ectopic beat
    // comes early, and the next beat is late by the compensatory pause; two ectopic beats never follow each other.
    const times: number[] = []
    const isEctopic: number[] = []
    let at = 0.3 + start * meanRR
    let early: boolean = false
    // The normal beats since the last ectopic one, for the fixed rhythms.
    let normals = 0
    for (let i = 0; i < room && at < duration; i++) {
      times.push(at)
      isEctopic.push(early ? 1 : 0)
      normals = early ? 0 : normals + 1
      const comes: boolean =
        pattern === 'random' ? (flip[i] ?? 1) < ectopicRate : normals >= (pattern === 'bigeminy' ? 1 : 2)
      const nextEarly: boolean = !early && comes
      const breath = 1 + variability * Math.sin(2 * Math.PI * 0.25 * at + 2 * Math.PI * phase)
      const interval = Math.max(0.25, meanRR * (breath + 0.02 * (jitter[i] ?? 0)))
      at += interval * (nextEarly ? 0.7 : early ? 1.3 : 1)
      early = nextEarly
    }
    const beatTimes = vector(times)
    const ectopicFlags = tensor(isEctopic, { dtype: 'int32' })
    const normalTimes = maskedSelect(beatTimes, equal(ectopicFlags, 0)) as Tensor
    const ectopicTimes = maskedSelect(beatTimes, equal(ectopicFlags, 1)) as Tensor
    const t = div(arange(n), rate) as Tensor
    const clean = add(wavesAt(t, normalTimes, NORMAL), wavesAt(t, ectopicTimes, ECTOPIC)) as Tensor
    const drifting = mul(sin(add(mul(t, 2 * Math.PI * 0.3), drift)), wander) as Tensor
    const z = normal(foldIn(k, 3), [n])
    const y = add(add(clean, drifting), mul(z, noise)) as Tensor
    // The beats whose peak falls inside the record (the times increase, so these are the first ones).
    const peaks = cast(round(mul(beatTimes, rate)), 'int32') as Tensor<'int32'>
    const kept = item(sum(less(peaks, n)))
    return {
      data: timeSeries(y, {
        samplingRate: rate,
        channelNames: ['mV'],
        events: times.slice(0, kept).map((s, i) => ({ time: s, label: isEctopic[i] === 1 ? 'V' : 'N' })),
        meta: stamp('syntheticEcg', syntheticEcg.description, knobs),
      }),
      truth: {
        noiseScale: noise,
        latents: {
          clean,
          wander: drifting,
          rPeaks: sliceAxis(peaks, 0, 0, kept) as Tensor<'int32'>,
          rPeakTimes: sliceAxis(beatTimes, 0, 0, kept),
          beatIntervals: sub(sliceAxis(beatTimes, 0, 1, kept), sliceAxis(beatTimes, 0, 0, Math.max(0, kept - 1))),
          ectopic: sliceAxis(ectopicFlags, 0, 0, kept) as Tensor<'int32'>,
        },
        extra: { heartRate: knobs['heartRate'] as number, rate, beat: syntheticBeat(rate), meanInterval: meanRR },
      },
    }
  },
}
