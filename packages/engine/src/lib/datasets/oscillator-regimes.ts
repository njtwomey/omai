/**
 * A sine wave that changes its period between regimes, the series on which a representation has to learn rhythm
 * rather than level: the regimes share the mean and the variance, and only the period tells them apart. Complements
 * `regimeSwitching`, whose regimes differ in mean and spread.
 */

import { type ClassificationData, type DatasetGenerator, type Truth, xyClasses } from '../data/index.ts'
import { foldIn, normal, uniform } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  cast,
  cumsum,
  div,
  exp,
  mul,
  primalOf,
  repeat,
  reshape,
  sin,
  sliceAxis,
  sub,
  type Tensor,
  take,
  tensor,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import { stamp } from './_util.ts'

/** The truth of {@link oscillatorRegimes}. */
export type OscillatorRegimesTruth = Truth<
  {
    readonly regime: Tensor<'int32'>
    readonly phase: Tensor
  },
  {
    readonly periods: number[]
    readonly segmentStarts: number[]
    readonly segmentLengths: number[]
    readonly segmentRegimes: number[]
    readonly amplitude: number
  }
>

/**
 * A sine whose period switches between regimes after geometric durations, with a fresh random phase at every switch,
 * plus Gaussian noise: `x_t = amplitude sin(2 pi s / P_r + phi) + noise`, where `s` counts steps since the switch, `r` is
 * the regime and `phi` the phase drawn at the switch. The periods are geometric, `shortestPeriod ratio^r` for regime
 * `r`; each switch goes to a different regime chosen uniformly, so every regime has the same mean and variance and only
 * the rhythm tells them apart. `x` is the series `[n, 1]` and `y` the regime. The truth holds the regimes, the phase of every
 * step, the start and length of every segment and the periods.
 *
 * @index dataset Series switching between oscillation periods, with the true regimes.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { oscillatorRegimes } from 'omai-engine/datasets'
 * generate(oscillatorRegimes, { knobs: { length: 200, regimes: 3 } }).data.x.shape // => [200, 1]
 * ```
 */
export const oscillatorRegimes: DatasetGenerator<ClassificationData, OscillatorRegimesTruth> = {
  name: 'oscillatorRegimes',
  kind: 'classification',
  description: 'A sine wave whose period switches between regimes, with the same mean and variance in every regime.',
  knobs: dict({
    length: int(10, 100_000, { default: 600, label: 'length', description: 'The number of time steps.' }),
    regimes: int(2, 6, {
      default: 3,
      label: 'regimes',
      description: 'The number of periods the series switches between.',
    }),
    shortestPeriod: real(2.5, 200, {
      default: 8,
      label: 'shortest period',
      description: 'The period of the first regime, in steps.',
    }),
    periodRatio: real(1.05, 5, {
      default: 1.6,
      label: 'period ratio',
      description: 'Each regime has this many times the period of the one before.',
    }),
    meanDuration: real(2, 10_000, {
      default: 60,
      label: 'mean duration',
      description: 'The mean length of a regime before it switches, in steps (geometric).',
    }),
    amplitude: real(0.1, 10, { default: 1, label: 'amplitude', description: 'The amplitude of the wave.' }),
    noise: real(0, 5, { default: 0.1, label: 'noise', description: 'The standard deviation of the added noise.' }),
  }),
  generate: (k, knobs) => {
    const n = knobs['length'] as number
    const regimes = knobs['regimes'] as number
    const mean = knobs['meanDuration'] as number
    const amplitude = knobs['amplitude'] as number
    const periodTensor = mul(
      exp(mul(arange(regimes), Math.log(knobs['periodRatio'] as number))),
      knobs['shortestPeriod'] as number,
    )
    const periods = Array.from(toFlat(periodTensor))
    // The segments: geometric durations (success chance 1 / mean) until the series is covered, each in a regime other than the last.
    const durations: number[] = []
    const regimeOfSegment: number[] = []
    const logStay = Math.log(1 - 1 / mean)
    let covered = 0
    for (let chunk = 0; covered < n; chunk++) {
      const u = uniform(foldIn(k, 100 + chunk), [32, 2]).data
      for (let j = 0; j < 32 && covered < n; j++) {
        durations.push(1 + Math.floor(Math.log(1 - (u[2 * j] ?? 0)) / logStay))
        const previous = regimeOfSegment[regimeOfSegment.length - 1]
        const step = 1 + Math.floor((u[2 * j + 1] ?? 0) * (regimes - 1))
        regimeOfSegment.push(
          previous === undefined ? Math.floor((u[2 * j + 1] ?? 0) * regimes) : (previous + step) % regimes,
        )
        covered += durations[durations.length - 1] as number
      }
    }
    const segments = durations.length
    const lengthTensor = tensor(durations)
    const startTensor = sub(cumsum(lengthTensor), lengthTensor)
    const starts = Array.from(toFlat(startTensor))
    const phases = mul(uniform(foldIn(k, 1), [segments]), 2 * Math.PI)
    // Every step takes its segment's regime, start and phase: a segment's value repeated over its duration.
    const perStep = (values: Value): Tensor => primalOf(sliceAxis(repeat(values, durations), 0, 0, n)) as Tensor
    const regime = primalOf(cast(perStep(tensor(regimeOfSegment)), 'int32')) as Tensor<'int32'>
    const sinceSwitch = sub(arange(n), perStep(startTensor))
    const angle = add(mul(sinceSwitch, take(div(2 * Math.PI, periodTensor), regime)), perStep(phases))
    const wave = add(mul(sin(angle), amplitude), mul(normal(foldIn(k, 2), [n]), knobs['noise'] as number))
    const data = xyClasses(primalOf(reshape(wave, [n, 1])) as Tensor, regime, {
      ...stamp('oscillatorRegimes', oscillatorRegimes.description, knobs),
      classes: periods.map((_, r) => `regime ${r}`),
      featureNames: ['value'],
    })
    return {
      data,
      truth: {
        clusters: regime,
        latents: { regime, phase: perStep(phases) },
        extra: {
          periods,
          segmentStarts: starts,
          segmentLengths: durations,
          segmentRegimes: regimeOfSegment,
          amplitude,
        },
      },
    }
  },
}
