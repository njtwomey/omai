/**
 * A series that switches between autoregressive regimes, each with its own coefficients, level and noise scale, with the
 * regime of every step as truth. The regimes differ in what a method must tell apart: how far apart their levels are
 * (`minJump`, in units of the noise) and how different their noise scales are (`minRatio`), so a change too small to see,
 * or one that is plain, can be asked for.
 */

import { type ClassificationData, type DatasetGenerator, type Truth, xyClasses } from '../data/index.ts'
import { foldIn, type Key, normal, permutation, uniform } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  concat,
  cumsum,
  exp,
  eye,
  log,
  mul,
  sub,
  type Tensor,
  take,
  tensor,
  toArray,
  toFlat,
  zeros,
} from '../tensor/index.ts'
import { labels, matrix, stamp, vector } from './_util.ts'

/** Steps simulated and dropped before the record starts, so that it does not begin at the start-up transient. */
const BURN_IN = 50

/**
 * Autoregressive coefficients of a stationary process from its partial autocorrelations (every one inside (-1, 1)),
 * by the step-up recursion of Levinson and Durbin.
 */
function coefficientsOf(partial: readonly number[]): number[] {
  let phi: number[] = []
  for (const [i, kappa] of partial.entries()) phi = [...phi.map((v, j) => v - kappa * (phi[i - 1 - j] ?? 0)), kappa]
  return phi
}

/** Positions of `count` values from zero, each at least `least` past the one before, the extra distance exponential. */
function ladder(key: Key, count: number, least: number, mean: number): Tensor {
  const extra = mul(log(sub(1, uniform(key, [count - 1]))), -mean)
  return concat([zeros([1]), cumsum(add(extra, least))], 0) as Tensor
}

/** The truth of {@link arRegimes}. */
export type ArRegimesTruth = Truth<
  {
    readonly states: Tensor<'int32'>
    readonly innovations: Tensor
  },
  {
    readonly coefficients: Tensor<'float64'>
    readonly levels: Tensor
    readonly scales: Tensor
    readonly transition: Tensor
  }
>

/**
 * A series switching between `regimes` autoregressive regimes of order `order`. Regime `r` has stationary AR
 * coefficients (from partial autocorrelations drawn in (-0.8, 0.8)), a mean level `levels[r]` and an innovation
 * standard deviation `scales[r]`: `x_t = (1 - sum phi) level + sum phi_i x_{t-i} + scale z_t`. The levels are at least
 * `minJump` times `noise` apart and the scales at least a factor `minRatio` apart (the smallest being `noise`), each
 * dealt to the regimes in a random order. The regime changes at each step with probability `1 / meanGap`, to one of the
 * others at random, so the stays are geometric with mean `meanGap`. `x` is the series `[n, 1]` and `y` the regime. The
 * truth has the regimes, the innovations, the changepoints, and the `coefficients` `[regimes, order]`, `levels`,
 * `scales` and `transition` matrix.
 *
 * @index dataset A series switching between autoregressive regimes with known coefficients, levels and scales.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { arRegimes } from 'omai-engine/datasets'
 * generate(arRegimes, { knobs: { n: 50 } }).data.x.shape // => [50, 1]
 * ```
 */
export const arRegimes: DatasetGenerator<ClassificationData, ArRegimesTruth> = {
  name: 'arRegimes',
  kind: 'classification',
  description: 'A series that switches between autoregressive regimes with different coefficients, levels and noise.',
  knobs: dict({
    n: int(10, 1_000_000, { default: 600, label: 'length', description: 'The number of time steps.' }),
    regimes: int(2, 6, { default: 2, label: 'regimes', description: 'The number of regimes.' }),
    order: int(1, 4, { default: 2, label: 'order', description: 'The order of each regime’s autoregression.' }),
    meanGap: real(2, 100_000, {
      default: 100,
      label: 'mean stay',
      description: 'The mean number of steps between changes of regime.',
    }),
    minJump: real(0, 20, {
      default: 2,
      label: 'smallest jump of level',
      description: 'The smallest distance between the levels of two regimes, in units of the noise.',
    }),
    minRatio: real(1, 20, {
      default: 2,
      label: 'smallest ratio of scales',
      description: 'The smallest ratio between the noise scales of two regimes (1 allows equal scales).',
    }),
    noise: real(0.001, 100, {
      default: 1,
      label: 'noise',
      description: 'The smallest noise scale; the others are at least minRatio times larger in turn.',
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const regimes = knobs['regimes'] as number
    const order = knobs['order'] as number
    const meanGap = knobs['meanGap'] as number
    const minJump = knobs['minJump'] as number
    const minRatio = knobs['minRatio'] as number
    const noise = knobs['noise'] as number
    const partial = toArray(uniform(foldIn(k, 0), [regimes, order], { low: -0.8, high: 0.8 })) as number[][]
    const coefficients = partial.map(coefficientsOf)
    const levels = take(
      mul(ladder(foldIn(k, 1), regimes, minJump, 1), noise),
      permutation(foldIn(k, 2), regimes),
    ) as Tensor
    const scales = take(
      exp(add(ladder(foldIn(k, 3), regimes, Math.log(minRatio), 0.3), Math.log(noise))),
      permutation(foldIn(k, 4), regimes),
    ) as Tensor
    const level = toFlat(levels)
    const scale = toFlat(scales)
    const total = n + BURN_IN
    const draw = toFlat(uniform(foldIn(k, 5), [total, 2]))
    const z = toFlat(normal(foldIn(k, 6), [total]))
    // The regime and the autoregression are one recursion, each step reading the ones before and the regime it is in.
    const states: number[] = []
    const series: number[] = []
    const innovations: number[] = []
    let regime = Math.floor((draw[1] ?? 0) * regimes)
    for (let t = 0; t < total; t++) {
      if (t > 0 && (draw[2 * t] ?? 1) < 1 / meanGap) {
        const other = Math.floor((draw[2 * t + 1] ?? 0) * (regimes - 1))
        regime = other >= regime ? other + 1 : other
      }
      const phi = coefficients[regime] as number[]
      const shock = (scale[regime] ?? 1) * (z[t] ?? 0)
      let value = (level[regime] ?? 0) * (1 - phi.reduce((s, v) => s + v, 0)) + shock
      for (const [i, c] of phi.entries()) value += c * (series[t - 1 - i] ?? level[regime] ?? 0)
      states.push(regime)
      series.push(value)
      innovations.push(shock)
    }
    const kept = states.slice(BURN_IN)
    const changepoints = kept.flatMap((s, t) => (t > 0 && s !== kept[t - 1] ? [t] : []))
    return {
      data: xyClasses(matrix(series.slice(BURN_IN), n, 1), labels(kept), {
        ...stamp('arRegimes', arRegimes.description, knobs),
        classes: toFlat(arange(regimes)).map((r) => `regime${r}`),
        featureNames: ['value'],
      }),
      truth: {
        clusters: labels(kept),
        changepoints,
        latents: { states: labels(kept), innovations: vector(innovations.slice(BURN_IN)) },
        noiseScale: noise,
        extra: {
          coefficients: tensor(coefficients),
          levels,
          scales,
          transition: add(
            mul(eye(regimes), 1 - 1 / meanGap),
            mul(sub(1, eye(regimes)), 1 / (meanGap * (regimes - 1))),
          ) as Tensor,
        },
      },
    }
  },
}
