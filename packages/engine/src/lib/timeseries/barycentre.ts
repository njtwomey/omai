/**
 * Averages of series that may run at different speeds. DTW barycentre averaging (Petitjean, Ketterlin and Gancarski
 * 2011) aligns every series to the current average by dynamic time warping and sets each point of the average to the
 * mean of the samples matched with it, until the total squared distance stops falling. The soft-DTW barycentre
 * (Cuturi and Blondel 2017) minimises the mean soft-DTW value with any solver of `smoothSolvers`.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { analyticObjective, slotAlgorithm, smoothSolverConfig } from '../optim/index.ts'
import { dtw } from '../signal/index.ts'
import type { SpaceValue } from '../space/index.ts'
import { asTensor, mean, ones, scatterAdd, stack, sum, take, toFlat, type Value } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  onlyWhen,
  type RealSteps,
  runAlgorithm,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  tensor,
  toleranceStop,
  withContract,
} from '../trace/index.ts'
import { commonLength, seriesList } from './_series-list.ts'
import { type SoftDtwOptions, softAlign, softDtwGradients } from './soft-dtw.ts'

/** Where an average starts: the pointwise mean, the series nearest to all the others, or a series given. */
export type BarycentreStart = 'mean' | 'medoid' | ArrayLike<number>

/** The options of DTW barycentre averaging. */
export interface DtwBarycentreOptions {
  /** The Sakoe-Chiba band of the alignments (default none). */
  readonly window?: number
  /**
   * Where the average starts. Default `medoid`, the series nearest to the others, which has the shape of a series;
   * `mean` is the pointwise mean (series of one length), which smears events at different times into several.
   */
  readonly init?: BarycentreStart
  /** Stop once a step lowers the cost by no more than this fraction of it (default 1e-9). */
  readonly tol?: number
}

/** One series aligned to an average: the sum and the number of its samples matched with each point of the average. */
export interface Alignments {
  readonly sums: number[]
  readonly counts: number[]
  /** The squared DTW distance of each series to the average. */
  readonly squared: number[]
}

const bandOf = (window: number | undefined): { window?: number } => (window === undefined ? {} : { window })

/** Align every series to an average. */
export function alignAll(
  average: readonly number[],
  series: readonly (readonly number[])[],
  window: number | undefined,
): Alignments {
  const aligned = series.map((s) => ({
    s,
    path: dtw([...average], [...s], { stepPattern: 'symmetric1', cost: 'squared', ...bandOf(window) }),
  }))
  // Each step of a path matches a sample of the series with a point of the average.
  const matched = (at: readonly number[], samples: Value): Value => scatterAdd([average.length], at, samples, 0)
  const sums = aligned.map(({ s, path }) => matched(path.index1, take(asTensor(s, 'float64'), path.index2)))
  const counts = aligned.map(({ path }) => matched(path.index1, ones([path.index1.length])))
  return {
    sums: toFlat(sum(stack(sums), 0)),
    counts: toFlat(sum(stack(counts), 0)),
    squared: aligned.map(({ path }) => path.distance ** 2),
  }
}

/** The average an alignment gives: each point the mean of the samples matched with it. */
export const averageOf = ({ sums, counts }: Pick<Alignments, 'sums' | 'counts'>): number[] =>
  sums.map((s, i) => s / (counts[i] ?? 1))

/** The starting average. */
export function startingAverage(
  series: readonly (readonly number[])[],
  init: BarycentreStart | undefined,
  window: number | undefined,
): number[] {
  const from = init ?? 'medoid'
  if (from === 'mean') {
    const length = commonLength(series)
    if (length === undefined) throw new OmaiError('shape', "dtwBarycentre: init 'mean' needs series of one length")
    return toFlat(mean(asTensor(series, 'float64'), 0))
  }
  if (from === 'medoid') {
    const totals = series.map((a) => alignAll(a, series, window).squared.reduce((total, v) => total + Math.sqrt(v), 0))
    return [...(series[totals.indexOf(Math.min(...totals))] ?? [])]
  }
  if (from.length === 0) throw new OmaiError('shape', 'dtwBarycentre: an empty start')
  return Array.from(from)
}

/** The state of {@link dtwBarycentreAlgorithm}. */
export type DtwBarycentreState = {
  /** The average. */
  readonly centre: number[]
  /** The mean squared DTW distance of the series to it. */
  readonly cost: number
  /** The cost one step before (Infinity at the start). */
  readonly previous: number
  /** The sum and number of the samples matched with each point: the next average. */
  readonly sums: number[]
  readonly counts: number[]
  readonly steps: number
}

/** The paths {@link dtwBarycentreAlgorithm} logs. */
export type DtwBarycentrePath = 'barycentre/cost' | 'barycentre/change' | 'barycentre/centre' | 'barycentre/matched'

/** What a step of DTW barycentre averaging logs. */
export const dtwBarycentreContract: Contract<unknown, DtwBarycentrePath> = defineContract({
  'barycentre/cost': scalar({
    description: 'the mean squared DTW distance of the series to the average',
    direction: 'lower',
    quantity: 'objective',
  }),
  'barycentre/change': scalar({
    description: 'how far the cost fell in the step',
    direction: 'lower',
    quantity: 'change',
  }),
  'barycentre/centre': tensor({ role: 'output', shape: ['length'], description: 'the average' }),
  'barycentre/matched': tensor({
    role: 'state',
    shape: ['length'],
    description: 'the number of samples matched with each point of the average',
  }),
})

/** What {@link dtwBarycentreAlgorithm} writes. */
export interface DtwBarycentreChannels {
  readonly 'barycentre/cost': RealSteps
  readonly 'barycentre/change': RealSteps
  readonly 'barycentre/centre': TensorSteps<'float64'>
  readonly 'barycentre/matched': TensorSteps<'float64'>
}

/**
 * The channels of {@link dtwBarycentreAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { DTW_BARYCENTRE_CHANNELS } from 'omai-engine/timeseries'
 * Object.keys(DTW_BARYCENTRE_CHANNELS).at(-1) // => 'barycentre/matched'
 * ```
 */
export const DTW_BARYCENTRE_CHANNELS: ChannelTable<DtwBarycentreChannels> = {
  'barycentre/cost': stepChannels.real(dtwBarycentreContract['barycentre/cost'].description, 'lower'),
  'barycentre/change': stepChannels.real(dtwBarycentreContract['barycentre/change'].description, 'lower'),
  'barycentre/centre': stepChannels.float64(dtwBarycentreContract['barycentre/centre'].description, 'length'),
  'barycentre/matched': stepChannels.float64(dtwBarycentreContract['barycentre/matched'].description, 'length'),
}

/**
 * DTW barycentre averaging as a traced algorithm, one realignment a step.
 *
 * @param x - The series: the rows of a matrix, or a list of series of any lengths.
 * @param options - The band, the start and the tolerance.
 * @returns The algorithm; its state holds the average and the cost.
 * @index algorithm DTW barycentre averaging, one realignment a step.
 * @example
 * ```ts
 * import { dtwBarycentreAlgorithm } from 'omai-engine/timeseries'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // One bump at different times averages to one bump, not two half bumps.
 * const x = [[0, 4, 0, 0, 0], [0, 0, 0, 4, 0]]
 * const run = runAlgorithm(dtwBarycentreAlgorithm(x), { maxSteps: 20 })
 * [run.status, Math.max(...run.state.centre)] // => ['converged', 4]
 * ```
 */
export function dtwBarycentreAlgorithm(
  x: unknown,
  options: DtwBarycentreOptions = {},
): Algorithm<DtwBarycentreState, DtwBarycentrePath> {
  const series = seriesList(x, 'dtwBarycentre')
  const { window } = options
  const tol = options.tol ?? 1e-9
  const at = (centre: number[], previous: number, steps: number): DtwBarycentreState => {
    const found = alignAll(centre, series, window)
    const cost = found.squared.reduce((a, b) => a + b, 0) / series.length
    return { centre, cost, previous, sums: found.sums, counts: found.counts, steps }
  }
  const settled = (s: DtwBarycentreState): boolean => s.steps > 0 && s.previous - s.cost <= tol * s.cost
  return {
    name: 'dtw-barycentre',
    config: { series: series.length, window: window ?? null, tol } as Json,
    schema: withContract(channels({}), dtwBarycentreContract),
    init: () => at(startingAverage(series, options.init, window), Number.POSITIVE_INFINITY, 0),
    step: (s, ctx) => {
      const next = at(averageOf(s), s.cost, s.steps + 1)
      ctx.log('barycentre/cost', next.cost)
      ctx.log('barycentre/change', s.cost - next.cost)
      if (ctx.wants('barycentre/centre')) ctx.log('barycentre/centre', asTensor(next.centre, 'float64'))
      if (ctx.wants('barycentre/matched')) ctx.log('barycentre/matched', asTensor(next.counts, 'float64'))
      return next
    },
    done: (s) => (settled(s) ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('relative fall of the cost', (s.previous - s.cost) / s.cost || 0, tol)
        : undefined,
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as DtwBarycentreState,
  }
}

/** An average of series and what it costs. */
export interface Barycentre {
  readonly centre: number[]
  /** The mean squared DTW distance (or soft-DTW value) of the series to it. */
  readonly cost: number
  readonly steps: number
}

/**
 * The DTW average of series: {@link dtwBarycentreAlgorithm} run until the cost stops falling.
 *
 * @param x - The series.
 * @param options - The band, the start, the tolerance and the most steps (default 100).
 * @returns The average and its cost.
 * @index function Average series under dynamic time warping (DBA).
 * @example
 * ```ts
 * import { dtwBarycentre } from 'omai-engine/timeseries'
 * // One bump at different times: the average has one bump of full height. From the pointwise mean it has two halves.
 * const x = [[0, 4, 0, 0, 0], [0, 0, 0, 4, 0]]
 * dtwBarycentre(x).centre // => [0, 4, 0, 0, 0]
 * dtwBarycentre(x, { init: 'mean' }).centre // => [0, 2, 0, 2, 0]
 * ```
 */
export function dtwBarycentre(
  x: unknown,
  options: DtwBarycentreOptions & { readonly maxSteps?: number } = {},
): Barycentre {
  const { state } = runAlgorithm(dtwBarycentreAlgorithm(x, options), { maxSteps: options.maxSteps ?? 100 })
  return { centre: state.centre, cost: state.cost, steps: state.steps }
}

/** What {@link softDtwBarycentreAlgorithm} writes. */
export interface SoftDtwBarycentreChannels {
  readonly objective: RealSteps
  readonly gradNorm: RealSteps
  readonly step: RealSteps
  readonly lr: RealSteps
  readonly centre: TensorSteps<'float64'>
}

/**
 * The channels of {@link softDtwBarycentreAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { SOFT_DTW_BARYCENTRE_CHANNELS } from 'omai-engine/timeseries'
 * Object.keys(SOFT_DTW_BARYCENTRE_CHANNELS).includes('centre') // => true
 * ```
 */
export const SOFT_DTW_BARYCENTRE_CHANNELS: ChannelTable<SoftDtwBarycentreChannels> = {
  objective: stepChannels.real('the mean soft-DTW value of the series against the average', 'lower'),
  gradNorm: stepChannels.real('the largest entry of the gradient', 'lower'),
  step: stepChannels.real('the length of the last step'),
  lr: onlyWhen('the gradient solver', stepChannels.real('the learning rate of the last step')),
  centre: stepChannels.float64('the average', 'length'),
}

/** The options of the soft-DTW barycentre. */
export interface SoftDtwBarycentreOptions extends SoftDtwOptions {
  readonly init?: BarycentreStart
  /** A value of `smoothSolvers.space` (default L-BFGS). */
  readonly solver?: SpaceValue
  /** Stop once the largest gradient entry is at most this (default 1e-5). */
  readonly tol?: number
}

/** The state of {@link softDtwBarycentreAlgorithm}. */
export type SoftDtwBarycentreState = {
  readonly centre: number[]
  readonly cost: number
  readonly gradient: number
  readonly solver: unknown
}

/**
 * The soft-DTW barycentre as a traced algorithm: the mean soft-DTW value of the series against the average, minimised
 * by the chosen solver with its exact gradient.
 *
 * @param x - The series.
 * @param options - The smoothing, the start, the solver and the tolerance.
 * @returns The algorithm.
 * @index algorithm Soft-DTW barycentre by any smooth solver.
 * @example
 * ```ts
 * import { softDtwBarycentreAlgorithm } from 'omai-engine/timeseries'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const run = runAlgorithm(softDtwBarycentreAlgorithm([[1, 2, 3], [3, 4, 5]], { gamma: 0.1 }), { maxSteps: 100 })
 * run.state.centre.map((v) => Math.round(v)) // => [2, 3, 4]
 * ```
 */
export function softDtwBarycentreAlgorithm(
  x: unknown,
  options: SoftDtwBarycentreOptions = {},
): Algorithm<SoftDtwBarycentreState, keyof SoftDtwBarycentreChannels> {
  const series = seriesList(x, 'softDtwBarycentre')
  const gamma = options.gamma ?? 1
  if (!(gamma > 0)) throw new OmaiError('value', `softDtwBarycentre: gamma must be positive, got ${gamma}`)
  const solver = smoothSolverConfig(options.solver ?? { kind: 'lbfgs' })
  const x0 = startingAverage(series, options.init, undefined)
  const evaluate = (centre: ArrayLike<number>): { value: number; gradient: number[] } => {
    const at = asTensor(Array.from(centre), 'float64')
    const found = series.map((s) => ({ s, ...softAlign(at, s, gamma) }))
    return {
      value: found.reduce((total, f) => total + f.value / series.length, 0),
      gradient: toFlat(mean(stack(found.map((f) => softDtwGradients(at, f.s, f.expected).x)), 0)),
    }
  }
  return slotAlgorithm<SoftDtwBarycentreState>({
    name: 'soft-dtw-barycentre',
    config: { series: series.length, gamma, solver } as Json,
    schema: {
      metrics: {
        objective: {
          description: 'the mean soft-DTW value of the series against the average',
          direction: 'lower',
          quantity: 'objective',
        },
      },
      tensors: { centre: { role: 'output', description: 'the average', shape: [x0.length] } },
    },
    problem: {
      objective: analyticObjective({
        value: (z) => evaluate(z).value,
        gradient: (z) => evaluate(z).gradient,
      }),
      x0,
    },
    solver,
    tol: options.tol ?? 1e-5,
    view: (r) => ({
      centre: Array.from(r.x),
      cost: r.value,
      gradient: r.grad.reduce((a, b) => Math.max(a, Math.abs(b)), 0),
    }),
    observe: (s) => ({
      metrics: { objective: s.cost },
      tensors: { centre: { role: 'output', value: s.centre, shape: [s.centre.length] } },
    }),
  })
}

/**
 * The soft-DTW average of series.
 *
 * @param x - The series.
 * @param options - As {@link softDtwBarycentreAlgorithm}, and the most steps (default 200).
 * @returns The average and its cost.
 * @example
 * ```ts
 * import { softDtwBarycentre } from 'omai-engine/timeseries'
 * softDtwBarycentre([[1, 2, 3], [3, 4, 5]], { gamma: 0.1 }).centre.map((v) => Math.round(v)) // => [2, 3, 4]
 * ```
 */
export function softDtwBarycentre(
  x: unknown,
  options: SoftDtwBarycentreOptions & { readonly maxSteps?: number } = {},
): Barycentre {
  const run = runAlgorithm(softDtwBarycentreAlgorithm(x, options), { maxSteps: options.maxSteps ?? 200 })
  return { centre: run.state.centre, cost: run.state.cost, steps: run.steps }
}
