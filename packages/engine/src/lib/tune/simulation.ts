/**
 * A simulator of multi-fidelity schedules: successive halving, Hyperband and ASHA (`schedules.ts`) run over learning
 * curves (a table of losses by budget, or a function of the configuration and the budget) by one or several workers,
 * in simulated time, one finished evaluation per step. Each state holds every evaluation (configuration, bracket, rung,
 * budget, loss, worker, start and end), the promotions, what is running and the incumbent, so a page can draw the
 * brackets, the timeline of the workers and the way a schedule spends its budget.
 */

import { OmaiError } from '../base/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import { int } from '../space/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
} from '../trace/index.ts'
import { type Assignment, type FidelitySchedule, nextParallelAssignment } from './schedules.ts'
import { createStudy, type Trial } from './study.ts'

/** Learning curves as a table: the loss of each configuration at each of the budgets. */
export interface LearningCurves {
  /** The budgets, ascending. */
  readonly budgets: readonly number[]
  /** One row per configuration, one loss per budget. */
  readonly values: readonly (readonly number[])[]
}

/** Where the losses come from: a table (losses between its budgets are interpolated) or a function. */
export type CurveSource = LearningCurves | ((config: number, budget: number, key: Key) => number)

/** One evaluation: a configuration run with a budget by a worker, from `start` to `end`. */
export interface SimulatedEvaluation {
  /** Its number, in the order evaluations were assigned. */
  readonly trial: number
  /** The configuration (a row of the table, or the index the function is given). */
  readonly config: number
  readonly bracket: number
  readonly rung: number
  readonly budget: number
  readonly loss: number
  readonly worker: number
  readonly start: number
  readonly end: number
  /** The evaluation whose configuration a promotion re-runs. */
  readonly parent?: number
}

/** A promotion: a configuration moved up to the next rung at a time. */
export interface SimulatedPromotion {
  readonly from: number
  readonly to: number
  readonly config: number
  readonly rung: number
  readonly time: number
}

/** A state of {@link simulateSchedule}. */
export interface SimulationState {
  /** The simulated time: the end of the last evaluation to finish. */
  readonly time: number
  /** The finished evaluations, in the order they finished. */
  readonly evaluations: readonly SimulatedEvaluation[]
  /** The evaluations running now (their losses are known to the simulator, not yet to the schedule). */
  readonly running: readonly SimulatedEvaluation[]
  readonly promotions: readonly SimulatedPromotion[]
  /** The best finished evaluation at the largest budget reached so far. */
  readonly incumbent: SimulatedEvaluation | undefined
  /** Configurations started so far, and evaluations assigned so far. */
  readonly configs: number
  readonly assigned: number
  /** Whether the schedule has finished (or the configurations ran out and the workers are idle). */
  readonly finished: boolean
}

/** Options of {@link simulateSchedule}. */
export interface SimulationOptions {
  /** Workers running evaluations in parallel (default 1). */
  readonly workers?: number
  /** The time an evaluation takes (default its budget: training from scratch at each rung). */
  readonly cost?: (budget: number, config: number) => number
  /** The most configurations to start (default the rows of a table; unlimited for a function). */
  readonly maxConfigs?: number
}

/** The loss of a table's configuration at a budget, interpolated linearly between the budgets (flat beyond them). */
function lossAt(curves: LearningCurves, config: number, budget: number): number {
  const row = curves.values[config] as readonly number[]
  const b = curves.budgets
  if (budget <= (b[0] as number)) return row[0] as number
  for (let i = 1; i < b.length; i++) {
    const hi = b[i] as number
    if (budget <= hi) {
      const lo = b[i - 1] as number
      const w = (budget - lo) / (hi - lo)
      return (1 - w) * (row[i - 1] as number) + w * (row[i] as number)
    }
  }
  return row.at(-1) as number
}

/** What {@link simulateSchedule} writes. */
export interface SimulateScheduleChannels {
  readonly time: RealSteps
  readonly evaluations: RealSteps
  readonly incumbent: RealSteps
  readonly busy: CountSteps
}

/**
 * The channels of {@link simulateSchedule}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { simulateScheduleChannels } from 'omai-engine/tune'
 * Object.keys(simulateScheduleChannels) // => ['time', 'evaluations', 'incumbent', 'busy']
 * ```
 */
export const simulateScheduleChannels: ChannelTable<SimulateScheduleChannels> = {
  time: stepChannels.real('the simulated time'),
  evaluations: stepChannels.real('finished evaluations'),
  incumbent: stepChannels.real('the best loss at the largest budget reached', 'lower'),
  busy: stepChannels.integer('workers running an evaluation'),
}

/**
 * Run a multi-fidelity schedule over learning curves in simulated time: each idle worker asks the schedule for an
 * assignment (`nextParallelAssignment`: a new configuration at the bottom rung or a promotion, a synchronous schedule
 * waiting for its rung to finish), runs it for `cost(budget)` time units, and the losses it reports are read from the
 * curves. One step is one evaluation finishing (the earliest, ties by worker), after which the idle workers are given
 * work again. With one worker it is the sequential run a study with the schedule makes; with several it shows how
 * ASHA keeps workers busy where synchronous halving waits. Keys: a function of curves is called with
 * `foldIn(stepKey, i)` for the i-th evaluation assigned in a step.
 *
 * @param curves - The learning curves: a table, or a function of the configuration, the budget and a key.
 * @param schedule - Successive halving, Hyperband or ASHA.
 * @param options - Workers, the cost of an evaluation and the most configurations to start.
 * @returns The algorithm; it ends when the schedule has finished, or when no configuration is left to start and the
 *   workers are idle (an ASHA schedule over a function needs `maxConfigs` or a step budget).
 * @throws OmaiError with code `value` for fewer than one worker, a table with no budgets or ragged rows, or a cost
 *   that is not positive.
 * @concept successive-halving
 * @reference Li et al. (2018), Hyperband; Li et al. (2020), A system for massively parallel hyperparameter tuning (ASHA).
 * @index algorithm Simulate successive halving, Hyperband or ASHA over learning curves with workers.
 * @example
 * ```ts
 * import { simulateSchedule, successiveHalvingSchedule } from 'omai-engine/tune'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const curves = { budgets: [1, 2, 4], values: [[0.9, 0.8, 0.7], [0.5, 0.4, 0.3], [0.8, 0.6, 0.2], [0.7, 0.7, 0.7]] }
 * const schedule = successiveHalvingSchedule({ nConfigs: 4, maxResource: 4, reductionFactor: 2 })
 * const { state } = runAlgorithm(simulateSchedule(curves, schedule, { workers: 2 }), { maxSteps: 50 })
 * state.evaluations.map((e) => e.budget) // => [1, 1, 1, 1, 2, 2, 4]
 * state.incumbent?.config // => 1
 * ```
 */
export function simulateSchedule(
  curves: CurveSource,
  schedule: FidelitySchedule,
  options: SimulationOptions = {},
): Algorithm<SimulationState, keyof SimulateScheduleChannels> {
  const workers = options.workers ?? 1
  if (!(Number.isInteger(workers) && workers >= 1))
    throw new OmaiError('value', 'simulateSchedule: workers must be a positive integer')
  const table = typeof curves === 'function' ? undefined : curves
  if (table !== undefined) {
    if (table.budgets.length === 0) throw new OmaiError('value', 'simulateSchedule: the table needs budgets')
    if (table.values.some((r) => r.length !== table.budgets.length))
      throw new OmaiError('value', 'simulateSchedule: every row needs one loss per budget')
  }
  const maxConfigs = options.maxConfigs ?? table?.values.length ?? Number.POSITIVE_INFINITY
  const cost = options.cost ?? ((budget: number) => budget)
  const space = int(0, 2 ** 31 - 1)

  const lossOf = (config: number, budget: number, key: Key): number =>
    typeof curves === 'function' ? curves(config, budget, key) : lossAt(curves, config, budget)

  /** Give the idle workers work at the current time. */
  const fill = (s: SimulationState, key: Key): SimulationState => {
    const running = [...s.running]
    const promotions = [...s.promotions]
    let configs = s.configs
    let assigned = s.assigned
    const trials: Trial[] = s.evaluations.map((e) => ({
      number: e.trial,
      params: e.config,
      state: 'complete',
      values: [e.loss],
      intermediate: [],
      source: e.parent === undefined ? 'sampled' : 'promoted',
      budget: e.budget,
      bracket: e.bracket,
      rung: e.rung,
      ...(e.parent === undefined ? {} : { parent: e.parent }),
    }))
    const study = createStudy(space, { trials })
    let slot = 0
    for (let w = 0; w < workers; w++) {
      if (running.some((r) => r.worker === w)) continue
      const next: Assignment | 'wait' | undefined = nextParallelAssignment(schedule, study, running)
      if (next === undefined || next === 'wait') break
      if (next.kind === 'sample' && configs >= maxConfigs) break
      const config = next.kind === 'promote' ? (next.params as number) : configs
      if (next.kind === 'sample') configs += 1
      const time = cost(next.budget, config)
      if (!(time > 0)) throw new OmaiError('value', `simulateSchedule: the cost of budget ${next.budget} is ${time}`)
      const loss = lossOf(config, next.budget, foldIn(key, slot))
      slot += 1
      running.push({
        trial: assigned,
        config,
        bracket: next.bracket,
        rung: next.rung,
        budget: next.budget,
        loss,
        worker: w,
        start: s.time,
        end: s.time + time,
        ...(next.kind === 'promote' ? { parent: next.parent } : {}),
      })
      if (next.kind === 'promote')
        promotions.push({ from: next.parent, to: assigned, config, rung: next.rung, time: s.time })
      assigned += 1
    }
    return { ...s, running, promotions, configs, assigned, finished: running.length === 0 }
  }

  const incumbentOf = (evaluations: readonly SimulatedEvaluation[]): SimulatedEvaluation | undefined => {
    const top = evaluations.reduce((m, e) => Math.max(m, e.budget), Number.NEGATIVE_INFINITY)
    return evaluations
      .filter((e) => e.budget === top)
      .reduce<SimulatedEvaluation | undefined>((b, e) => (b === undefined || e.loss < b.loss ? e : b), undefined)
  }

  return {
    name: 'schedule-simulation',
    config: { schedule: schedule.kind, workers, maxConfigs: Number.isFinite(maxConfigs) ? maxConfigs : null },
    schema: channels({
      metrics: {
        time: { description: simulateScheduleChannels.time.description, quantity: 'progress' },
        evaluations: { description: simulateScheduleChannels.evaluations.description },
        incumbent: { description: simulateScheduleChannels.incumbent.description, direction: 'lower' },
        busy: { description: simulateScheduleChannels.busy.description },
      },
    }),
    init: (key) =>
      fill(
        {
          time: 0,
          evaluations: [],
          running: [],
          promotions: [],
          incumbent: undefined,
          configs: 0,
          assigned: 0,
          finished: false,
        },
        key,
      ),
    step: (s, ctx) => {
      if (s.running.length === 0) return { ...s, finished: true }
      const first = s.running.reduce((a, r) => (r.end < a.end || (r.end === a.end && r.worker < a.worker) ? r : a))
      const evaluations = [...s.evaluations, first]
      const next: SimulationState = {
        ...s,
        time: first.end,
        evaluations,
        running: s.running.filter((r) => r !== first),
        incumbent: incumbentOf(evaluations),
      }
      return fill(next, ctx.key)
    },
    done: (s) => (s.finished ? 'completed' : undefined),
    reason: (s) => `every assignment of the schedule has finished (${s.evaluations.length} evaluations)`,
    observe: (s): ObservationOf<SimulateScheduleChannels> => ({
      metrics: {
        time: s.time,
        evaluations: s.evaluations.length,
        busy: s.running.length,
        ...(s.incumbent === undefined ? {} : { incumbent: s.incumbent.loss }),
      },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (json) => stateFromJson(json) as SimulationState,
  }
}
