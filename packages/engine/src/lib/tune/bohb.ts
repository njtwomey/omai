/**
 * BOHB (Falkner, Klein and Hutter 2018) as a steppable algorithm: Hyperband's brackets of successive halving, run in
 * simulated time by one or several workers, whose new configurations come from a model of the results so far instead of
 * from the prior. The model is the tree-structured Parzen estimator of `parzen.ts` fitted at the largest budget with
 * enough results, a good group against a bad one; a fraction of the configurations stays random. Every state holds the
 * configurations drawn, how each was drawn (and with which model, from which candidates), the finished and the running
 * evaluations, the promotions and the incumbent.
 */

import { type Json, nanArgmaxOf, OmaiError } from '../base/index.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import { int, type Space, type SpaceValue, sample } from '../space/index.ts'
import { toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type CandidateTally,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type RealSteps,
  type Stepped,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  tallyOf,
  valueTypes,
} from '../trace/index.ts'
import { assemble, leavesOf, nativeOf } from './_leaves.ts'
import { type ParzenEstimator, type ParzenOptions, parzenEstimator, parzenSample, tpeAcquisition } from './parzen.ts'
import { type FidelitySchedule, nextParallelAssignment } from './schedules.ts'
import type { SimulatedEvaluation, SimulatedPromotion } from './simulation.ts'
import { createStudy, type Trial } from './study.ts'

/** Options of {@link bohbAlgorithm}. */
export interface BohbOptions {
  /** The fraction of the new configurations drawn from the prior whatever the model says (default 1/3). */
  readonly rho?: number
  /** The fraction of the results at the model's budget that forms the good group (default 0.15). */
  readonly topFraction?: number
  /** Candidates drawn from the good density for each configuration from the model (default 64). */
  readonly candidates?: number
  /** The factor the bandwidths of the good density are widened by when drawing candidates (default 3). */
  readonly bandwidthFactor?: number
  /** The fewest points in a group, and so the model needs this plus two results at a budget (default parameters + 1). */
  readonly minPoints?: number
  /** Workers running evaluations in parallel in simulated time (default 1). */
  readonly workers?: number
  /** The time an evaluation takes (default its budget: training from scratch at each rung). */
  readonly cost?: (budget: number, config: number) => number
  /** The options of the two Parzen estimators (default: no prior kernel and no floor on the bandwidths). */
  readonly parzen?: Omit<ParzenOptions, 'predeterminedWeights'>
}

/** How a configuration was drawn. */
export interface BohbDraw {
  /** The configuration (its index in the state's `points`). */
  readonly config: number
  /** `'startup'`: no budget had enough results yet; `'random'`: the random fraction; `'model'`: from the model. */
  readonly source: 'startup' | 'random' | 'model'
  /** The budget of the model behind a draw from the model (null otherwise). */
  readonly modelBudget: number | null
  /** The log density ratios log l - log g of the candidates, and the one taken (empty and -1 unless from the model). */
  readonly scores: readonly number[]
  readonly picked: number
}

/** The model of the results so far: the good and the bad group at one budget. */
export interface BohbModel {
  /** The budget it was fitted at: the largest with enough results. */
  readonly budget: number
  /** The results at that budget. */
  readonly results: number
  /** The configurations of the good and the bad group (the groups may overlap when results are few). */
  readonly good: readonly number[]
  readonly bad: readonly number[]
  /** The largest loss in the good group. */
  readonly threshold: number
}

/** A state of {@link bohbAlgorithm}. */
export interface BohbState {
  /** The simulated time: the end of the last evaluation to finish. */
  readonly time: number
  /** Every configuration drawn so far, in order: an evaluation's `config` is its position. */
  readonly points: readonly SpaceValue[]
  /** How each configuration was drawn. */
  readonly draws: readonly BohbDraw[]
  /** The configurations drawn at the last step. */
  readonly fresh: readonly number[]
  /** The finished evaluations, in the order they finished. */
  readonly evaluations: readonly SimulatedEvaluation[]
  /** The evaluations running now (their losses are known to the simulator, not yet to the schedule). */
  readonly running: readonly SimulatedEvaluation[]
  readonly promotions: readonly SimulatedPromotion[]
  /** The model fitted on the finished results (undefined while no budget has enough). */
  readonly model: BohbModel | undefined
  /** The best finished evaluation at the largest budget reached so far. */
  readonly incumbent: SimulatedEvaluation | undefined
  /** Configurations started, and evaluations assigned, so far. */
  readonly configs: number
  readonly assigned: number
  /** Whether the schedule has finished and nothing runs. */
  readonly finished: boolean
  /** The finished evaluations, by whether the loss was a number: a NaN one is never promoted or modelled. */
  readonly tally: CandidateTally
}

/** What {@link bohbAlgorithm} writes. */
export interface BohbChannels {
  readonly incumbent: RealSteps
  readonly loss: RealSteps
  readonly budget: RealSteps
  readonly time: RealSteps
  readonly evaluations: RealSteps
  readonly busy: CountSteps
  readonly modelBudget: RealSteps
  readonly randomFraction: RealSteps
  /** The configuration of the evaluation that finished, with its budget and loss, as JSON. */
  readonly params: Stepped<readonly Json[]>
}

/**
 * The channels of {@link bohbAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { bohbChannels } from 'omai-engine/tune'
 * Object.keys(bohbChannels).length // => 9
 * ```
 */
export const bohbChannels: ChannelTable<BohbChannels> = {
  incumbent: stepChannels.real('the best loss at the largest budget reached', 'lower'),
  loss: stepChannels.real('the loss of the evaluation that finished', 'lower'),
  budget: stepChannels.real('the budget of the evaluation that finished'),
  time: stepChannels.real('the simulated time'),
  evaluations: stepChannels.real('finished evaluations'),
  busy: stepChannels.integer('workers running an evaluation'),
  modelBudget: stepChannels.real('the budget of the model behind the draws (absent while there is none)'),
  randomFraction: stepChannels.real('the fraction of the configurations drawn without the model'),
  params: stepChannel('the configuration, budget and loss of the evaluation that finished', valueTypes.json()),
}

/** The Parzen estimator with its numerical bandwidths scaled: the density candidates are drawn from. */
function widened(pe: ParzenEstimator, factor: number): ParzenEstimator {
  return {
    ...pe,
    kernels: pe.kernels.map((k) => (k.kind === 'numerical' ? { ...k, sigmas: k.sigmas.map((s) => s * factor) } : k)),
  }
}

/** The best finished evaluation at the largest budget finished, passing over losses that are not numbers. */
function incumbentOf(evaluations: readonly SimulatedEvaluation[]): SimulatedEvaluation | undefined {
  const scored = evaluations.filter((e) => !Number.isNaN(e.loss))
  const top = scored.reduce((m, e) => Math.max(m, e.budget), Number.NEGATIVE_INFINITY)
  return scored
    .filter((e) => e.budget === top)
    .reduce<SimulatedEvaluation | undefined>((b, e) => (b === undefined || e.loss < b.loss ? e : b), undefined)
}

/**
 * BOHB (Falkner et al. 2018) as an `Algorithm`: Hyperband's brackets (a synchronous schedule of `hyperbandSchedule` or
 * `successiveHalvingSchedule`) run by `workers` in simulated time, one finished evaluation per step, with the new
 * configurations of each bracket drawn from a model. The model is built from the finished results at the largest
 * budget that has at least `minPoints + 2` of them: the best `max(minPoints, floor(topFraction n))` form the good group
 * and the worst `max(minPoints, n - good)` the bad group, each gets a Parzen estimator (the TPE densities of
 * `parzenEstimator` without its prior kernel and bandwidth floor, so the log densities are summed in log space and a
 * far candidate cannot underflow to a ratio of 1), `candidates` points are drawn from the good density with its bandwidths widened by `bandwidthFactor`, and the one
 * with the largest ratio l / g is taken. A configuration is drawn from the prior instead, with probability `rho`, or
 * always while there is no model; `rho: 1` is Hyperband itself, so it is the baseline of the same loop. With several
 * workers a draw sees only the evaluations finished by then, as in a parallel run. A NaN loss is a failed evaluation:
 * it is counted in `tally`, never promoted, never modelled and never the incumbent. Conditional parameters are not
 * modelled (a configuration with an inactive one is left out of the groups). Keys: the i-th evaluation assigned in a
 * step draws with `foldIn(foldIn(stepKey, 0), i)` and evaluates with `foldIn(foldIn(stepKey, 1), i)`.
 *
 * @param objective - The loss of a configuration after a budget, with a key for its noise.
 * @param space - The search space of the configurations.
 * @param schedule - A synchronous schedule: Hyperband's brackets or successive halving.
 * @param options - The random fraction, the model's groups, candidates and bandwidths, the workers and the cost.
 * @returns The algorithm; it ends `completed` when the schedule has finished.
 * @throws OmaiError with code `value` for an ASHA schedule, a random fraction outside [0, 1], a top fraction outside
 *   (0, 1], a count that is not a positive whole number or a cost that is not positive.
 * @concept successive-halving
 * @reference Falkner, Klein and Hutter (2018), BOHB: robust and efficient hyperparameter optimization at scale.
 * @index algorithm BOHB: Hyperband brackets with configurations drawn from a TPE model.
 * @example
 * ```ts
 * import { bohbAlgorithm, hyperbandSchedule } from 'omai-engine/tune'
 * import { real } from 'omai-engine/space'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // The loss after a budget: a bowl at 0.3 that each configuration approaches as 1 / budget.
 * const loss = (x: unknown, budget: number): number => ((x as number) - 0.3) ** 2 + 1 / budget
 * const alg = bohbAlgorithm(loss, real(0, 1), hyperbandSchedule({ maxResource: 27 }))
 * const { state } = runAlgorithm(alg, { maxSteps: 200, seed: 0 })
 * state.finished // => true
 * state.evaluations.length // => 69
 * ```
 */
export function bohbAlgorithm(
  objective: (params: SpaceValue, budget: number, key: Key) => number,
  space: Space,
  schedule: FidelitySchedule,
  options: BohbOptions = {},
): Algorithm<BohbState, keyof BohbChannels> {
  const where = 'bohbAlgorithm'
  if (schedule.kind === 'asha') throw new OmaiError('value', `${where}: needs a synchronous schedule, not ASHA`)
  const leaves = leavesOf(space)
  const rho = options.rho ?? 1 / 3
  const topFraction = options.topFraction ?? 0.15
  const candidates = options.candidates ?? 64
  const bandwidthFactor = options.bandwidthFactor ?? 3
  const minPoints = options.minPoints ?? leaves.length + 1
  const workers = options.workers ?? 1
  const cost = options.cost ?? ((budget: number) => budget)
  if (!(rho >= 0 && rho <= 1)) throw new OmaiError('value', `${where}: rho must lie in [0, 1]`)
  if (!(topFraction > 0 && topFraction <= 1)) throw new OmaiError('value', `${where}: topFraction must lie in (0, 1]`)
  if (!(bandwidthFactor > 0)) throw new OmaiError('value', `${where}: bandwidthFactor must be positive`)
  for (const [name, v] of [
    ['candidates', candidates],
    ['minPoints', minPoints],
    ['workers', workers],
  ] as const)
    if (!(Number.isInteger(v) && v >= 1))
      throw new OmaiError('value', `${where}: ${name} must be a positive whole number`)
  // BOHB's densities have no prior kernel and no floor on the bandwidths: Optuna's floor, range / (n + 1), would make
  // a group of a few points nearly uniform and the model no better than the prior.
  const parzen: Omit<ParzenOptions, 'predeterminedWeights'> = {
    considerMagicClip: false,
    priorWeight: 0,
    ...options.parzen,
  }
  const trialSpace = int(0, 2 ** 31 - 1)

  const modelOf = (
    evaluations: readonly SimulatedEvaluation[],
    points: readonly SpaceValue[],
  ): { summary: BohbModel; below: ParzenEstimator; above: ParzenEstimator } | undefined => {
    const byBudget = new Map<number, SimulatedEvaluation[]>()
    for (const e of evaluations) {
      if (!Number.isNaN(e.loss)) byBudget.set(e.budget, [...(byBudget.get(e.budget) ?? []), e])
    }
    const enough = [...byBudget.keys()].filter((b) => (byBudget.get(b)?.length ?? 0) >= minPoints + 2)
    if (enough.length === 0) return undefined
    const budget = Math.max(...enough)
    const ranked = [...(byBudget.get(budget) ?? [])].sort((a, b) => a.loss - b.loss || a.config - b.config)
    const n = ranked.length
    const nGood = Math.max(minPoints, Math.floor(topFraction * n + 1e-12))
    const nBad = Math.max(minPoints, n - nGood)
    const good = ranked.slice(0, nGood)
    const bad = ranked.slice(Math.max(0, n - nBad))
    const rows = (group: readonly SimulatedEvaluation[]): number[][] =>
      group.flatMap((e) => {
        const row = nativeOf(space, points[e.config] as SpaceValue)
        return row.some(Number.isNaN) ? [] : [row]
      })
    return {
      summary: {
        budget,
        results: n,
        good: good.map((e) => e.config),
        bad: bad.map((e) => e.config),
        threshold: good.at(-1)?.loss ?? Number.NaN,
      },
      below: parzenEstimator(leaves, rows(good), parzen),
      above: parzenEstimator(leaves, rows(bad), parzen),
    }
  }

  /** Give the idle workers work at the current time. */
  const fill = (s: BohbState, key: Key): BohbState => {
    const running = [...s.running]
    const promotions = [...s.promotions]
    const points = [...s.points]
    const draws = [...s.draws]
    const fresh: number[] = []
    let assigned = s.assigned
    const trials: Trial[] = s.evaluations.map((e) => ({
      number: e.trial,
      params: e.config,
      state: Number.isNaN(e.loss) ? 'failed' : 'complete',
      values: Number.isNaN(e.loss) ? [] : [e.loss],
      intermediate: [],
      source: e.parent === undefined ? 'sampled' : 'promoted',
      budget: e.budget,
      bracket: e.bracket,
      rung: e.rung,
      ...(e.parent === undefined ? {} : { parent: e.parent }),
    }))
    const study = createStudy(trialSpace, { trials })
    // Draws within a step see the same finished results.
    const model = modelOf(s.evaluations, s.points)
    let slot = 0
    for (let w = 0; w < workers; w++) {
      if (running.some((r) => r.worker === w)) continue
      const next = nextParallelAssignment(schedule, study, running)
      if (next === undefined || next === 'wait') break
      let config: number
      if (next.kind === 'promote') config = next.params as number
      else {
        config = points.length
        const k = foldIn(foldIn(key, 0), slot)
        const startup = model === undefined
        const random = !startup && (toFlat(uniform(foldIn(k, 0), [1]))[0] ?? 1) < rho
        let params: SpaceValue | undefined
        let scores: number[] = []
        let picked = -1
        if (!startup && !random) {
          const rows = parzenSample(widened(model.below, bandwidthFactor), foldIn(k, 2), candidates)
          scores = tpeAcquisition(model.below, model.above, rows)
          picked = nanArgmaxOf(scores)
          if (picked >= 0) params = assemble(space, leaves, rows[picked] as number[])
        }
        const fromModel = params !== undefined
        points.push(params ?? sample(space, foldIn(k, 1)))
        draws.push({
          config,
          source: startup ? 'startup' : fromModel ? 'model' : 'random',
          modelBudget: fromModel ? (model?.summary.budget ?? null) : null,
          scores: fromModel ? scores : [],
          picked: fromModel ? picked : -1,
        })
        fresh.push(config)
      }
      const time = cost(next.budget, config)
      if (!(time > 0)) throw new OmaiError('value', `${where}: the cost of budget ${next.budget} is ${time}`)
      running.push({
        trial: assigned,
        config,
        bracket: next.bracket,
        rung: next.rung,
        budget: next.budget,
        loss: objective(points[config] as SpaceValue, next.budget, foldIn(foldIn(key, 1), slot)),
        worker: w,
        start: s.time,
        end: s.time + time,
        ...(next.kind === 'promote' ? { parent: next.parent } : {}),
      })
      if (next.kind === 'promote')
        promotions.push({ from: next.parent, to: assigned, config, rung: next.rung, time: s.time })
      slot += 1
      assigned += 1
    }
    return {
      ...s,
      points,
      draws,
      fresh,
      running,
      promotions,
      model: model?.summary,
      configs: points.length,
      assigned,
      finished: running.length === 0,
    }
  }

  return {
    name: 'bohb',
    config: {
      schedule: schedule.kind,
      brackets: schedule.brackets.length,
      rho,
      topFraction,
      candidates,
      bandwidthFactor,
      minPoints,
      workers,
    },
    schema: channels({
      metrics: {
        incumbent: { description: bohbChannels.incumbent.description, direction: 'lower' },
        loss: { description: bohbChannels.loss.description, direction: 'lower', quantity: 'objective' },
        budget: { description: bohbChannels.budget.description },
        time: { description: bohbChannels.time.description, quantity: 'progress' },
        evaluations: { description: bohbChannels.evaluations.description, quantity: 'evaluations' },
        busy: { description: bohbChannels.busy.description },
        modelBudget: { description: bohbChannels.modelBudget.description },
        randomFraction: { description: bohbChannels.randomFraction.description },
      },
      messages: { params: { description: bohbChannels.params.description } },
    }),
    init: (key) =>
      fill(
        {
          time: 0,
          points: [],
          draws: [],
          fresh: [],
          evaluations: [],
          running: [],
          promotions: [],
          model: undefined,
          incumbent: undefined,
          configs: 0,
          assigned: 0,
          finished: false,
          tally: { succeeded: 0, nan: 0 },
        },
        key,
      ),
    step: (s, ctx) => {
      if (s.running.length === 0) return { ...s, fresh: [], finished: true }
      const first = s.running.reduce((a, r) => (r.end < a.end || (r.end === a.end && r.worker < a.worker) ? r : a))
      const evaluations = [...s.evaluations, first]
      return fill(
        {
          ...s,
          time: first.end,
          evaluations,
          running: s.running.filter((r) => r !== first),
          incumbent: incumbentOf(evaluations),
          tally: tallyOf([first.loss], s.tally),
        },
        ctx.key,
      )
    },
    done: (s) => (s.finished ? 'completed' : undefined),
    reason: (s) => `every assignment of the schedule has finished (${s.evaluations.length} evaluations)`,
    tally: (s) => s.tally,
    observe: (s): ObservationOf<BohbChannels> => {
      const last = s.evaluations.at(-1)
      const random = s.draws.filter((d) => d.source !== 'model').length
      return {
        metrics: {
          time: s.time,
          evaluations: s.evaluations.length,
          busy: s.running.length,
          ...(s.incumbent === undefined ? {} : { incumbent: s.incumbent.loss }),
          ...(last === undefined ? {} : { loss: last.loss, budget: last.budget }),
          ...(s.model === undefined ? {} : { modelBudget: s.model.budget }),
          ...(s.configs === 0 ? {} : { randomFraction: random / s.configs }),
        },
        ...(last === undefined
          ? {}
          : {
              messages: [
                {
                  kind: 'params',
                  payload: stateToJson({
                    params: s.points[last.config],
                    budget: last.budget,
                    loss: last.loss,
                    bracket: last.bracket,
                    rung: last.rung,
                  }) as Json,
                },
              ],
            }),
      }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (json) => stateFromJson(json) as BohbState,
  }
}
