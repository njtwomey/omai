/**
 * Simulation-based calibration as a method: one replication per step (draw the parameters and the data, fit, rank the
 * truth), the ranks so far as the state, so a page can run it within a time budget, take a snapshot a second and show the
 * rank histograms and the ECDF difference fill in while it goes. It is the replications of {@link sbc} made steppable,
 * resumable and cancellable like the inference methods, with their budget and snapshot knobs; the result at any step is
 * the same tests of the ranks so far. Given `share` (the posterior mass denser than the truth), the same replications
 * give the expected coverage of the posterior's highest-density regions too, read from the same state.
 */

import type { Json } from '../../base/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import { dict } from '../../space/index.ts'
import { tensor } from '../../tensor/index.ts'
import {
  type ChannelTable,
  type Config,
  type CountSteps,
  channelSources,
  defineMethod,
  Log,
  type Method,
  type ObservableMethod,
  observableMethod,
  onlyWhen,
  type RealSteps,
  stepChannels,
  type TensorSteps,
} from '../../trace/index.ts'
import { withAnytime } from '../inference/method.ts'
import { type SbcOptions, type SbcResult, sbcReplication, sbcSummary } from './sbc.ts'

/** The state of a calibration run: the ranks of each quantity so far, one per replication that gave numbers. */
export interface SbcState {
  readonly ranks: Record<string, number[]>
  readonly done: number
  /**
   * The replications with a true value or a posterior draw that is not a finite number: their ranks mean nothing, so
   * they are left out of `ranks`.
   */
  readonly lost?: number
  /** With `share`: the posterior mass denser than the truth, one per replication that gave numbers. */
  readonly shares?: number[]
}

/** The tests of the ranks so far, and how many replications were lost (left out of the ranks). */
export interface SbcMethodResult extends SbcResult {
  readonly lost: number
}

/** How often the truth fell inside the highest-density region of each level. */
export interface Coverage {
  readonly levels: readonly number[]
  /** The share of replications whose truth was inside the region of that level: the level itself when calibrated. */
  readonly coverage: readonly number[]
  /** The binomial standard error of each share under calibration, `sqrt(level (1 - level) / replications)`. */
  readonly standardErrors: readonly number[]
  /** For each replication, the posterior mass with a higher density than the truth: uniform when calibrated. */
  readonly ranks: readonly number[]
  readonly replications: number
}

/**
 * The expected coverage of highest-density regions from the posterior mass denser than the truth in each replication:
 * the truth is in the region of level `c` exactly when that mass is below `c`.
 *
 * @param shares - The mass denser than the truth, one per replication.
 * @param levels - The credibility levels (default 0.5, 0.8, 0.9, 0.95).
 * @returns The coverage at each level, with its standard error under calibration.
 * @concept posterior-validation
 * @example
 * ```ts
 * import { coverageOf } from 'omai-engine/probprog/validation'
 * coverageOf([0.1, 0.3, 0.6, 0.9], [0.5]).coverage // => [0.5]
 * ```
 */
export function coverageOf(shares: readonly number[], levels: readonly number[] = [0.5, 0.8, 0.9, 0.95]): Coverage {
  const n = shares.length
  const coverage = levels.map((level) => shares.filter((s) => s < level).length / Math.max(1, n))
  const standardErrors = levels.map((level) => Math.sqrt((level * (1 - level)) / Math.max(1, n)))
  return { levels: [...levels], coverage, standardErrors, ranks: [...shares], replications: n }
}

/** What {@link sbcMethod} takes: the simulator and the fit of {@link sbc}, and how many replications it may take. */
export interface SbcMethodOptions<D>
  extends Pick<SbcOptions<D>, 'simulate' | 'fit' | 'numRanks' | 'bins' | 'alpha' | 'nullSimulations'> {
  /** The method's name (default `sbc`). */
  readonly name?: string
  /** The replications the run ends after (default 1000: the budget usually ends it first). */
  readonly replications?: number
  /**
   * The posterior mass with a higher density than the truth at a replication's data (for the expected coverage of
   * highest-density regions, which looks at all the quantities together).
   */
  readonly share?: (data: D, truth: Readonly<Record<string, number>>, key: Key) => number
}

/** The paths an SBC run logs. */
export type SbcPath = 'sbc/replications' | 'sbc/rank' | 'sbc/lost' | 'sbc/share'

/** What a calibration run can report. */
export interface SbcChannels {
  readonly 'sbc/replications': CountSteps
  readonly 'sbc/rank': TensorSteps
  readonly 'sbc/lost': CountSteps
  readonly 'sbc/share': RealSteps
}

const sbcChannels: ChannelTable<SbcChannels> = {
  'sbc/replications': stepChannels.integer('the replications done'),
  'sbc/rank': onlyWhen(
    'the replication gave numbers',
    stepChannels.float64("the rank of each quantity's true value among the draws, at this replication", 'quantities'),
  ),
  'sbc/lost': stepChannels.integer('the replications lost so far (a true value or a draw that is not a number)'),
  'sbc/share': onlyWhen(
    'a share was given and the replication gave numbers',
    stepChannels.real('the posterior mass denser than the truth at this replication (uniform when calibrated)'),
  ),
}

/** A calibration method, with a reading of its state as the tests of the ranks so far. */
export type SbcMethod = ObservableMethod<
  Method<SbcState, Config, SbcPath> & {
    /**
     * The tests of the ranks of a state (a snapshot's, say), or `undefined` before the tenth replication that gave
     * numbers.
     */
    result(state: SbcState): SbcMethodResult | undefined
    /** The expected coverage at each level from the shares of a state, or `undefined` without `share`. */
    coverage(state: SbcState, levels?: readonly number[]): Coverage | undefined
  },
  SbcChannels
>

/**
 * Simulation-based calibration as a steppable method: a step is one replication, the tape carries the ranks of each
 * replication and the replications lost, the state the ranks (so it serialises and resumes), and `result(state)` gives
 * the histograms, tests and diagnosis of the ranks so far from the tenth replication on. With `share`, each replication
 * also records the posterior mass denser than the truth, and `coverage(state)` is the expected coverage of the
 * highest-density regions over the same replications. Run it with `runAnytimeAsync` and a time budget and read `result` at each snapshot.
 * The null distribution of the ECDF statistic is simulated with `nullSimulations` (default 400: a snapshot's p-value is a
 * guide, and a smaller number keeps it cheap).
 *
 * @param options - The simulator, the fit, `numRanks`, the budget of replications and, for coverage, `share`.
 * @returns The method.
 * @concept posterior-validation
 * @index estimator Simulation-based calibration, one replication per step, with the tests of the ranks so far.
 * @example
 * ```ts
 * import { sbcMethod } from 'omai-engine/probprog/validation'
 * import { foldIn, normal } from 'omai-engine/random'
 * import { item } from 'omai-engine/tensor'
 * import { session } from 'omai-engine/trace'
 * const method = sbcMethod({
 *   numRanks: 19, replications: 40,
 *   simulate: (k) => { const m = item(normal(foldIn(k, 0), [])); return { data: m + item(normal(foldIn(k, 1), [])), truth: { m } } },
 *   fit: (y, k) => ({ m: Array.from(normal(k, [19], { loc: y / 2, scale: Math.SQRT1_2 }).data) }),
 * })
 * const s = session(method, { steps: 40, mode: 'eager' })
 * [s.t, method.result(s.state)?.passes] // => [40, true]
 * ```
 */
export function sbcMethod<D>(options: SbcMethodOptions<D>): SbcMethod {
  const total = options.replications ?? 1000
  const name = options.name ?? 'sbc'
  const result = (state: SbcState): SbcMethodResult | undefined => {
    const lost = state.lost ?? 0
    if (state.done - lost < 10) return undefined
    const summary = sbcSummary(state.ranks, {
      numRanks: options.numRanks,
      nullSimulations: options.nullSimulations ?? 400,
      ...(options.bins === undefined ? {} : { bins: options.bins }),
      ...(options.alpha === undefined ? {} : { alpha: options.alpha }),
    })
    return { ...summary, lost }
  }
  const coverage = (state: SbcState, levels?: readonly number[]): Coverage | undefined =>
    state.shares === undefined ? undefined : coverageOf(state.shares, levels)
  const method = defineMethod<SbcState, Config, SbcPath>({
    name,
    config: withAnytime(dict({})),
    defaults: {
      'sbc/replications': Log(),
      'sbc/rank': Log({ detail: 'full' }),
      'sbc/lost': Log(),
      ...(options.share === undefined ? {} : { 'sbc/share': Log() }),
    },
    make: () => ({
      name,
      config: {},
      init: () => (options.share === undefined ? { ranks: {}, done: 0 } : { ranks: {}, done: 0, shares: [] }),
      step: (state, ctx) => {
        const ranks: Record<string, number[]> = { ...state.ranks }
        let bad = false
        let simulated: ReturnType<typeof options.simulate> | undefined
        const simulate: typeof options.simulate = (k) => {
          const sim = options.simulate(k)
          bad ||= !Object.values(sim.truth).every((v) => Number.isFinite(v))
          simulated = sim
          return sim
        }
        const fit: typeof options.fit = (data, k) => {
          const draws = options.fit(data, k)
          bad ||= !Object.values(draws).every((d) => Array.prototype.every.call(d, Number.isFinite))
          return draws
        }
        const replication = sbcReplication({ simulate, fit, numRanks: options.numRanks, key: ctx.key }, 0)
        // The share of the same replication, on a key of its own beside the simulation's and the fit's.
        const share =
          options.share === undefined || simulated === undefined || bad
            ? undefined
            : options.share(simulated.data, simulated.truth, foldIn(foldIn(ctx.key, 0), 2))
        bad ||= share !== undefined && !Number.isFinite(share)
        // The rank of a comparison with a NaN is 0: a lost replication's ranks would pile up at the left edge.
        if (!bad) {
          for (const [q, rank] of Object.entries(replication)) ranks[q] = [...(ranks[q] ?? []), rank]
          ctx.log('sbc/rank', tensor(Object.values(replication)))
          if (share !== undefined) ctx.log('sbc/share', share)
        }
        ctx.log('sbc/replications', state.done + 1)
        const lost = (state.lost ?? 0) + (bad ? 1 : 0)
        ctx.log('sbc/lost', lost)
        const shares = state.shares === undefined ? {} : { shares: bad ? state.shares : [...state.shares, share ?? 0] }
        return { ranks, done: state.done + 1, ...(lost > 0 ? { lost } : {}), ...shares }
      },
      // One dataset the fit failed on does not end the calibration: it runs to the end and is then diverged. It stops
      // early only when none of the replications up to the first result (the tenth) was good.
      done: (state) => {
        const over = state.done >= total
        const lost = state.lost ?? 0
        if (lost > 0 && (over || (lost === state.done && lost >= 10))) return 'diverged'
        return over ? 'completed' : undefined
      },
      reason: (state, _t, status) =>
        status === 'diverged'
          ? `${state.lost} of ${state.done} replications have a true value or a posterior draw that is not a finite number`
          : `the ${state.done} replications asked for were run`,
      serialise: (state) =>
        ({
          ranks: state.ranks,
          done: state.done,
          ...(state.lost === undefined ? {} : { lost: state.lost }),
          ...(state.shares === undefined ? {} : { shares: state.shares }),
        }) as unknown as Json,
      deserialise: (json) => json as unknown as SbcState,
    }),
    contract: channelSources(sbcChannels),
  })
  return observableMethod({ ...method, result, coverage }, sbcChannels)
}
