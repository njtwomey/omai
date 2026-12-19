/**
 * Simulation-based calibration as a method: one replication per step (draw the parameters and the data, fit, rank the
 * truth), the ranks so far as the state, so a page can run it within a time budget, take a snapshot a second and show the
 * rank histograms and the ECDF difference fill in while it goes. It is the replications of {@link sbc} made steppable,
 * resumable and cancellable like the inference methods, with their budget and snapshot knobs; the result at any step is
 * the same tests of the ranks so far.
 */

import type { Json } from '../../base/index.ts'
import { dict } from '../../space/index.ts'
import {
  type ChannelTable,
  type Config,
  type CountSteps,
  channelSources,
  defineMethod,
  type Method,
  type ObservableMethod,
  observableMethod,
  stepChannels,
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
}

/** The tests of the ranks so far, and how many replications were lost (left out of the ranks). */
export interface SbcMethodResult extends SbcResult {
  readonly lost: number
}

/** What {@link sbcMethod} takes: the simulator and the fit of {@link sbc}, and how many replications it may take. */
export interface SbcMethodOptions<D>
  extends Pick<SbcOptions<D>, 'simulate' | 'fit' | 'numRanks' | 'bins' | 'alpha' | 'nullSimulations'> {
  /** The method's name (default `sbc`). */
  readonly name?: string
  /** The replications the run ends after (default 1000: the budget usually ends it first). */
  readonly replications?: number
}

/** The paths an SBC run logs. */
export type SbcPath = 'sbc/replications'

/** What a calibration run can report. */
export interface SbcChannels {
  readonly 'sbc/replications': CountSteps
}

const sbcChannels: ChannelTable<SbcChannels> = {
  'sbc/replications': stepChannels.integer('the replications done'),
}

/** A calibration method, with a reading of its state as the tests of the ranks so far. */
export type SbcMethod = ObservableMethod<
  Method<SbcState, Config, SbcPath> & {
    /**
     * The tests of the ranks of a state (a snapshot's, say), or `undefined` before the tenth replication that gave
     * numbers.
     */
    result(state: SbcState): SbcMethodResult | undefined
  },
  SbcChannels
>

/**
 * Simulation-based calibration as a steppable method: a step is one replication, the tape carries the number done, the
 * state the ranks (so it serialises and resumes), and `result(state)` gives the histograms, tests and diagnosis of the ranks
 * so far from the tenth replication on. Run it with `runAnytimeAsync` and a time budget and read `result` at each snapshot.
 * The null distribution of the ECDF statistic is simulated with `nullSimulations` (default 400: a snapshot's p-value is a
 * guide, and a smaller number keeps it cheap).
 *
 * @param options - The simulator, the fit, `numRanks`, the key and the budget of replications.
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
  const method = defineMethod<SbcState, Config, SbcPath>({
    name,
    config: withAnytime(dict({})),
    make: () => ({
      name,
      config: {},
      init: () => ({ ranks: {}, done: 0 }),
      step: (state, ctx) => {
        const ranks: Record<string, number[]> = { ...state.ranks }
        let bad = false
        const simulate: typeof options.simulate = (k) => {
          const sim = options.simulate(k)
          bad ||= !Object.values(sim.truth).every((v) => Number.isFinite(v))
          return sim
        }
        const fit: typeof options.fit = (data, k) => {
          const draws = options.fit(data, k)
          bad ||= !Object.values(draws).every((d) => Array.prototype.every.call(d, Number.isFinite))
          return draws
        }
        const replication = sbcReplication({ simulate, fit, numRanks: options.numRanks, key: ctx.key }, 0)
        // The rank of a comparison with a NaN is 0: a lost replication's ranks would pile up at the left edge.
        if (!bad) for (const [q, rank] of Object.entries(replication)) ranks[q] = [...(ranks[q] ?? []), rank]
        ctx.log('sbc/replications', state.done + 1)
        const lost = (state.lost ?? 0) + (bad ? 1 : 0)
        return { ranks, done: state.done + 1, ...(lost > 0 ? { lost } : {}) }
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
        }) as unknown as Json,
      deserialise: (json) => json as unknown as SbcState,
    }),
    contract: channelSources(sbcChannels),
  })
  return observableMethod({ ...method, result }, sbcChannels)
}
