/**
 * The tree-structured Parzen estimator as a steppable algorithm whose states show its reasoning: the observations and
 * their losses, which of them form the good group and the threshold that splits them, the good and bad densities and
 * their ratio along each parameter, the candidates drawn from the good density with their scores, and the
 * configuration taken next. The model is Optuna's (`tpe.ts`, `parzen.ts`), so the states are what its sampler would
 * compute at each trial.
 */

import { type Json, nanArgmaxOf } from '../base/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import { type Space, type SpaceValue, sample } from '../space/index.ts'
import { exp, linspace, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type CandidateTally,
  type ChannelTable,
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
import { assemble, type Leaf, leavesOf } from './_leaves.ts'
import { type ParzenEstimator, parzenLogPdf } from './parzen.ts'
import { createStudy, type Trial } from './study.ts'
import { type TpeOptions, tpeProposal } from './tpe.ts'

/** The good and bad densities of TPE along one parameter, and their ratio, at points of its range. */
export interface TpeMarginal {
  /** The parameter's path. */
  readonly path: string
  /** Points of its range in natural units (option indices for an option). */
  readonly at: readonly number[]
  /** The density l of the good group, g of the rest, and l / g, at those points (masses for integers and options). */
  readonly good: readonly number[]
  readonly bad: readonly number[]
  readonly ratio: readonly number[]
}

/** A state of {@link tpeAlgorithm}. */
export interface TpeState {
  /** Steps taken (evaluations so far). */
  readonly t: number
  /** The configurations evaluated, in order, and their losses. */
  readonly observations: readonly SpaceValue[]
  readonly losses: readonly number[]
  /** Which observations form the good group of the model behind `next` (all false during the start-up draws). */
  readonly good: readonly boolean[]
  /** The largest loss in the good group (NaN during the start-up draws). */
  readonly threshold: number
  /** The densities along each parameter that varies (empty during the start-up draws). */
  readonly marginals: readonly TpeMarginal[]
  /** The candidates drawn from the good density and their log density ratios (the first group of parameters). */
  readonly candidates: readonly SpaceValue[]
  readonly scores: readonly number[]
  /** The configuration to evaluate next, and whether it was drawn at random (a start-up draw). */
  readonly next: SpaceValue
  readonly random: boolean
  /** The smallest loss so far and its configuration (Infinity and undefined before any). */
  readonly best: number
  readonly incumbent: SpaceValue | undefined
  /** The evaluations, by whether the loss was a number: a NaN one is a failed trial and is never the best. */
  readonly tally: CandidateTally
}

/** Options of {@link tpeAlgorithm}: the sampler's options, and the resolution of the densities in the states. */
export interface TpeAlgorithmOptions extends TpeOptions {
  /** Points at which each numeric parameter's densities are given (default 101). */
  readonly resolution?: number
}

/** The points of a leaf's range where its marginal densities are shown, in natural units. */
function pointsOf(leaf: Leaf, resolution: number): number[] {
  if (leaf.kind === 'categorical') return toFlat(linspace(0, leaf.n - 1, leaf.n))
  const raw = leaf.log
    ? exp(linspace(Math.log(leaf.low), Math.log(leaf.high), resolution))
    : linspace(leaf.low, leaf.high, resolution)
  const step = leaf.step
  if (step === undefined) return toFlat(raw)
  // Stepped leaves (integers included) at the lattice points the range holds, at most `resolution` of them.
  const lattice = Math.floor((leaf.high - leaf.low) / step + 1e-9) + 1
  if (lattice <= resolution) return toFlat(linspace(leaf.low, leaf.low + (lattice - 1) * step, lattice))
  const snapped = toFlat(raw).map((v) => leaf.low + Math.round((v - leaf.low) / step) * step)
  return [...new Set(snapped)]
}

/** The density of one column of a Parzen estimator: the same weights and that column's kernels. */
function marginalOf(pe: ParzenEstimator, column: number, at: readonly number[]): number[] {
  const leaf = pe.leaves[column] as Leaf
  const kernels = pe.kernels[column] as ParzenEstimator['kernels'][number]
  const one: ParzenEstimator = { leaves: [leaf], weights: pe.weights, kernels: [kernels] }
  return parzenLogPdf(
    one,
    at.map((v) => [v]),
  ).map(Math.exp)
}

/** What {@link tpeAlgorithm} writes. */
export interface TpeChannels {
  readonly best: RealSteps
  readonly loss: RealSteps
  readonly threshold: RealSteps
  /** The configurations, as JSON (they are {@link SpaceValue}s). */
  readonly params: Stepped<readonly Json[]>
}

/**
 * The channels of {@link tpeAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { tpeChannels } from 'omai-engine/tune'
 * Object.keys(tpeChannels) // => ['best', 'loss', 'threshold', 'params']
 * ```
 */
export const tpeChannels: ChannelTable<TpeChannels> = {
  best: stepChannels.real('the smallest loss so far', 'lower'),
  loss: stepChannels.real('the loss of the last evaluation', 'lower'),
  threshold: stepChannels.real('the largest loss in the good group'),
  params: stepChannel('the configuration tried at this step', valueTypes.json()),
}

/**
 * The tree-structured Parzen estimator (Bergstra et al. 2011) as an `Algorithm` minimising a function over a space,
 * one evaluation per step, with Optuna's defaults (`nStartupTrials` 10 random draws, gamma(n) = min(ceil(0.1 n), 25)
 * good trials, 24 candidates, prior weight 1, magic clip, joint densities): each state holds the observations and
 * losses, the good group and its threshold, the good and bad densities l and g with their ratio along each parameter
 * (`marginals`, the exact marginals of the joint estimators), the candidates drawn from l with their scores
 * log l - log g, and the configuration taken next (the candidate with the largest ratio). The proposal is
 * `tpeProposal`, what `tpeSampler` asks a study, so a run here takes the configurations a study with that sampler
 * would. An evaluation that returns NaN is a failed trial, as in a study: it is counted in `tally`, the model does not
 * see it and it is never the best. Keys: step t evaluates with `foldIn(stepKey, 0)` and proposes with
 * `foldIn(stepKey, 1)`.
 *
 * @param objective - The function to minimise, of a configuration and a key.
 * @param space - The search space.
 * @param options - The sampler's options (start-up draws, candidates, gamma, weights, prior, multivariate) and the
 *   resolution of the densities.
 * @returns The algorithm.
 * @concept tree-structured-parzen-estimator
 * @reference Bergstra, Bardenet, Bengio and Kegl (2011), Algorithms for hyper-parameter optimization, NeurIPS;
 *   Watanabe (2023), Tree-structured Parzen estimator: understanding its algorithm components.
 * @index algorithm TPE minimisation with the good and bad densities in every state.
 * @example
 * ```ts
 * import { tpeAlgorithm } from 'omai-engine/tune'
 * import { real } from 'omai-engine/space'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const alg = tpeAlgorithm((x) => ((x as number) - 0.3) ** 2, real(0, 1))
 * const { state } = runAlgorithm(alg, { maxSteps: 30, seed: 0 })
 * state.observations.length // => 30
 * state.best < 1e-3 // => true
 * ```
 */
export function tpeAlgorithm(
  objective: (params: SpaceValue, key: Key) => number,
  space: Space,
  options: TpeAlgorithmOptions = {},
): Algorithm<TpeState, keyof TpeChannels> {
  const resolution = options.resolution ?? 101
  const leaves = leavesOf(space)
  const points = leaves.map((l) => pointsOf(l, resolution))

  const propose = (t: number, observations: readonly SpaceValue[], losses: readonly number[], key: Key): TpeState => {
    const tally = tallyOf(losses)
    const bestIndex = nanArgmaxOf(losses.map((v) => -v))
    const best = bestIndex < 0 ? Number.POSITIVE_INFINITY : (losses[bestIndex] as number)
    const incumbent = bestIndex < 0 ? undefined : observations[bestIndex]
    // As in a study, a configuration with no loss is a failed trial, which the model does not see.
    const trials: Trial[] = observations.map((params, number) => {
      const loss = losses[number] as number
      const lost = Number.isNaN(loss)
      return {
        number,
        params,
        state: lost ? 'failed' : 'complete',
        values: lost ? [] : [loss],
        intermediate: [],
        source: 'tpe',
      }
    })
    const proposal = tpeProposal(createStudy(space, { trials }), key, options)
    if (proposal === undefined) {
      return {
        t,
        observations,
        losses,
        good: losses.map(() => false),
        threshold: Number.NaN,
        marginals: [],
        candidates: [],
        scores: [],
        next: sample(space, key),
        random: true,
        best,
        incumbent,
        tally,
      }
    }
    const below = new Set(proposal.split.below.map((tr) => tr.number))
    const good = losses.map((_, i) => below.has(i))
    const threshold = losses.reduce((m, v, i) => (good[i] === true ? Math.max(m, v) : m), Number.NEGATIVE_INFINITY)
    const marginals: TpeMarginal[] = []
    for (const g of proposal.groups) {
      for (const [c, j] of g.columns.entries()) {
        const at = points[j] as number[]
        const l = marginalOf(g.below, c, at)
        const b = marginalOf(g.above, c, at)
        marginals.push({ path: (leaves[j] as Leaf).path, at, good: l, bad: b, ratio: l.map((v, i) => v / (b[i] ?? 1)) })
      }
    }
    const first = proposal.groups[0]
    const chosen = leaves.map((_, j) => {
      for (const g of proposal.groups) {
        const c = g.columns.indexOf(j)
        if (c >= 0) return (g.candidates[g.pick] as readonly number[])[c] as number
      }
      return Number.NaN
    })
    const candidates =
      first === undefined
        ? []
        : first.candidates.map((row) => {
            const natives = [...chosen]
            for (const [c, j] of first.columns.entries()) natives[j] = row[c] as number
            return assemble(space, leaves, natives)
          })
    return {
      t,
      observations,
      losses,
      good,
      threshold,
      marginals,
      candidates,
      scores: first?.scores ?? [],
      next: proposal.params,
      random: false,
      best,
      incumbent,
      tally,
    }
  }

  return {
    name: 'tpe',
    config: {
      nStartupTrials: options.nStartupTrials ?? 10,
      nEiCandidates: options.nEiCandidates ?? 24,
      multivariate: options.multivariate ?? true,
      resolution,
    },
    schema: channels({
      metrics: {
        best: { description: tpeChannels.best.description, direction: 'lower' },
        loss: { description: tpeChannels.loss.description, direction: 'lower', quantity: 'objective' },
        threshold: { description: tpeChannels.threshold.description },
      },
      messages: { params: { description: tpeChannels.params.description } },
    }),
    init: (key) => propose(0, [], [], foldIn(key, 1)),
    step: (s, ctx) => {
      const loss = objective(s.next, foldIn(ctx.key, 0))
      return propose(s.t + 1, [...s.observations, s.next], [...s.losses, loss], foldIn(ctx.key, 1))
    },
    tally: (s) => s.tally,
    observe: (s): ObservationOf<TpeChannels> => ({
      metrics: {
        best: s.best,
        loss: s.losses.at(-1) ?? Number.NaN,
        ...(Number.isFinite(s.threshold) ? { threshold: s.threshold } : {}),
      },
      // Nothing has been tried at step 0.
      ...(s.t === 0 ? {} : { messages: [{ kind: 'params', payload: s.observations.at(-1) as Json }] }),
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (json) => stateFromJson(json) as TpeState,
  }
}
