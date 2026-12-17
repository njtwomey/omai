/**
 * Beam search over abstract states with a user-supplied writer and scorer, the search that reasoning models run over
 * solution steps: write several next steps from each kept prefix, score every candidate (a process reward model, a
 * value estimate), keep the best few, and repeat. Unlike `beamSearch` (a search problem with actions, costs and a
 * heuristic) and the token-level `beamSearchAlgorithm` of the decoding code, the states here are whatever the caller
 * likes and a step writes children from a random key. The run can record the whole tree with what was kept.
 */
import { OmaiError } from '../base/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import {
  type Algorithm,
  type CandidateTally,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  scalar,
  stepChannels,
  type TraceSchema,
  tallyOf,
  withContract,
} from '../trace/index.ts'
import type { SearchRunOptions } from './problem.ts'

/** Options of {@link stepBeamSearch}. */
export interface StepBeamOptions<S> extends SearchRunOptions {
  /**
   * Write `count` candidate next states from a state, using `key` for any randomness. Fewer may be returned (a
   * dead end returns none).
   */
  expand(state: S, count: number, key: Key): readonly S[]
  /** The score of a state, higher is better (a process reward, a value estimate). */
  score(state: S): number
  /** Whether a state is finished: it is kept as it is and competes with the new candidates, but is not expanded. */
  done?(state: S): boolean
  /** Prefixes kept after each step. */
  readonly width: number
  /** Candidates written from each kept prefix at a step; the first step writes `width * branching` from the root. */
  readonly branching: number
  /** The most steps taken. */
  readonly depth: number
  /** Record every candidate with its parent and whether it was kept (default false). */
  readonly record?: boolean
  /** Seeds the writer (default key 0). */
  readonly key?: Key
}

/** One candidate of the search tree. */
export interface StepBeamNode<S> {
  readonly state: S
  /** The index of the prefix it was written from in the tree, -1 for children of the root. */
  readonly parent: number
  /** The step that wrote it, from 1. */
  readonly depth: number
  readonly score: number
  /** Whether it was among the `width` kept after its step. */
  readonly kept: boolean
}

/** The outcome of {@link stepBeamSearch}. */
export interface StepBeamResult<S> {
  /** The highest-scored state of the final frontier (the root when nothing was written). */
  readonly best: S
  /** The final frontier, best first. */
  readonly frontier: readonly S[]
  /** The steps taken. */
  readonly steps: number
  /** The candidates scored, by whether their score was a number: a NaN one is ranked after every number, if kept. */
  readonly tally: CandidateTally
  /** Every candidate in the order written, when recorded. */
  readonly tree?: readonly StepBeamNode<S>[]
}

interface Live<S> {
  readonly state: S
  readonly score: number
  readonly node: number
  readonly finished: boolean
}

/** The state of {@link stepBeamSearchAlgorithm}. */
export interface StepBeamState<S> {
  readonly frontier: readonly Live<S>[]
  readonly step: number
  readonly tree: readonly StepBeamNode<S>[]
  /** The candidates written at the last step. */
  readonly candidates: number
  readonly tally: CandidateTally
}

/** The paths of {@link stepBeamSearchAlgorithm}. */
export type StepBeamPath = 'stepBeam/score' | 'stepBeam/candidates'

/** What a step-level beam search logs. */
export const stepBeamContract: Contract<StepBeamState<unknown>, StepBeamPath> = defineContract({
  'stepBeam/score': scalar({ description: 'the best score on the frontier after the step', direction: 'higher' }),
  'stepBeam/candidates': scalar({ description: 'the candidates written at the step' }),
})

/** What {@link stepBeamSearchAlgorithm} writes. */
export interface StepBeamSearchChannels {
  readonly score: RealSteps
  readonly candidates: RealSteps
  readonly 'stepBeam/score': RealSteps
  readonly 'stepBeam/candidates': RealSteps
}

/**
 * The channels of {@link stepBeamSearchAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { stepBeamSearchChannels } from 'omai-engine/search'
 * Object.keys(stepBeamSearchChannels).length // => 4
 * ```
 */
export const stepBeamSearchChannels: ChannelTable<StepBeamSearchChannels> = {
  score: stepChannels.real('the best score on the frontier', 'higher'),
  candidates: stepChannels.real('the candidates written at the step'),
  'stepBeam/score': stepChannels.real(stepBeamContract['stepBeam/score'].description, 'higher'),
  'stepBeam/candidates': stepChannels.real(stepBeamContract['stepBeam/candidates'].description),
}

/** The channels of a run: the observed score and count, and the same pair logged under the contract's paths. */
const STEP_BEAM_SCHEMA: TraceSchema = withContract(
  channels({
    metrics: {
      score: { description: stepBeamSearchChannels.score.description, direction: 'higher' },
      candidates: { description: stepBeamSearchChannels.candidates.description },
    },
  }),
  stepBeamContract,
)

/**
 * Step-level beam search as an algorithm: each step writes candidates from every unfinished kept prefix (the first
 * step `width * branching` from the root, later steps `branching` from each), scores them, and keeps the `width`
 * best among them and the finished states already kept (ties in the order written). It stops after `depth` steps or
 * when every kept state is finished. A candidate whose score is NaN is not kept, except in a search with a `done`
 * test, where it comes after every numbered one, so that a finished state beyond it can still be reached.
 *
 * @param root - The starting state (the question).
 * @param options - The writer, the scorer, the finished test, width, branching, depth, recording and key.
 * @returns The algorithm (the run's key seeds the writer: each prefix gets its own derived key).
 * @throws OmaiError with code `value` unless `width` and `branching` are positive integers and `depth` a non-negative one.
 * @concept search-over-reasoning-steps
 * @index algorithm Step-level beam search over abstract states with a scorer and a writer.
 * @example
 * ```ts
 * import { stepBeamSearchAlgorithm } from 'omai-engine/search'
 * import { add, arange, toFlat } from 'omai-engine/tensor'
 * const alg = stepBeamSearchAlgorithm(0, {
 *   expand: (s, count) => toFlat(add(arange(count), s * 10)),
 *   score: (s) => s,
 *   width: 2,
 *   branching: 2,
 *   depth: 2,
 * })
 * alg.name // => 'stepBeamSearch'
 * ```
 */
export function stepBeamSearchAlgorithm<S>(
  root: S,
  options: StepBeamOptions<S>,
): Algorithm<StepBeamState<S>, keyof StepBeamSearchChannels> {
  const { width, branching, depth } = options
  if (!Number.isInteger(width) || width < 1)
    throw new OmaiError('value', `stepBeamSearch: width must be a positive integer, got ${width}`)
  if (!Number.isInteger(branching) || branching < 1)
    throw new OmaiError('value', `stepBeamSearch: branching must be a positive integer, got ${branching}`)
  if (!Number.isInteger(depth) || depth < 0)
    throw new OmaiError('value', `stepBeamSearch: depth must be a non-negative integer, got ${depth}`)
  const record = options.record === true
  const finishedTest = options.done ?? ((): boolean => false)
  return {
    name: 'stepBeamSearch',
    config: { width, branching, depth },
    schema: STEP_BEAM_SCHEMA,
    init: () => ({
      frontier: [{ state: root, score: Number.NEGATIVE_INFINITY, node: -1, finished: false }],
      step: 0,
      tree: [],
      candidates: 0,
      tally: tallyOf([]),
    }),
    step: (s, ctx) => {
      const count = s.step === 0 ? width * branching : branching
      const written: { state: S; score: number; parent: number; finished: boolean; carried: Live<S> | undefined }[] = []
      s.frontier.forEach((live, i) => {
        if (live.finished) {
          written.push({ state: live.state, score: live.score, parent: live.node, finished: true, carried: live })
          return
        }
        const children = options.expand(live.state, count, foldIn(ctx.key, i))
        for (const child of children)
          written.push({
            state: child,
            score: options.score(child),
            parent: live.node,
            finished: finishedTest(child),
            carried: undefined,
          })
      })
      const fresh = written.filter((w) => w.carried === undefined).length
      if (fresh === 0) {
        // Nothing could be written: every kept prefix is a dead end, so the frontier is final.
        return { ...s, frontier: s.frontier.map((l) => ({ ...l, finished: true })), step: s.step + 1, candidates: 0 }
      }
      const tally = tallyOf(
        written.filter((w) => w.carried === undefined).map((w) => w.score),
        s.tally,
      )
      const scored = (i: number): number => (written[i] as (typeof written)[number]).score
      // A candidate whose score is not a number competes for no place. With a finished state to reach, it fills the
      // places the numbered ones leave.
      const order = written
        .map((_, i) => i)
        .filter((i) => options.done !== undefined || !Number.isNaN(scored(i)))
        .sort(
          (a, b) => Number(Number.isNaN(scored(a))) - Number(Number.isNaN(scored(b))) || scored(b) - scored(a) || a - b,
        )
      const kept = new Set(order.slice(0, width))
      // Tree indices of the new candidates, in the order written.
      const index = new Map<number, number>()
      const nodes: StepBeamNode<S>[] = []
      if (record) {
        written.forEach((w, i) => {
          if (w.carried !== undefined) return
          index.set(i, s.tree.length + nodes.length)
          nodes.push({ state: w.state, parent: w.parent, depth: s.step + 1, score: w.score, kept: kept.has(i) })
        })
      }
      const tree = record ? [...s.tree, ...nodes] : s.tree
      const frontier = order
        .filter((i) => kept.has(i))
        .map((i): Live<S> => {
          const w = written[i] as (typeof written)[number]
          return {
            state: w.state,
            score: w.score,
            node: w.carried === undefined ? (index.get(i) ?? -1) : w.carried.node,
            finished: w.finished,
          }
        })
      ctx.log('stepBeam/candidates', fresh)
      // Nothing written had a score: the prefixes are kept as they were, and the writer is asked again.
      if (frontier.length === 0) return { ...s, step: s.step + 1, tree, candidates: fresh, tally }
      const lead = (frontier[0] as Live<S>).score
      if (!Number.isNaN(lead)) ctx.log('stepBeam/score', lead)
      return { frontier, step: s.step + 1, tree, candidates: fresh, tally }
    },
    done: (s) => (s.step >= depth || s.frontier.every((l) => l.finished) ? 'completed' : undefined),
    tally: (s) => s.tally,
    reason: (s) => (s.step >= depth ? `the depth of ${depth} steps was reached` : 'every kept state is finished'),
    observe: (s): ObservationOf<StepBeamSearchChannels> => {
      const { score } = s.frontier[0] as Live<S>
      // The root has no score: it holds -Infinity until a candidate takes its place.
      const unscored =
        s.step === 0 ||
        Number.isNaN(score) ||
        (score === Number.NEGATIVE_INFINITY && (s.candidates === 0 || s.tally.succeeded === 0))
      return { metrics: { ...(unscored ? {} : { score }), candidates: s.candidates } }
    },
  }
}

/**
 * Step-level beam search over abstract states (see {@link stepBeamSearchAlgorithm}): the way search over reasoning steps
 * keeps a few partial solutions, extends each, and prunes by a process reward.
 *
 * @param root - The starting state (the question).
 * @param options - The writer, the scorer, the finished test, width, branching, depth, recording and key.
 * @returns The best state, the final frontier, the steps taken and, when recorded, the tree.
 * @throws OmaiError with code `value` unless `width` and `branching` are positive integers and `depth` a non-negative one.
 * @concept search-over-reasoning-steps
 * @index function Step-level beam search: write, score and keep the best prefixes.
 * @reference Snell et al. (2024), Scaling LLM test-time compute optimally can be more effective than scaling model parameters.
 * @example
 * ```ts
 * import { stepBeamSearch } from 'omai-engine/search'
 * import { add, arange, toFlat } from 'omai-engine/tensor'
 * // Build a number digit by digit; the scorer prefers 7s, and one prefix is kept: greedy search.
 * const r = stepBeamSearch(0, {
 *   expand: (s, count) => toFlat(add(arange(count), s * 10)),
 *   score: (s) => (s % 10 === 7 ? 1 : 0),
 *   width: 1,
 *   branching: 10,
 *   depth: 3,
 * })
 * r.best // => 777
 * ```
 */
export function stepBeamSearch<S>(root: S, options: StepBeamOptions<S>): StepBeamResult<S> {
  const algorithm = stepBeamSearchAlgorithm(root, options)
  const { tracer, policy, parent, runId, seed, key } = options
  const run = runAlgorithm(algorithm, {
    ...(tracer === undefined ? {} : { tracer }),
    ...(policy === undefined ? {} : { policy }),
    ...(parent === undefined ? {} : { parent }),
    ...(runId === undefined ? {} : { runId }),
    ...(seed === undefined ? {} : { seed }),
    ...(key === undefined ? {} : { key }),
    maxSteps: options.depth,
  })
  const frontier = run.state.frontier
  const result = {
    best: (frontier[0] as Live<S>).state,
    frontier: frontier.map((l) => l.state),
    steps: run.state.step,
    tally: run.state.tally,
  }
  return options.record === true ? { ...result, tree: run.state.tree } : result
}
