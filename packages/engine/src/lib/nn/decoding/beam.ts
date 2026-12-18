/**
 * Beam search for sequence models: keep the most likely partial sequences, extend each by every token, retire the ones
 * that end and rank hypotheses by a length-normalised score (GNMT's penalty). Provided as a traced
 * `beamSearchAlgorithm` and the `beamSearch` function that runs it, both honouring logit processors and token
 * constraints.
 */

import { type Json, maxOf, OmaiError } from '../../base/index.ts'
import {
  type Algorithm,
  type CandidateTally,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  runAlgorithm,
  type Stepped,
  stepChannel,
  stepChannels,
  tallyOf,
  valueTypes,
} from '../../trace/index.ts'
import type { LanguageModel } from '../language-model.ts'
import { chain, eosOf, promptIds, scoreNext } from './_shared.ts'
import type { TokenConstraint } from './constraints.ts'
import { type LogitProcessor, logProbs } from './processors.ts'

const NEG = Number.NEGATIVE_INFINITY

/** Options of {@link beamSearch}. */
export interface BeamSearchOptions {
  /** Hypotheses kept per step (default 4). */
  readonly beamWidth?: number
  /** How many finished hypotheses to return (default 1). */
  readonly numReturn?: number
  readonly maxNewTokens?: number
  /** GNMT's length penalty exponent alpha: scores are divided by ((5 + length) / 6)^alpha (default 0: none). */
  readonly lengthPenalty?: number
  readonly eosId?: number | null
  readonly processors?: readonly LogitProcessor[]
  readonly constraint?: TokenConstraint
  /**
   * Keep the search tree: every candidate with its parent, log-probability and whether it was kept (`true`; default
   * false). A number `max` (or `{ max }`) caps what a step records: its kept candidates and, best first, the pruned
   * ones while the step has recorded fewer than `max`, so the tree grows by about `max` nodes a step instead of beam
   * width times vocabulary, and every hypothesis's path stays in it.
   */
  readonly recordTree?: boolean | number | { readonly max: number }
}

/** A hypothesis of {@link beamSearch}. */
export interface Beam {
  readonly tokens: readonly number[]
  readonly generated: readonly number[]
  /** The sum of the log-probabilities of the generated tokens. */
  readonly logprob: number
  /** The length-normalised score beams are ranked by. */
  readonly score: number
  readonly finished: boolean
  /** The hypothesis's node in the search tree (when the tree is recorded). */
  readonly node?: number
}

/**
 * A node of the beam search tree: one candidate extension of a hypothesis, kept or pruned. The root (id 0, parent -1,
 * step 0) is the prompt.
 *
 * @example
 * ```ts
 * import type { BeamNode } from 'omai-engine/nn'
 * const root: BeamNode = { id: 0, parent: -1, step: 0, token: 3, tokenLogprob: 0, logprob: 0, score: 0, kept: true, finished: false }
 * root.parent // => -1
 * ```
 */
export interface BeamNode {
  readonly id: number
  /** The node this one extends (-1 for the root). */
  readonly parent: number
  /** The step that proposed it (tokens generated so far). */
  readonly step: number
  readonly token: number
  /** The log-probability of the token given its parent, and of the whole hypothesis. */
  readonly tokenLogprob: number
  readonly logprob: number
  /** The length-normalised score candidates are ranked by. */
  readonly score: number
  /** Whether it was kept among the beams (live or finished) rather than pruned. */
  readonly kept: boolean
  /** Whether it is the end-of-sequence token. */
  readonly finished: boolean
}

/**
 * The state of a beam search: the live and finished hypotheses, the best so far and, when asked, the search tree.
 *
 * @example
 * ```ts
 * import { beamSearchAlgorithm, bigramLanguageModel } from 'omai-engine/nn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const search = beamSearchAlgorithm(bigramLanguageModel([[0, 5], [5, 0]]), [0], { beamWidth: 2, maxNewTokens: 3 })
 * runAlgorithm(search, { maxSteps: 3 }).state.best?.generated // => [1, 0, 1]
 * ```
 */
export interface BeamState {
  readonly live: readonly Beam[]
  readonly done: readonly Beam[]
  readonly steps: number
  /** The best hypothesis by score among the finished and the live ones (what stopping now would return first). */
  readonly best?: Beam
  /**
   * Every candidate considered, kept or pruned (with `recordTree`; with a cap, the kept ones and the best pruned ones of
   * each step); grown in place, so keep it through `snapshot`.
   */
  readonly tree?: BeamNode[]
  /** The tokens scored after the live hypotheses, by whether their log-probability was a number: a NaN one is never kept. */
  readonly tally: CandidateTally
}

const gnmt = (logprob: number, length: number, alpha: number): number =>
  alpha === 0 ? logprob : logprob / ((5 + length) / 6) ** alpha

/** One record of the `beams` channel. */
export type LiveBeams = readonly { readonly tokens: readonly number[]; readonly score: number }[]

/** What {@link beamSearchAlgorithm} writes. */
export interface BeamSearchChannels {
  readonly bestScore: RealSteps
  readonly beams: Stepped<readonly LiveBeams[]>
}

/**
 * The channels of {@link beamSearchAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { beamSearchChannels } from 'omai-engine/nn/decoding'
 * Object.keys(beamSearchChannels) // => ['bestScore', 'beams']
 * ```
 */
export const beamSearchChannels: ChannelTable<BeamSearchChannels> = {
  bestScore: stepChannels.real('score of the best live hypothesis'),
  beams: stepChannel(
    'the live hypotheses and their scores',
    valueTypes.list(valueTypes.record({ tokens: valueTypes.list(valueTypes.integer()), score: valueTypes.real() })),
  ),
}

/**
 * Beam search as a traced {@link Algorithm}: keep the beamWidth most likely partial sequences, extend each by every
 * token, retire hypotheses that emit the end-of-sequence token, and rank by GNMT's length-normalised score. Each step
 * emits a `beams` message with the live hypotheses; the state keeps the best hypothesis so far and, with
 * `recordTree`, the search tree (every candidate of every step with its parent, log-probability and whether it was
 * kept; a number caps the candidates a step records), each step's nodes also emitted as a `tree` message.
 *
 * @param lm - The language model.
 * @param prompt - Token ids or text.
 * @param options - Width, number returned, length, length penalty, end token, processors and constraint.
 * @returns The algorithm.
 * @concept decoding
 * @reference Wu et al. (2016), Google's neural machine translation system.
 * @index algorithm Beam search over a language model, one token a step.
 * @example
 * ```ts
 * import { beamSearchAlgorithm, bigramLanguageModel } from 'omai-engine/nn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * beamSearchAlgorithm(bigramLanguageModel([[0, 1], [1, 0]]), [0]).name // => 'beamSearch'
 * const search = beamSearchAlgorithm(bigramLanguageModel([[0, 5], [5, 0]]), [0], { beamWidth: 2, maxNewTokens: 2, recordTree: true })
 * runAlgorithm(search, { maxSteps: 2 }).state.tree?.filter((n) => n.kept).length // => 5
 * const capped = beamSearchAlgorithm(bigramLanguageModel([[0, 5], [5, 0]]), [0], { beamWidth: 2, maxNewTokens: 2, recordTree: 1 })
 * runAlgorithm(capped, { maxSteps: 2 }).state.tree?.length // => 5
 * ```
 */
export function beamSearchAlgorithm(
  lm: LanguageModel,
  prompt: readonly number[] | string,
  options: BeamSearchOptions = {},
): Algorithm<BeamState, keyof BeamSearchChannels> {
  const start = promptIds(lm, prompt)
  const width = options.beamWidth ?? 4
  const maxNew = options.maxNewTokens ?? 16
  const alpha = options.lengthPenalty ?? 0
  const eos = eosOf(lm, options)
  const record = options.recordTree ?? false
  const recorded = record !== false
  // The most candidates a step records besides its kept ones (no cap: every candidate).
  const cap =
    record === false || record === true ? Number.POSITIVE_INFINITY : typeof record === 'number' ? record : record.max
  if (!(cap >= 0) || (Number.isFinite(cap) && !Number.isInteger(cap)))
    throw new OmaiError('value', `beamSearchAlgorithm: recordTree's max must be a whole number >= 0, got ${cap}`)
  const { pre } = chain(
    {
      ...(options.processors === undefined ? {} : { processors: options.processors }),
      ...(options.constraint === undefined ? {} : { constraint: options.constraint }),
    },
    start.length,
  )
  return {
    name: 'beamSearch',
    config: { beamWidth: width, maxNewTokens: maxNew, lengthPenalty: alpha } as Json,
    schema: channels({
      metrics: { bestScore: { description: beamSearchChannels.bestScore.description } },
      messages: {
        beams: { description: beamSearchChannels.beams.description },
        ...(recorded ? { tree: { description: 'the candidates of the step, kept or pruned' } } : {}),
      },
    }),
    init: () => {
      const root: Beam = { tokens: start, generated: [], logprob: 0, score: 0, finished: false }
      if (!recorded) return { live: [root], done: [], steps: 0, tally: tallyOf([]) }
      const token = start.at(-1) ?? -1
      const node: BeamNode = {
        id: 0,
        parent: -1,
        step: 0,
        token,
        tokenLogprob: 0,
        logprob: 0,
        score: 0,
        kept: true,
        finished: false,
      }
      return { live: [{ ...root, node: 0 }], done: [], steps: 0, tree: [node], tally: tallyOf([]) }
    },
    step: (s, ctx) => {
      const tree = s.tree
      const candidates: { beam: Beam; token: number; tokenLogprob: number; logprob: number }[] = []
      let tally = s.tally
      for (const beam of s.live) {
        const logits = pre(scoreNext(lm, beam.tokens, undefined, 0).logits, beam.tokens)
        const lp = logProbs(logits)
        tally = tallyOf(lp, tally)
        // A token with a log-probability of NaN, or of minus infinity, is no candidate.
        for (const [t, v] of lp.entries())
          if (v > NEG) candidates.push({ beam, token: t, tokenLogprob: v, logprob: beam.logprob + v })
      }
      candidates.sort((a, b) => b.logprob - a.logprob)
      const live: Beam[] = []
      const done = [...s.done]
      const nodes: BeamNode[] = []
      for (const [rank, c] of candidates.entries()) {
        const full = live.length >= width
        // Once the beams are full nothing more is kept, so only the record wants the rest, and only up to its cap.
        if (full && (tree === undefined || nodes.length >= cap)) break
        const length = c.beam.generated.length + 1
        const finished = c.token === eos
        const score = gnmt(c.logprob, length, alpha)
        const kept = !full && (!finished || rank < width)
        const id = tree === undefined || (!kept && nodes.length >= cap) ? undefined : tree.length + nodes.length
        if (id !== undefined) {
          nodes.push({
            id,
            parent: c.beam.node ?? 0,
            step: s.steps + 1,
            token: c.token,
            tokenLogprob: c.tokenLogprob,
            logprob: c.logprob,
            score,
            kept,
            finished,
          })
        }
        if (!kept) continue
        const beam: Beam = {
          tokens: [...c.beam.tokens, c.token],
          generated: [...c.beam.generated, c.token],
          logprob: c.logprob,
          score,
          finished,
          ...(id === undefined ? {} : { node: id }),
        }
        if (finished) done.push(beam)
        else live.push(beam)
      }
      ctx.run.message(ctx.t, 'beams', live.map((b) => ({ tokens: [...b.generated], score: b.score })) as Json)
      if (tree !== undefined) {
        tree.push(...nodes)
        ctx.run.message(ctx.t, 'tree', nodes as unknown as Json)
      }
      const ranked = [...done, ...live]
      const best = ranked.reduce<Beam | undefined>((b, h) => (b === undefined || h.score > b.score ? h : b), undefined)
      return {
        live,
        done,
        steps: s.steps + 1,
        ...(best === undefined ? {} : { best }),
        ...(tree === undefined ? {} : { tree }),
        tally,
      }
    },
    done: (s) => (s.live.length === 0 || s.steps >= maxNew ? 'completed' : undefined),
    tally: (s) => s.tally,
    reason: (s, _t, status) => {
      if (status !== 'completed') return undefined
      if (s.live.length > 0) return `the length limit of ${maxNew} new tokens was reached`
      return s.done.length > 0 ? 'every hypothesis has ended' : 'no token is allowed'
    },
    observe: (s): ObservationOf<BeamSearchChannels> => ({
      metrics: s.live.length === 0 ? {} : { bestScore: maxOf(s.live.map((b) => b.score)) },
    }),
    snapshot: (s) => (s.tree === undefined ? s : { ...s, tree: [...s.tree] }),
  }
}

/**
 * Beam search (runs {@link beamSearchAlgorithm}): the numReturn best hypotheses, finished or not, by length-normalised
 * score.
 *
 * @param lm - The language model.
 * @param prompt - Token ids or text.
 * @param options - Width, number returned, length, length penalty, end token, processors and constraint.
 * @returns The best hypotheses, best first.
 * @concept decoding
 * @example
 * ```ts
 * import { beamSearch, bigramLanguageModel } from 'omai-engine/nn'
 * beamSearch(bigramLanguageModel([[0, 5], [5, 0]]), [0], { maxNewTokens: 3, beamWidth: 2 })[0]?.generated // => [1, 0, 1]
 * ```
 */
export function beamSearch(
  lm: LanguageModel,
  prompt: readonly number[] | string,
  options: BeamSearchOptions & Partial<Omit<RunOptions, 'maxSteps'>> = {},
): Beam[] {
  const { tracer, policy } = options
  const r = runAlgorithm(beamSearchAlgorithm(lm, prompt, options), {
    maxSteps: options.maxNewTokens ?? 16,
    ...(tracer === undefined ? {} : { tracer }),
    ...(policy === undefined ? {} : { policy }),
  })
  return [...r.state.done, ...r.state.live].sort((a, b) => b.score - a.score).slice(0, options.numReturn ?? 1)
}
