/**
 * The word aligner: IBM Model 1 or 2 (`text/word-alignment.ts`) as an estimator over parallel sentences, with typed
 * channels. A fit is EM, one iteration a step, so a session can be stepped and the alignments read at any point; the
 * fitted value aligns new sentence pairs and lists the likeliest translations of a word.
 */

import { type Json, OmaiError } from '../../base/index.ts'
import type { ParallelData } from '../../data/index.ts'
import {
  type Chain,
  type ChannelListing,
  fittedSession,
  type IterativePath,
  type IterativeSession,
  type IterativeSessionOptions,
  type LearnData,
  type NoChannels,
  type ObservableEstimator,
  type ObservableFitOptions,
  observable,
  type Query,
  type SerialisedFitted,
  type Verbs,
  type WrittenChoices,
} from '../../estimator/index.ts'
import { checkOptions } from '../../estimator/options.ts'
import { choice, dict, int } from '../../space/index.ts'
import { arange, asTensor, type Tensor, type TensorLike, tensor, zeros } from '../../tensor/index.ts'
import {
  type AlignmentModelKind,
  alignmentLayout,
  alignWords,
  bestLinks,
  type TokenPairs,
  translationsOf,
  type WordAlignmentModel,
  type WordAlignmentState,
  wordAlignmentAlgorithm,
  wordAlignmentModel,
} from '../../text/index.ts'
import {
  type ChannelChoices,
  type ChannelTable,
  type Chosen,
  type Config,
  type Contract,
  type CountSteps,
  derived,
  type Method,
  onceChannel,
  type RealSteps,
  type Run,
  type Session,
  type StandardChannels,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../../trace/index.ts'

/** Parallel sentences as the data of the word aligner. */
export interface AlignmentData extends LearnData {
  readonly source: readonly (readonly string[])[]
  readonly target: readonly (readonly string[])[]
}

/**
 * A parallel dataset as the data of {@link wordAligner}: each sentence split into words.
 *
 * @param data - A parallel corpus such as `translationPairs` generates.
 * @param tokenize - How to split a sentence (default on white space).
 * @returns The data.
 * @concept word-alignment
 * @example
 * ```ts
 * import { alignmentData } from 'omai-engine/pgm'
 * import { parallel } from 'omai-engine/data'
 * alignmentData(parallel(['the house'], ['la maison'])).target // => [['la', 'maison']]
 * ```
 */
export function alignmentData(
  data: ParallelData,
  tokenize: (sentence: string) => readonly string[] = (s) => s.split(/\s+/).filter((w) => w !== ''),
): AlignmentData {
  return {
    x: arange(data.source.length),
    source: data.source.map(tokenize),
    target: data.target.map(tokenize),
  }
}

/** The hyperparameters of {@link wordAligner}. */
export interface WordAlignerHyper {
  /** `ibm1` (words only) or `ibm2` (words and positions, default). */
  readonly model: AlignmentModelKind
  /** EM iterations of the model (default 10). */
  readonly iterations: number
  /** Model 1 iterations before Model 2 (default 10); ignored by `ibm1`. */
  readonly warmup: number
}

const defaults: WordAlignerHyper = { model: 'ibm2', iterations: 10, warmup: 10 }

/** What a fitted aligner learnt, as plain JSON (`WordAlignmentModel`). */
export type WordAlignerParams = { [K in keyof WordAlignmentModel]: WordAlignmentModel[K] }

/** The answers of a query over sentence pairs. */
export interface WordAlignerAnswers {
  /** The source position each target word links to, `null` for none. */
  readonly predicted: (number | null)[][]
}

/** What a fit of the aligner reports, at every EM iteration. */
export interface WordAlignerFitChannels {
  readonly 'em/logLikelihood': RealSteps
  readonly 'em/change': RealSteps
  readonly 'em/phase': CountSteps
  readonly 'alignment/best': TensorSteps<'int32'>
  readonly 'alignment/posterior': TensorSteps<'float64'>
  readonly 'alignment/translation': TensorSteps<'float64'>
  readonly 'alignment/positions': TensorSteps<'float64'>
}

/** What lies behind an aligner's answer. */
export interface WordAlignerPredictChannels {
  /** Where each sentence's links start, and the total `[inputs + 1]`. */
  readonly 'query/offsets': Tensor<'int32'>
  /** The probability of each link: for every target word, NULL and each source word of its sentence `[links]`. */
  readonly 'query/posterior': Tensor<'float64'>
  /** The log probability of each target sentence given its source sentence `[inputs]`. */
  readonly 'query/logProbability': Tensor<'float64'>
}

const FIT: ChannelTable<WordAlignerFitChannels> = {
  'em/logLikelihood': stepChannels.real('the log probability of the target sentences', 'higher'),
  'em/change': stepChannels.real('the largest change of a translation probability', 'lower'),
  'em/phase': stepChannels.integer('the model the iteration belongs to: 1 or 2'),
  'alignment/best': stepChannels.int32('the source position each target word links to, -1 for NULL', 'words'),
  'alignment/posterior': stepChannels.float64('the probability of each link', 'links'),
  'alignment/translation': stepChannels.float64('t(target word | source word), by table entry', 'entries'),
  'alignment/positions': stepChannels.float64('d(source position | j, l, m), by cell', 'cells'),
}

const PREDICT: ChannelTable<WordAlignerPredictChannels> = {
  'query/offsets': onceChannel('where each sentence’s links start, and the total', valueTypes.int32(['inputs + 1'])),
  'query/posterior': onceChannel('the probability of each link', valueTypes.float64(['links'])),
  'query/logProbability': onceChannel('the log probability of each target sentence', valueTypes.float64(['inputs'])),
}

const pairsOf = (data: LearnData): TokenPairs => {
  const { source, target } = data as Partial<AlignmentData>
  if (source === undefined || target === undefined)
    throw new OmaiError('value', 'wordAligner: fit needs sentence pairs (use alignmentData)')
  return { source, target }
}

/** The query chain over sentence pairs; the observable base passes what a query is given through as it is. */
function queryChain(params: WordAlignerParams): Chain<WordAlignerAnswers, WordAlignerPredictChannels> {
  return (x, step) => {
    const aligned = step('align', () => alignWords(params, x as unknown as TokenPairs))
    return {
      answers: { predicted: step('predicted', () => aligned().alignments) },
      channels: {
        'query/offsets': step('query/offsets', () => asTensor(aligned().offsets, 'int32') as Tensor<'int32'>),
        'query/posterior': step('query/posterior', () => aligned().posterior),
        'query/logProbability': step('query/logProbability', () => tensor(aligned().logProbability)),
      },
    }
  }
}

/** A fitted aligner. */
export interface WordAlignerFitted<FC = NoChannels, C = NoChannels> {
  readonly estimator: 'pgm/wordAligner'
  readonly kind: 'other'
  /** The model (plain JSON; see `serialise`). */
  readonly params: WordAlignerParams
  /** The tape of the fit. */
  readonly run: Run
  /** For each target word of each sentence pair, the source position it links to, `null` for none. */
  predict(pairs: TokenPairs): (number | null)[][]
  /** The mean log probability of a target word of the sentence pairs under the model (higher is better). */
  score(pairs: TokenPairs): number
  /** The likeliest translations of a source word, with their probabilities (the empty string is NULL). */
  translations(word: string, count?: number): { word: string; probability: number }[]
  /** The fit channels switched on. */
  readonly observed: Chosen<WordAlignerFitChannels & StandardChannels, FC>
  /** Every answer about the sentence pairs in one object, with what was observed on the way. */
  query(pairs: TokenPairs): Query<WordAlignerAnswers, WordAlignerPredictChannels & StandardChannels, C>
  /** The same fitted model with other predict channels. */
  withObservables<const U extends ChannelChoices<WordAlignerPredictChannels & StandardChannels> = NoChannels>(choices: {
    readonly predict?: WrittenChoices<U, WordAlignerPredictChannels & StandardChannels>
  }): WordAlignerFitted<FC, U>
  serialise(): SerialisedFitted
}

/** A session of the fit, with the aligner at any step. */
export type WordAlignerSession = Omit<
  IterativeSession<WordAlignmentState, WordAlignerParams, Verbs, IterativePath<never>>,
  'fittedAt'
> & { fittedAt(t: number): WordAlignerFitted }

/** The estimator returned by {@link wordAligner}. */
export interface WordAlignerEstimator<FC = NoChannels, C = NoChannels> {
  readonly name: 'pgm/wordAligner'
  readonly kind: 'other'
  readonly hyper: WordAlignerHyper
  readonly hyperSpace: ReturnType<typeof dict>
  /** What this model can report, by phase and name. */
  readonly channels: ChannelListing<
    WordAlignerFitChannels & StandardChannels,
    WordAlignerPredictChannels & StandardChannels
  >
  /** The same estimator with these channels switched on and every other off. */
  withObservables<
    const U extends ChannelChoices<WordAlignerFitChannels & StandardChannels> = NoChannels,
    const W extends ChannelChoices<WordAlignerPredictChannels & StandardChannels> = NoChannels,
  >(choices: {
    readonly fit?: WrittenChoices<U, WordAlignerFitChannels & StandardChannels>
    readonly predict?: WrittenChoices<W, WordAlignerPredictChannels & StandardChannels>
  }): WordAlignerEstimator<U, W>
  /** Fit by EM on parallel sentences (`alignmentData`). */
  fit(data: AlignmentData, options?: ObservableFitOptions<WordAlignerFitChannels, never>): WordAlignerFitted<FC, C>
  /** Rebuild a fitted aligner from its model. */
  revive(params: Json): WordAlignerFitted<FC, C>
  /** A copy with some hyperparameters changed. */
  with(changes: Partial<WordAlignerHyper>): WordAlignerEstimator<FC, C>
  /** The method of the fit on a dataset, to drive as a session or to read its contract. */
  method(data: AlignmentData): Method<WordAlignmentState, Config, IterativePath<never>>
  /** A session of the fit: live by default, with the fitted value at any step. */
  session(data: AlignmentData, options?: IterativeSessionOptions<IterativePath<never>>): WordAlignerSession
}

const space = dict({
  model: choice(['ibm1', 'ibm2'], { label: 'model', description: 'IBM Model 1 or 2', default: 'ibm2' }),
  iterations: int(1, 200, { label: 'iterations', description: 'EM iterations of the model', default: 10 }),
  warmup: int(0, 200, { label: 'warm-up', description: 'Model 1 iterations before Model 2', default: 10 }),
})

const baseOf = (hyper: WordAlignerHyper) =>
  observable<
    WordAlignerHyper,
    WordAlignmentState,
    WordAlignerParams,
    Verbs,
    never,
    WordAlignerAnswers,
    WordAlignerFitChannels,
    WordAlignerPredictChannels
  >(
    {
      name: 'pgm/wordAligner',
      kind: 'other',
      defaults: hyper,
      hyperSpace: () => space,
      algorithm: (data, h) => wordAlignmentAlgorithm(pairsOf(data), h),
      maxSteps: (h) => h.iterations + (h.model === 'ibm2' ? h.warmup : 0),
      params: (s, data, h) => wordAlignmentModel(pairsOf(data), s, h),
      channels: { fit: FIT, predict: PREDICT },
      chain: (params) => queryChain(params),
      verbs: () => ({}),
      contract: (data, h): Contract<WordAlignmentState, never> => {
        const layout = alignmentLayout(pairsOf(data))
        return {
          'em/logLikelihood': derived<WordAlignmentState>({
            description: 'the log probability of the target sentences',
            compute: (s) => s.logLikelihood,
          }),
          'em/change': derived<WordAlignmentState>({
            description: 'the largest change of a translation probability',
            compute: (s) => s.change,
          }),
          'em/phase': derived<WordAlignmentState>({
            description: 'the model the iteration belongs to',
            compute: (s) => (h.model === 'ibm2' && s.iteration > h.warmup ? 2 : 1),
          }),
          'alignment/best': derived<WordAlignmentState>({
            description: 'the source position each target word links to',
            compute: (s) => tensor(bestLinks(layout, s.posterior), { dtype: 'int32' }),
          }),
          'alignment/posterior': derived<WordAlignmentState>({
            description: 'the probability of each link',
            compute: (s) => s.posterior,
          }),
          'alignment/translation': derived<WordAlignmentState>({
            description: 't(target word | source word), by table entry',
            compute: (s) => s.translation,
          }),
          'alignment/positions': derived<WordAlignmentState>({
            description: 'd(source position | j, l, m), by cell; empty before Model 2',
            compute: (s) => s.positions ?? zeros([0]),
          }),
        } as unknown as Contract<WordAlignmentState, never>
      },
    },
    hyper,
  )

type Base = ObservableEstimator<
  WordAlignerHyper,
  WordAlignmentState,
  WordAlignerParams,
  Verbs,
  never,
  WordAlignerAnswers,
  WordAlignerFitChannels,
  WordAlignerPredictChannels
>

/** What the base's fitted value gives the aligner's. */
interface Observed<C> {
  readonly params: WordAlignerParams
  readonly run: Run
  readonly observed: unknown
  query(x: TensorLike): Query<WordAlignerAnswers, WordAlignerPredictChannels & StandardChannels, C>
  withObservables(choices: unknown): unknown
}

function fittedOf<FC, C>(fitted: Observed<C>): WordAlignerFitted<FC, C> {
  const { params } = fitted
  const query = (pairs: TokenPairs) => fitted.query(pairs as unknown as TensorLike)
  return {
    estimator: 'pgm/wordAligner',
    kind: 'other',
    params,
    run: fitted.run,
    predict: (pairs) => query(pairs).predicted,
    score: (pairs) => {
      const { logProbability } = alignWords(params, pairs)
      const words = pairs.target.reduce((n, t) => n + t.length, 0)
      return words === 0 ? Number.NaN : logProbability.reduce((a, v) => a + v, 0) / words
    },
    translations: (word, count) => translationsOf(params, word, count),
    observed: fitted.observed as WordAlignerFitted<FC, C>['observed'],
    query,
    withObservables: (next) => fittedOf(fitted.withObservables(next) as never),
    serialise: () => ({ estimator: 'pgm/wordAligner', params: params as unknown as Json }),
  }
}

function estimatorOf<FC, C>(base: Base, hyper: WordAlignerHyper): WordAlignerEstimator<FC, C> {
  const wrap = (fitted: unknown): WordAlignerFitted<FC, C> => fittedOf<FC, C>(fitted as Observed<C>)
  return {
    name: 'pgm/wordAligner',
    kind: 'other',
    hyper,
    hyperSpace: space,
    channels: base.channels,
    withObservables: (choices) => estimatorOf(base.withObservables(choices as never) as unknown as Base, hyper),
    fit: (data, options) => wrap(base.fit(data, options as never)),
    revive: (params) => wrap(base.revive(params)),
    with: (changes) => estimatorOf<FC, C>(base.with(changes) as unknown as Base, { ...hyper, ...changes }),
    method: (data) => base.method(data) as unknown as Method<WordAlignmentState, Config, IterativePath<never>>,
    session: (data, options) => {
      const inner = base.session(data, options) as unknown as Session<WordAlignmentState, Config, never>
      return fittedSession<WordAlignmentState, WordAlignerParams, Verbs, never>(inner, (state, config) => {
        const h = { ...hyper, ...config } as WordAlignerHyper
        return wrap(base.revive(wordAlignmentModel(pairsOf(data), state, h) as unknown as Json)) as never
      }) as unknown as WordAlignerSession
    },
  }
}

/**
 * The word aligner. `fit` takes parallel sentences (`alignmentData`) and runs EM; the fitted value gives the link of
 * every target word (`predict`), the likeliest translations of a source word and, on the tape, the alignments and
 * the table at every iteration.
 *
 * @param hyper - Model and iterations, as {@link WordAlignerHyper}.
 * @returns The estimator.
 * @concept word-alignment
 * @concept expectation-maximisation
 * @index estimator Word alignment of parallel sentences by IBM Models 1 and 2.
 * @example
 * ```ts
 * import { alignmentData, wordAligner } from 'omai-engine/pgm'
 * import { generate } from 'omai-engine/data'
 * import { translationPairs } from 'omai-engine/datasets'
 * const data = alignmentData(generate(translationPairs, { knobs: { sentences: 300 } }).data)
 * const fitted = wordAligner().fit(data)
 * fitted.translations('cat', 1)[0]?.word // => 'chat'
 * fitted.predict({ source: [['he', 'sees', 'the', 'black', 'dog']], target: [['il', 'voit', 'le', 'chien', 'noir']] }) // => [[0, 1, 2, 4, 3]]
 * ```
 */
export function wordAligner(hyper: Partial<WordAlignerHyper> = {}): WordAlignerEstimator {
  checkOptions('pgm/wordAligner', hyper, { model: ['ibm1', 'ibm2'], iterations: 'number', warmup: 'number' })
  const full = { ...defaults, ...hyper }
  return estimatorOf(baseOf(full), full)
}
