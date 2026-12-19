/**
 * The hidden Markov model tagger, fitted by counting: the tags are the states, the words what they emit, and training
 * is counting which tags start sentences, which follow which and which words each tag writes, with add-alpha smoothing
 * (nltk's supervised `HiddenMarkovModelTagger` with a Lidstone estimator gives the same probabilities). Tagging is
 * Viterbi, marginals are forward-backward. A word never seen in training is read by its class (capitalised, a number, an
 * ending such as `-ing`), learnt from the rare words of the training data. With `transitions: false` each word takes
 * its most frequent tag, the baseline every tagger has to beat.
 */

import { type Json, OmaiError } from '../../base/index.ts'
import {
  type Chain,
  type ChannelListing,
  extendSession,
  type FitOptions,
  type IterativeSessionOptions,
  type LearnData,
  type NoChannels,
  type OneCallSession,
  type OneCallState,
  observableEstimator,
  type Query,
  type SerialisedFitted,
  type Verbs,
  type WrittenChoices,
} from '../../estimator/index.ts'
import { checkOptions } from '../../estimator/options.ts'
import { bool, choice, dict, int, real } from '../../space/index.ts'
import {
  add,
  arange,
  argmax,
  concat,
  cumsum,
  div,
  log,
  logsumexp,
  max,
  ones,
  reshape,
  segmentSum,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toArray,
  toFlat,
  transpose,
  zeros,
} from '../../tensor/index.ts'
import { wordClass } from '../../text/index.ts'
import {
  type ChannelChoices,
  type ChannelTable,
  type Chosen,
  type Config,
  type CountSteps,
  type Method,
  onceChannel,
  type Run,
  type StandardChannels,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../../trace/index.ts'
import { type ChainModel, forwardBackward, viterbi } from '../inference/chain.ts'
import { type HiddenMarkovModel, hiddenMarkovModel } from '../models/state-space.ts'
import type { CrfData } from './crf-estimator.ts'

/** The hyperparameters of {@link hmmTagger}. */
export interface HmmTaggerHyper {
  /** Read the tags in sequence (default). False tags each word on its own with its most frequent tag. */
  readonly transitions: boolean
  /** Added to every count before it becomes a probability (default 0.1; Lidstone's gamma). */
  readonly alpha: number
  /**
   * What a word never seen in training is tagged by: `shape` (default) the rare words of its class (`wordClass`),
   * `smooth` nothing but the smoothing, as nltk does.
   */
  readonly unknown: 'shape' | 'smooth'
  /** Words seen at most this often also count for their class (default 1). */
  readonly rare: number
}

const defaults: HmmTaggerHyper = { transitions: true, alpha: 0.1, unknown: 'shape', rare: 1 }

/** What a fitted tagger learnt: the counts, from which every probability follows. */
export type HmmTaggerParams = {
  /** The tags, in the order they first appear. */
  readonly tags: string[]
  /** The words of the training data, then (with `unknown: 'shape'`) the classes of its rare words. */
  readonly vocabulary: string[]
  /** How many entries at the start of `vocabulary` are words. */
  readonly words: number
  /** Sentences starting with each tag `[tags]`. */
  readonly initial: number[]
  /** Times each tag follows each tag `[tags][tags]`. */
  readonly transition: number[][]
  /** Times each entry of the vocabulary carries each tag `[vocabulary][tags]`. */
  readonly emission: number[][]
  /** Each entry's most frequent tag, a tie going to the tag it was seen with first. */
  readonly favourite: number[]
}

/** The answers of a tagger's query over sentences. */
export interface HmmTaggerAnswers {
  /** The tags of each sentence, what `predict` returns. */
  readonly predicted: string[][]
  /** The probability of every tag at every word, what `predictMarginals` returns. */
  readonly marginals: Record<string, number>[][]
}

/** What a fit of the tagger reports. */
export interface HmmTaggerFitChannels {
  readonly 'tagger/initial': TensorSteps<'float64'>
  readonly 'tagger/transition': TensorSteps<'float64'>
  readonly 'tagger/tagCounts': TensorSteps<'float64'>
  readonly 'tagger/words': CountSteps
}

/** What lies behind a tagger's answer. */
export interface HmmTaggerPredictChannels {
  /** Where each sentence's rows start, and the total `[inputs + 1]`. */
  readonly 'query/offsets': Tensor<'int32'>
  /** The log probability of each word under each tag `[rows, tags]`. */
  readonly 'query/emissions': Tensor<'float64'>
  /** The probability of each tag at each word given the whole sentence `[rows, tags]`. */
  readonly 'query/marginals': Tensor<'float64'>
  /** The log probability of the words of each sentence `[inputs]`. */
  readonly 'query/logLikelihood': Tensor<'float64'>
  /** Whether each word was never seen in training `[rows]`. */
  readonly 'query/unknown': Tensor<'bool'>
}

const FIT: ChannelTable<HmmTaggerFitChannels> = {
  'tagger/initial': stepChannels.float64('the probability that a sentence starts with each tag', 'tags'),
  'tagger/transition': stepChannels.float64('the probability of each tag after each tag', 'tags', 'tags'),
  'tagger/tagCounts': stepChannels.float64('the training words carrying each tag', 'tags'),
  'tagger/words': stepChannels.integer('the distinct words of the training data'),
}

const PREDICT: ChannelTable<HmmTaggerPredictChannels> = {
  'query/offsets': onceChannel('where each sentence’s rows start, and the total', valueTypes.int32(['inputs + 1'])),
  'query/emissions': onceChannel(
    'the log probability of each word under each tag',
    valueTypes.float64(['rows', 'tags']),
  ),
  'query/marginals': onceChannel('the probability of each tag at each word', valueTypes.float64(['rows', 'tags'])),
  'query/logLikelihood': onceChannel('the log probability of each sentence', valueTypes.float64(['inputs'])),
  'query/unknown': onceChannel('whether each word is new', valueTypes.bool(['rows'])),
}

/** How often each id from 0 to `size - 1` occurs. */
const countOf = (ids: readonly number[], size: number): Tensor =>
  segmentSum(ones([ids.length]), tensor(ids, { dtype: 'int32' }), size) as Tensor

/** Count the tags, transitions and words of tagged sentences. */
function countTags(data: LearnData, h: HmmTaggerHyper): HmmTaggerParams {
  const { sequences, labels } = data as Partial<CrfData<readonly string[]>>
  if (sequences === undefined || labels === undefined)
    throw new OmaiError('value', 'hmmTagger: fit needs sentences and their tags (use taggingData or crfData)')
  if (!(h.alpha > 0)) throw new OmaiError('value', `hmmTagger: alpha must be positive, got ${h.alpha}`)
  for (const [i, s] of sequences.entries())
    if (s.length !== (labels[i]?.length ?? -1))
      throw new OmaiError('shape', `hmmTagger: sentence ${i} has ${s.length} words and ${labels[i]?.length} tags`)
  const tags = [...new Set(labels.flat())]
  const K = tags.length
  if (K === 0) throw new OmaiError('value', 'hmmTagger: no tagged words')
  const tagIds = new Map(tags.map((t, k) => [t, k]))
  const byTag = labels.map((s) => s.map((t) => tagIds.get(t) as number))
  const words = [...new Set(sequences.flat())]
  const wordIds = new Map(words.map((w, i) => [w, i]))
  const tokens = sequences.flat().map((w) => wordIds.get(w) as number)
  const tagged = byTag.flat()

  const initial = countOf(
    byTag.flatMap((s) => s.slice(0, 1)),
    K,
  )
  const pairs = byTag.flatMap((s) => s.slice(1).map((k, t) => (s[t] as number) * K + k))
  const transition = reshape(countOf(pairs, K * K), [K, K]) as Tensor
  let emission = reshape(
    countOf(
      tokens.map((w, i) => w * K + (tagged[i] as number)),
      words.length * K,
    ),
    [words.length, K],
  ) as Tensor

  // Each word's most frequent tag, a tie going to the tag the word was seen with first.
  const counts = toArray(emission) as number[][]
  const top = toFlat(max(emission, 1) as Tensor)
  const favourite = words.map(() => -1)
  for (const [i, w] of tokens.entries()) {
    const k = tagged[i] as number
    if (favourite[w] === -1 && counts[w]?.[k] === top[w]) favourite[w] = k
  }

  let vocabulary = words
  if (h.unknown === 'shape') {
    const often = toFlat(sum(emission, 1) as Tensor)
    const rare = words.flatMap((_, w) => ((often[w] as number) <= h.rare ? [w] : []))
    const classes = [...new Set(rare.map((w) => wordClass(words[w] as string)))]
    if (classes.length > 0) {
      const classOf = tensor(
        rare.map((w) => classes.indexOf(wordClass(words[w] as string))),
        { dtype: 'int32' },
      )
      const ofClass = segmentSum(take(emission, tensor(rare, { dtype: 'int32' }), 0), classOf, classes.length) as Tensor
      emission = concat([emission, ofClass], 0) as Tensor
      vocabulary = [...words, ...classes]
      favourite.push(...toFlat(argmax(ofClass, 1) as Tensor))
    }
  }
  return {
    tags,
    vocabulary,
    words: words.length,
    initial: toFlat(initial),
    transition: toArray(transition) as number[][],
    emission: toArray(emission) as number[][],
    favourite,
  }
}

/** The probabilities of the counts: each row plus alpha, over its total. */
function tablesOf(p: HmmTaggerParams, alpha: number) {
  const K = p.tags.length
  const V = p.vocabulary.length
  const emission = tensor(p.emission)
  const smoothed = (counts: TensorLike, total: TensorLike, size: number): Tensor =>
    div(add(counts, alpha), add(total, alpha * size)) as Tensor
  const initial = smoothed(p.initial, sum(p.initial), K)
  const transition = smoothed(p.transition, sum(p.transition, 1, true), K)
  // The classes of the rare words count towards what a tag emits; the tag counts are of the words alone.
  const emitted = sum(emission, 0)
  const tagCounts = sum(take(emission, arange(0, p.words, 1, { dtype: 'int32' }), 0), 0) as Tensor
  const probabilities = smoothed(emission, emitted, V)
  // One row beyond the vocabulary: a word with no count at all.
  const logEmission = concat([log(probabilities), log(smoothed(zeros([1, K]), emitted, V))], 0) as Tensor
  return {
    K,
    ids: new Map(p.vocabulary.map((w, i) => [w, i])),
    known: new Map(p.vocabulary.slice(0, p.words).map((w, i) => [w, i])),
    initial,
    transition,
    tagCounts,
    probabilities,
    logEmission,
    logInitial: toFlat(log(initial) as Tensor),
    logTransition: toArray(log(transition) as Tensor) as number[][],
  }
}

/** One sentence's tagging: the path, the marginals and the log probability of its words. */
interface Tagged {
  readonly path: number[]
  readonly marginals: number[][]
  readonly logLikelihood: number
}

/** The query chain over sentences; the observable base passes what a query is given through as it is. */
function queryChain(params: HmmTaggerParams, h: HmmTaggerHyper): Chain<HmmTaggerAnswers, HmmTaggerPredictChannels> {
  const tables = tablesOf(params, h.alpha)
  const { K } = tables
  const unseen = params.vocabulary.length
  /** The row of the vocabulary that speaks for a word: its own, its class's, or the one with no counts. */
  const entry = (word: string): number =>
    tables.known.get(word) ?? (h.unknown === 'shape' ? tables.ids.get(wordClass(word)) : undefined) ?? unseen
  const logEmission = (sentence: readonly string[]): Tensor =>
    take(tables.logEmission, tensor(sentence.map(entry), { dtype: 'int32' }), 0)
  const inSequence = (emissions: Tensor): Tagged => {
    const chain: ChainModel = {
      logInitial: tables.logInitial,
      logTransition: tables.logTransition,
      logEmission: toArray(emissions) as number[][],
    }
    const posterior = forwardBackward(chain, { method: 'log', pairwise: false })
    return { path: viterbi(chain).path, marginals: posterior.posteriors, logLikelihood: posterior.logLikelihood }
  }
  const tagCounts = toFlat(tables.tagCounts)
  const commonest = toFlat(argmax(tables.tagCounts) as Tensor)[0] as number
  const logPrior = log(div(tables.tagCounts, sum(tables.tagCounts))) as Tensor
  const onItsOwn = (sentence: readonly string[], emissions: Tensor): Tagged => {
    const ids = sentence.map(entry)
    const counts = ids.map((w) => params.emission[w] ?? tagCounts)
    return {
      // A word never seen takes the most frequent tag of all.
      path: ids.map((w) => params.favourite[w] ?? commonest),
      marginals: toArray(div(tensor(counts), sum(tensor(counts), 1, true)) as Tensor) as number[][],
      logLikelihood: toFlat(sum(logsumexp(add(emissions, logPrior), 1)) as Tensor)[0] as number,
    }
  }
  return (x, step) => {
    const sentences = step('sentences', () => x as unknown as readonly (readonly string[])[])
    const emissions = step('emissions', () => sentences().map(logEmission))
    const tagged = step('tag', () =>
      sentences().map((s, i): Tagged => {
        const rows = emissions()[i] as Tensor
        if (s.length === 0) return { path: [], marginals: [], logLikelihood: 0 }
        return h.transitions ? inSequence(rows) : onItsOwn(s, rows)
      }),
    )
    /** The rows of every sentence, one under another. */
    const together = (parts: readonly Tensor[]): Tensor<'float64'> =>
      (parts.length === 0 ? zeros([0, K]) : concat(parts, 0)) as Tensor<'float64'>
    const lengths = (): number[] => sentences().map((s) => s.length)
    return {
      answers: {
        predicted: step('predicted', () => tagged().map((t) => t.path.map((k) => params.tags[k] as string))),
        marginals: step('marginals', () =>
          tagged().map((t) =>
            t.marginals.map((row) => Object.fromEntries(params.tags.map((tag, k) => [tag, row[k] ?? 0]))),
          ),
        ),
      },
      channels: {
        'query/offsets': step(
          'query/offsets',
          () => cumsum(tensor([0, ...lengths()], { dtype: 'int32' })) as Tensor<'int32'>,
        ),
        'query/emissions': step('query/emissions', () => together(emissions())),
        'query/marginals': step('query/marginals', () =>
          together(
            tagged()
              .filter((t) => t.marginals.length > 0)
              .map((t) => tensor(t.marginals)),
          ),
        ),
        'query/logLikelihood': step('query/logLikelihood', () => tensor(tagged().map((t) => t.logLikelihood))),
        'query/unknown': step('query/unknown', () =>
          tensor(
            sentences().flatMap((s) => s.map((w) => (tables.known.has(w) ? 0 : 1))),
            { dtype: 'bool' },
          ),
        ),
      },
    }
  }
}

/** A fitted tagger. */
export interface HmmTaggerFitted<FC = NoChannels, C = NoChannels> {
  readonly estimator: 'pgm/hmmTagger'
  readonly kind: 'other'
  /** The counts (plain JSON; see `serialise`). */
  readonly params: HmmTaggerParams
  /** The tape of the fit. */
  readonly run: Run
  /** The tags, in the order of the columns. */
  readonly classes: readonly string[]
  /** The model as a `hiddenMarkovModel` over the vocabulary, for sampling, decoding or Baum-Welch. */
  readonly model: HiddenMarkovModel
  /** The tags of each sentence. */
  predict(X: readonly (readonly string[])[]): string[][]
  /** For each word of each sentence, the probability of each tag. */
  predictMarginals(X: readonly (readonly string[])[]): Record<string, number>[][]
  /** The share of words tagged right. */
  score(X: readonly (readonly string[])[], y: readonly (readonly string[])[]): number
  /** The fit channels switched on. */
  readonly observed: Chosen<HmmTaggerFitChannels & StandardChannels, FC>
  /** Every answer about the sentences in one object, with what was observed on the way. */
  query(X: readonly (readonly string[])[]): Query<HmmTaggerAnswers, HmmTaggerPredictChannels & StandardChannels, C>
  /** The same fitted model with other predict channels. */
  withObservables<const U extends ChannelChoices<HmmTaggerPredictChannels & StandardChannels> = NoChannels>(choices: {
    readonly predict?: WrittenChoices<U, HmmTaggerPredictChannels & StandardChannels>
  }): HmmTaggerFitted<FC, U>
  serialise(): SerialisedFitted
}

/** The estimator returned by {@link hmmTagger}. */
export interface HmmTaggerEstimator<FC = NoChannels, C = NoChannels> {
  readonly name: 'pgm/hmmTagger'
  readonly kind: 'other'
  readonly hyper: HmmTaggerHyper
  readonly hyperSpace: ReturnType<typeof dict>
  /** What this model can report, by phase and name. */
  readonly channels: ChannelListing<
    HmmTaggerFitChannels & StandardChannels,
    HmmTaggerPredictChannels & StandardChannels
  >
  /** The same estimator with these channels switched on and every other off. */
  withObservables<
    const U extends ChannelChoices<HmmTaggerFitChannels & StandardChannels> = NoChannels,
    const W extends ChannelChoices<HmmTaggerPredictChannels & StandardChannels> = NoChannels,
  >(choices: {
    readonly fit?: WrittenChoices<U, HmmTaggerFitChannels & StandardChannels>
    readonly predict?: WrittenChoices<W, HmmTaggerPredictChannels & StandardChannels>
  }): HmmTaggerEstimator<U, W>
  /** Count the tagged sentences (`taggingData` or `crfData`). */
  fit(data: CrfData<readonly string[]>, options?: FitOptions): HmmTaggerFitted<FC, C>
  /** Rebuild a fitted tagger from its counts. */
  revive(params: Json): HmmTaggerFitted<FC, C>
  /** A copy with some hyperparameters changed. */
  with(changes: Partial<HmmTaggerHyper>): HmmTaggerEstimator<FC, C>
  /** The counting as a method of one step on the tagged sentences. */
  method(data: CrfData<readonly string[]>): Method<OneCallState, Config, string>
  /** A session of the counting: one step, after which `fittedAt(1)` is the fitted tagger. */
  session(data: CrfData<readonly string[]>, options?: IterativeSessionOptions): OneCallSession<HmmTaggerFitted<FC, C>>
}

const space = dict({
  transitions: bool({ label: 'transitions', description: 'read the tags in sequence', default: true }),
  alpha: real(1e-3, 10, { label: 'smoothing', description: 'added to every count', default: 0.1, log: true }),
  unknown: choice(['shape', 'smooth'], {
    label: 'unknown words',
    description: 'what a word never seen is tagged by',
    default: 'shape',
  }),
  rare: int(0, 20, { label: 'rare words', description: 'seen at most this often, they teach the classes', default: 1 }),
})

const baseOf = (h: HmmTaggerHyper) =>
  observableEstimator<
    HmmTaggerHyper,
    HmmTaggerParams,
    Verbs,
    HmmTaggerAnswers,
    HmmTaggerFitChannels,
    HmmTaggerPredictChannels
  >(
    {
      name: 'pgm/hmmTagger',
      kind: 'other',
      defaults: h,
      hyperSpace: () => space,
      channels: { fit: FIT, predict: PREDICT },
      fit: (data, hyper, _options, report) => {
        const params = countTags(data, hyper)
        const tables = tablesOf(params, hyper.alpha)
        const at = report.at(0)
        at('tagger/initial', () => tables.initial as Tensor<'float64'>)
        at('tagger/transition', () => tables.transition as Tensor<'float64'>)
        at('tagger/tagCounts', () => tables.tagCounts as Tensor<'float64'>)
        at('tagger/words', () => params.words)
        return params
      },
      chain: queryChain,
      verbs: () => ({}),
    },
    h,
  )

type Base = ReturnType<typeof baseOf>

/** What the base's fitted value gives the tagger's. */
interface Observed<C> {
  readonly params: HmmTaggerParams
  readonly run: Run
  readonly observed: unknown
  query(x: TensorLike): Query<HmmTaggerAnswers, HmmTaggerPredictChannels & StandardChannels, C>
  withObservables(choices: unknown): unknown
}

function fittedOf<FC, C>(fitted: Observed<C>, h: HmmTaggerHyper): HmmTaggerFitted<FC, C> {
  const { params } = fitted
  const query = (X: readonly (readonly string[])[]) => fitted.query(X as unknown as TensorLike)
  return {
    estimator: 'pgm/hmmTagger',
    kind: 'other',
    params,
    run: fitted.run,
    classes: params.tags,
    get model() {
      const tables = tablesOf(params, h.alpha)
      return hiddenMarkovModel({
        states: params.tags,
        initial: toFlat(tables.initial),
        transition: toArray(tables.transition) as number[][],
        emission: {
          kind: 'categorical',
          symbols: params.vocabulary,
          probabilities: toArray(transpose(tables.probabilities) as Tensor) as number[][],
        },
      })
    },
    predict: (X) => query(X).predicted,
    predictMarginals: (X) => query(X).marginals,
    score: (X, y) => {
      if (X.length !== y.length)
        throw new OmaiError('shape', `hmmTagger score: ${X.length} sentences and ${y.length} tag lists`)
      const predicted = query(X).predicted
      let right = 0
      let total = 0
      for (const [i, gold] of y.entries()) {
        if (predicted[i]?.length !== gold.length)
          throw new OmaiError('shape', `hmmTagger score: sentence ${i} has another number of tags`)
        for (const [t, tag] of gold.entries()) if (predicted[i]?.[t] === tag) right++
        total += gold.length
      }
      return total === 0 ? Number.NaN : right / total
    },
    observed: fitted.observed as HmmTaggerFitted<FC, C>['observed'],
    query,
    withObservables: (next) => fittedOf(fitted.withObservables(next) as never, h),
    serialise: () => ({ estimator: 'pgm/hmmTagger', params: params as unknown as Json }),
  }
}

function estimatorOf<FC, C>(base: Base, h: HmmTaggerHyper): HmmTaggerEstimator<FC, C> {
  const wrap = (fitted: unknown): HmmTaggerFitted<FC, C> => fittedOf<FC, C>(fitted as Observed<C>, h)
  return {
    name: 'pgm/hmmTagger',
    kind: 'other',
    hyper: h,
    hyperSpace: space,
    channels: base.channels,
    withObservables: (choices) => estimatorOf(base.withObservables(choices as never) as unknown as Base, h),
    fit: (data, options) => wrap(base.fit(data, options as never)),
    revive: (params) => wrap(base.revive(params)),
    with: (changes) => estimatorOf<FC, C>(base.with(changes) as unknown as Base, { ...h, ...changes }),
    method: (data) => base.method(data as unknown as LearnData) as unknown as Method<OneCallState, Config, string>,
    session: (data, options) =>
      extendSession(base.session(data as unknown as LearnData, options as never), (s) => ({
        fittedAt: (t: number) => wrap((s as unknown as OneCallSession<unknown>).fittedAt(t)),
      })) as unknown as OneCallSession<HmmTaggerFitted<FC, C>>,
  }
}

/**
 * The hidden Markov model tagger. `fit` takes tagged sentences (`taggingData` of a dataset) and counts; the fitted
 * value tags sentences by Viterbi, gives the probability of every tag at every word, and reports the transition
 * table. `transitions: false` is the most-frequent-tag baseline.
 *
 * @param hyper - Hyperparameters, as {@link HmmTaggerHyper}.
 * @returns The estimator.
 * @concept hidden-markov-models
 * @concept sequence-tagging
 * @index estimator Counting HMM tagger, with the most-frequent-tag baseline as a setting.
 * @example
 * ```ts
 * import { hmmTagger, taggingData } from 'omai-engine/pgm'
 * import { taggedEnglish } from 'omai-engine/datasets'
 * const train = taggingData(taggedEnglish({ part: 'train' }))
 * const test = taggingData(taggedEnglish({ part: 'test' }))
 * const tagger = hmmTagger().fit(train)
 * const baseline = hmmTagger({ transitions: false }).fit(train)
 * tagger.score(test.sequences, test.labels) > baseline.score(test.sequences, test.labels) // => true
 * tagger.predict([['We', 'can', 'open', 'the', 'can', '.']]) // => [['PRON', 'AUX', 'VERB', 'DET', 'NOUN', 'PUNCT']]
 * ```
 */
export function hmmTagger(hyper: Partial<HmmTaggerHyper> = {}): HmmTaggerEstimator {
  checkOptions('pgm/hmmTagger', hyper, {
    transitions: 'boolean',
    alpha: 'number',
    unknown: ['smooth', 'shape'],
    rare: 'number',
  })
  const full = { ...defaults, ...hyper }
  return estimatorOf(baseOf(full), full)
}
