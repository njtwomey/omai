/**
 * Autoregressive text generation, one token per step: greedy or sampled decoding with temperature, top-k, top-p and
 * min-p filtering, repetition, frequency and presence penalties, extra logit processors and token constraints. Provided
 * as the traced `decodingAlgorithm` and the `generate` function that runs it and returns the tokens with their
 * log-probabilities.
 */

import { argmaxOf, type Json, maxOf } from '../../base/index.ts'
import { categorical, foldIn, type Key, key as makeKey } from '../../random/index.ts'
import { exp, fromStorage, isfinite, type Tensor } from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  runAlgorithm,
  type Stepped,
  stepChannel,
  stepChannels,
  valueTypes,
} from '../../trace/index.ts'
import type { LanguageModel } from '../language-model.ts'
import { endOfDecoding } from './_end.ts'
import { chain, eosOf, promptIds, scoreNext } from './_shared.ts'
import type { TokenConstraint } from './constraints.ts'
import { entropyOfLogits, type LogitProcessor, logProbs } from './processors.ts'

const NEG = Number.NEGATIVE_INFINITY

/** Options of {@link generate} and {@link decodingAlgorithm}. */
export interface GenerateOptions {
  /** The most tokens to generate (default 16). */
  readonly maxNewTokens?: number
  /** Sample (default false: greedy). A temperature of 0 is greedy too. */
  readonly sample?: boolean
  readonly temperature?: number
  readonly topK?: number
  readonly topP?: number
  readonly minP?: number
  readonly repetitionPenalty?: number
  readonly frequencyPenalty?: number
  readonly presencePenalty?: number
  /** Further processors, applied after the penalties and the constraint and before temperature and filtering. */
  readonly processors?: readonly LogitProcessor[]
  /** Allowed tokens as a function of the generated tokens. */
  readonly constraint?: TokenConstraint
  /** Stop at this token (default the tokenizer's end-of-sequence id; `null` never stops early). */
  readonly eosId?: number | null
  /** Sampling key (default key(0)). */
  readonly key?: Key
  /**
   * Keep each step's distributions in the state's `last` (and in `generate`'s `steps`): the model's next-token
   * probabilities, the processed ones that were sampled from, and which tokens the processing kept (default false).
   */
  readonly recordDistributions?: boolean
}

/**
 * What one decoding step chose, and with `recordDistributions` the distributions it chose from.
 *
 * @example
 * ```ts
 * import { bigramLanguageModel, generate } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * const r = generate(bigramLanguageModel([[0, 5, 1], [0, 0, 5], [5, 0, 0]]), 'a', { maxNewTokens: 1, topK: 1, recordDistributions: true })
 * toArray(r.steps?.[0]?.kept ?? []) // => [0, 1, 0]
 * ```
 */
export interface DecodeStep {
  readonly token: number
  /** The model's log-probability of the token (before processing). */
  readonly logprob: number
  /** The entropy of the processed distribution. */
  readonly entropy: number
  /** The model's next-token probabilities `[V]`. */
  readonly probs?: Tensor
  /** The processed probabilities `[V]` (penalties, constraint, temperature, top-k, top-p, min-p), sampled from. */
  readonly processed?: Tensor
  /** The tokens the processing kept (a finite processed logit) `[V]`. */
  readonly kept?: Tensor<'bool'>
}

/** The state of a decoding run. */
export interface DecodeState {
  /** Prompt and generated tokens. */
  readonly tokens: readonly number[]
  readonly generated: readonly number[]
  /** The model's log-probability of the generated tokens (before processing). */
  readonly logprob: number
  readonly cache: unknown
  /** How many tokens the cache has seen. */
  readonly fed: number
  /** The last step: the token, its log-probability and entropy, and its distributions when recorded. */
  readonly last?: DecodeStep
  /** Why decoding ended: end-of-sequence, length, or a constraint that allows nothing. */
  readonly finished?: 'eos' | 'length' | 'constraint'
}

/** One record of the `token` channel. */
export type DecodedToken = { readonly id: number; readonly text: string }

/** What {@link decodingAlgorithm} writes. */
export interface DecodingChannels {
  readonly logprob: RealSteps
  readonly entropy: RealSteps
  readonly totalLogprob: RealSteps
  readonly token: Stepped<readonly DecodedToken[]>
}

/**
 * The channels of {@link decodingAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { decodingChannels } from 'omai-engine/nn/decoding'
 * Object.keys(decodingChannels) // => ['logprob', 'entropy', 'totalLogprob', 'token']
 * ```
 */
export const decodingChannels: ChannelTable<DecodingChannels> = {
  logprob: stepChannels.real("the model's log-probability of the chosen token"),
  entropy: stepChannels.real('entropy of the processed next-token distribution'),
  totalLogprob: stepChannels.real('log-probability of the generated text so far'),
  token: stepChannel(
    'the chosen token (id and text)',
    valueTypes.record({ id: valueTypes.integer(), text: valueTypes.text() }),
  ),
}

/**
 * Autoregressive decoding as a traced {@link Algorithm}, one token per step: greedy or sampled with temperature,
 * top-k, top-p and min-p filtering, repetition, frequency and presence penalties, further logit processors and an
 * allowed-token constraint. Records the model's log-probability and the entropy of the processed distribution as
 * metrics and each chosen token as a `token` message; stops at the end-of-sequence token, the length limit, or when
 * a constraint allows nothing. With `recordDistributions` each step keeps the model's and the processed next-token
 * distributions and the kept tokens in `last`, also logged as the tensors `probs`, `processed` and `kept` (role
 * `state`) when the run's policy records them.
 *
 * @param lm - The language model.
 * @param prompt - Token ids or text (an empty prompt starts from BOS).
 * @param options - The decoding options.
 * @returns The algorithm (run it for maxNewTokens steps).
 * @concept decoding
 * @index algorithm Autoregressive decoding (greedy, sampling or beam).
 * @example
 * ```ts
 * import { decodingAlgorithm, bigramLanguageModel } from 'omai-engine/nn'
 * decodingAlgorithm(bigramLanguageModel([[0, 1], [1, 0]]), [0], {}).name // => 'decode'
 * ```
 */
export function decodingAlgorithm(
  lm: LanguageModel,
  prompt: readonly number[] | string,
  options: GenerateOptions = {},
): Algorithm<DecodeState, keyof DecodingChannels> {
  const start = promptIds(lm, prompt)
  const maxNew = options.maxNewTokens ?? 16
  const eos = eosOf(lm, options)
  const { pre, post } = chain(options, start.length)
  const sampling = options.sample === true && (options.temperature === undefined || options.temperature > 0)
  const record = options.recordDistributions === true
  return {
    name: 'decode',
    config: {
      strategy: sampling ? 'sample' : 'greedy',
      maxNewTokens: maxNew,
      temperature: options.temperature ?? null,
      topK: options.topK ?? null,
      topP: options.topP ?? null,
      minP: options.minP ?? null,
      repetitionPenalty: options.repetitionPenalty ?? null,
      constrained: options.constraint !== undefined,
    } as Json,
    schema: channels({
      metrics: {
        logprob: { description: decodingChannels.logprob.description, unit: 'nats' },
        entropy: { description: decodingChannels.entropy.description, unit: 'nats' },
        totalLogprob: { description: decodingChannels.totalLogprob.description, unit: 'nats' },
      },
      tensors: record
        ? {
            probs: { role: 'state', description: "the model's next-token probabilities", shape: ['v'] },
            processed: { role: 'state', description: 'the processed probabilities, sampled from', shape: ['v'] },
            kept: { role: 'state', description: 'the tokens the processing kept', shape: ['v'] },
          }
        : {},
      messages: { token: { description: decodingChannels.token.description } },
    }),
    init: () => ({ tokens: start, generated: [], logprob: 0, cache: undefined, fed: 0 }),
    step: (s, ctx) => {
      const scored = scoreNext(lm, s.tokens, s.cache, s.fed)
      const model = logProbs(scored.logits)
      const processed = post(pre(scored.logits, s.tokens), s.tokens)
      if (maxOf(processed) === NEG) return { ...s, cache: scored.cache, fed: scored.fed, finished: 'constraint' }
      const token = sampling
        ? (categorical(options.key === undefined ? ctx.key : foldIn(options.key, ctx.t), processed, [1], {
            logits: true,
          }).data[0] ?? 0)
        : argmaxOf(processed)
      const lp = model[token] ?? NEG
      const entropy = entropyOfLogits(processed)
      ctx.run.message(ctx.t, 'token', { id: token, text: lm.tokenizer.decode([token]) })
      const recorded = record ? distributionsOf(model, processed) : undefined
      if (recorded !== undefined)
        for (const [name, value] of Object.entries(recorded)) ctx.run.tensor(ctx.t, name, 'state', value)
      const generated = [...s.generated, token]
      const finished = token === eos ? 'eos' : generated.length >= maxNew ? 'length' : undefined
      return {
        tokens: [...s.tokens, token],
        generated,
        logprob: s.logprob + lp,
        cache: scored.cache,
        fed: scored.fed,
        last: { token, logprob: lp, entropy, ...(recorded ?? {}) },
        ...(finished === undefined ? {} : { finished }),
      }
    },
    // A token with a NaN log-probability says the model has left the finite numbers (-Infinity is a token it rules out).
    done: (s) => {
      if (s.last !== undefined && Number.isNaN(s.last.logprob)) return 'diverged'
      return s.finished === undefined ? undefined : 'completed'
    },
    reason: (s, _t, status) => {
      if (status === 'diverged') return 'the log-probability of the chosen token is NaN'
      return status === 'completed' && s.finished !== undefined ? endOfDecoding(s.finished, maxNew) : undefined
    },
    observe: (s): ObservationOf<DecodingChannels> => ({
      metrics:
        s.last === undefined ? {} : { logprob: s.last.logprob, entropy: s.last.entropy, totalLogprob: s.logprob },
    }),
  }
}

/** The model's and the processed distributions of a step and the tokens the processing kept, as tensors. */
function distributionsOf(
  model: readonly number[],
  processed: readonly number[],
): { readonly probs: Tensor; readonly processed: Tensor; readonly kept: Tensor<'bool'> } {
  const v = model.length
  return {
    probs: exp(fromStorage(Float64Array.from(model), [v], 'float64')) as Tensor,
    processed: exp(fromStorage(Float64Array.from(logProbs(processed)), [v], 'float64')) as Tensor,
    kept: isfinite(fromStorage(Float64Array.from(processed), [v], 'float64')) as Tensor<'bool'>,
  }
}

/** Result of {@link generate}. */
export interface GenerateResult {
  /** Prompt and generated tokens. */
  readonly tokens: readonly number[]
  readonly generated: readonly number[]
  /** The generated tokens decoded. */
  readonly text: string
  /** The model's log-probability of the generated tokens. */
  readonly logprob: number
  readonly finished: 'eos' | 'length' | 'constraint'
  /** Every step's choice and distributions (with `recordDistributions`). */
  readonly steps?: readonly DecodeStep[]
}

/**
 * Generate a continuation of a prompt (runs {@link decodingAlgorithm}).
 *
 * @param lm - The language model.
 * @param prompt - Token ids or text.
 * @param options - Decoding options and the run's tracer and policy.
 * @returns The tokens, text, log-probability, why decoding stopped and, with `recordDistributions`, every step.
 * @concept decoding
 * @index function Autoregressive text generation with temperature, top-k and top-p.
 * @example
 * ```ts
 * import { generate, bigramLanguageModel } from 'omai-engine/nn'
 * generate(bigramLanguageModel([[0, 5, 0], [0, 0, 5], [5, 0, 0]]), 'a', { maxNewTokens: 4 }).text // => 'bcab'
 * const top = generate(bigramLanguageModel([[0, 5, 1], [0, 0, 5], [5, 0, 0]]), 'a', { maxNewTokens: 1, sample: true, topK: 2, recordDistributions: true })
 * top.steps?.[0]?.kept?.shape // => [3]
 * ```
 */
export function generate(
  lm: LanguageModel,
  prompt: readonly number[] | string,
  options: GenerateOptions & Partial<Omit<RunOptions, 'maxSteps'>> = {},
): GenerateResult {
  const inner = decodingAlgorithm(lm, prompt, options)
  const steps: DecodeStep[] = []
  const alg: Algorithm<DecodeState> =
    options.recordDistributions === true
      ? {
          ...inner,
          step: (s, ctx) => {
            const next = inner.step(s, ctx)
            if (next.last !== undefined && next.last !== s.last) steps.push(next.last)
            return next
          },
        }
      : inner
  const { tracer, policy, parent, runId } = options
  const r = runAlgorithm(alg, {
    maxSteps: options.maxNewTokens ?? 16,
    key: options.key ?? makeKey(0),
    ...(tracer === undefined ? {} : { tracer }),
    ...(policy === undefined ? {} : { policy }),
    ...(parent === undefined ? {} : { parent }),
    ...(runId === undefined ? {} : { runId }),
  })
  const s = r.state
  return {
    tokens: s.tokens,
    generated: s.generated,
    text: lm.tokenizer.decode(s.generated),
    logprob: s.logprob,
    finished: s.finished ?? 'length',
    ...(options.recordDistributions === true ? { steps } : {}),
  }
}
