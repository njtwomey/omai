/**
 * An n-gram model (`ngramModel`: counts with Kneser-Ney or another smoother) as a `LanguageModel`, so decoding,
 * beam search, constraints and the scoring helpers run on it like on a neural one. The tokens are the model's words
 * (characters for a character model); its end token also starts a sequence, as the model's own sentence padding does.
 */
import { OmaiError } from '../base/index.ts'
import { asTensor, isValue, log, stack, sub, sum, take, toArray, type Value } from '../tensor/index.ts'
import type { NgramModel } from '../text/index.ts'
import type { LanguageModel, TokenBatch, Tokenizer } from './language-model.ts'

/** Options of {@link ngramLanguageModel}. */
export interface NgramLanguageModelOptions {
  /**
   * The tokens, in id order: token i is `vocabulary[i]`. Default: the model's whole vocabulary (its end and unknown
   * tokens included). A shorter list restricts the model: the probabilities are renormalised over the listed tokens
   * (the model's unknown token, say, is left out so every prediction is a real token).
   */
  readonly vocabulary?: readonly string[]
  /**
   * What separates tokens in text: `''` for characters, `' '` for words. Default `''` when every token other than the
   * model's end and unknown tokens is one character, otherwise `' '`.
   */
  readonly separator?: string
}

/** The cache of an n-gram language model: the tokens fed so far in each row. */
export type NgramCache = readonly (readonly number[])[]

/**
 * An n-gram model as a language model. Token ids index `vocabulary` (default: the model's vocabulary). The logits of a
 * position are the log of `model.distribution(context)` over the vocabulary, renormalised when the vocabulary is a
 * subset of the model's. A row that starts with the model's end token has it read as the start of the sequence: the
 * context is padded with the model's start symbol, as in training, and the first token is not predicted from anything.
 * The model's end token is the tokenizer's `bosId` and `eosId`. The cache is the tokens fed so far, so incremental
 * decoding asks the model only about the new positions.
 *
 * @param model - A fitted n-gram model (`ngramModel`).
 * @param options - The token list and the separator.
 * @returns The language model.
 * @throws OmaiError with code `value` for a listed token the model does not know, a repeated token, or a model with no listed tokens.
 * @concept language-models
 * @index function Wrap a fitted n-gram model as a language model for decoding and scoring.
 * @example
 * ```ts
 * import { ngramLanguageModel, generate } from 'omai-engine/nn'
 * import { ngramModel } from 'omai-engine/text'
 * // A model of 'abab…': after an a comes a b, after a b an a, and then the end.
 * const model = ngramModel([['a', 'b', 'a', 'b']], { order: 2 })
 * const lm = ngramLanguageModel(model)
 * generate(lm, [lm.tokenizer.bosId ?? 0], { maxNewTokens: 3 }).text // => 'aba'
 * ```
 */
export function ngramLanguageModel(
  model: NgramModel,
  options: NgramLanguageModelOptions = {},
): LanguageModel<NgramCache> {
  const vocabulary = options.vocabulary ?? model.vocabulary
  if (vocabulary.length === 0) throw new OmaiError('value', 'ngramLanguageModel: no tokens')
  if (new Set(vocabulary).size !== vocabulary.length)
    throw new OmaiError('value', 'ngramLanguageModel: repeated tokens')
  const columns = vocabulary.map((w) => model.vocabulary.indexOf(w))
  const missing = vocabulary.find((_, i) => columns[i] === -1)
  if (missing !== undefined) throw new OmaiError('value', `ngramLanguageModel: the model has no token '${missing}'`)
  const index = new Map(vocabulary.map((w, i) => [w, i]))
  const endId = index.get(model.eos)
  const unkId = index.get(model.unk)
  const separator =
    options.separator ?? (vocabulary.every((w) => w === model.eos || w === model.unk || [...w].length === 1) ? '' : ' ')
  const tokenizer: Tokenizer = {
    vocabSize: vocabulary.length,
    encode: (text) =>
      (separator === '' ? [...text] : text.split(separator).filter((w) => w !== '')).map((w) => {
        const id = index.get(w) ?? unkId
        if (id === undefined) throw new OmaiError('value', `ngramLanguageModel: '${w}' is not a token of the model`)
        return id
      }),
    decode: (ids) =>
      ids
        .filter((i) => i !== endId)
        .map((i) => vocabulary[i] ?? '')
        .join(separator),
    ...(endId === undefined ? {} : { bosId: endId, eosId: endId }),
  }
  const rows = (tokens: TokenBatch): number[][] =>
    isValue(tokens) ? (toArray(tokens) as number[][]) : tokens.map((r) => [...r])
  const word = (id: number): string => {
    const w = vocabulary[id]
    if (w === undefined) throw new OmaiError('value', `ngramLanguageModel: token ${id} is not in the vocabulary`)
    return w
  }
  /** Log-probabilities over the vocabulary of the token after each position of `row` from `from` on. */
  const score = (row: readonly number[], from: number): Value => {
    const starts = endId !== undefined && row[0] === endId
    const pad = starts ? Array.from({ length: model.order - 1 }, () => model.bos) : []
    const positions = row.slice(from).map((_, k) => {
      const t = from + k
      const context = [...pad, ...row.slice(starts ? 1 : 0, t + 1).map(word)]
      const p = take(asTensor(model.distribution(context)), columns, 0)
      return sub(log(p), log(sum(p)))
    })
    return stack(positions, 0)
  }
  const batch = (all: readonly (readonly number[])[], from: readonly number[]): Value =>
    stack(
      all.map((row, b) => score(row, from[b] ?? 0)),
      0,
    )
  return {
    tokenizer,
    vocabSize: vocabulary.length,
    logits: (tokens) => {
      const r = rows(tokens)
      return batch(
        r,
        r.map(() => 0),
      )
    },
    initCache: (size) => Array.from({ length: size }, () => []),
    step: (tokens, cache) => {
      const added = rows(tokens)
      if (added.length !== cache.length)
        throw new OmaiError('shape', 'ngramLanguageModel: the batch and the cache differ')
      const all = added.map((row, b) => [...(cache[b] ?? []), ...row])
      return {
        logits: batch(
          all,
          cache.map((c) => c.length),
        ),
        cache: all,
      }
    },
  }
}
