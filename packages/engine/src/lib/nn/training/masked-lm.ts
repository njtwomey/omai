/**
 * Masked language modelling as a training objective and as a read-out: `maskedLanguageModelling` draws a fresh BERT mask
 * for every minibatch (`maskTokens`: 80% mask token, 10% random token, 10% kept) and scores the model's predictions at the
 * selected positions only; `fillMask` hides some positions of a sequence and lists the model's most probable tokens
 * for each, with their probabilities.
 */

import { OmaiError } from '../../base/index.ts'
import { type MaskTokensOptions, maskTokens } from '../../data/index.ts'
import { crossEntropy } from '../../losses/index.ts'
import { foldIn } from '../../random/index.ts'
import {
  arange,
  asTensor,
  cast,
  equal,
  expandDims,
  greater,
  isValue,
  mul,
  reshape,
  softmax,
  squeeze,
  sum,
  type TensorLike,
  take,
  toArray,
  topk,
  type Value,
  where,
} from '../../tensor/index.ts'
import type { Params } from '../module/module.ts'
import type { FitObjective } from './fit.ts'

/** Options of {@link maskedLanguageModelling}: those of `maskTokens`, with the rate defaulting to BERT's 15%. */
export interface MaskedLanguageModellingOptions extends Omit<MaskTokensOptions, 'rate'> {
  /** The share of positions selected for prediction (default 0.15; every row gets at least one). */
  readonly rate?: number
}

/**
 * The masked-language-modelling objective of BERT for `fit`: each minibatch of token ids `[B, T]` (the `x` of the
 * data; give the ids as `y` too, with `xy(ids, ids)`) is corrupted with a mask drawn from the step's key, the model reads
 * the corrupted ids and returns logits `[B, T, V]` (or a record with them as `output`, as the transformer language models
 * do), and the loss is the cross-entropy at the selected positions, averaged over them. A different mask at every step,
 * and on every pass over the data.
 *
 * @param options - `maskId`, `vocabulary` (the ids a random replacement is drawn from), `rate` (0.15), and the other options of `maskTokens`.
 * @returns A `FitObjective`.
 * @concept masked-language-modelling
 * @index function Masked language modelling objective for fit: a fresh BERT mask each batch.
 * @example
 * ```ts
 * import { maskedLanguageModelling } from 'omai-engine/nn'
 * // Ids 0 to 9 are words, 10 is the mask token.
 * typeof maskedLanguageModelling({ maskId: 10, vocabulary: 10 }) // => 'function'
 * ```
 */
export function maskedLanguageModelling(options: MaskedLanguageModellingOptions): FitObjective {
  const { rate = 0.15, ...rest } = options
  const ignoreIndex = options.ignoreIndex ?? -1
  return (params, batch, scope) => {
    const masked = maskTokens(batch.x, { ...rest, rate, ignoreIndex }, foldIn(scope.key, 0))
    const out: unknown = scope.apply(params, masked.input as Value)
    const logits = isValue(out) ? out : (out as { readonly output: Value }).output
    return crossEntropy(logits, masked.targets, { ignoreIndex })
  }
}

/** A model `fillMask` can read: parameters and a forward pass from ids to logits (or to a record with them as `output`). */
export interface MaskedModel {
  readonly params: Params
  apply(params: Params, ids: Value): Value | { readonly output: Value }
}

/** Options of {@link fillMask}. */
export interface FillMaskOptions {
  /** The id the hidden positions are replaced with. */
  readonly maskId: number
  /** How many candidates per position (default 5). */
  readonly k?: number
  /** Parameters to read the model with (default its own, which `fit` updates in place). */
  readonly params?: Params
  /** Ids that are never candidates (default the mask id). The probabilities are the model's, not renormalised. */
  readonly exclude?: readonly number[]
}

/** The candidates `fillMask` found. */
export interface MaskFill {
  /** The hidden positions. */
  readonly positions: readonly number[]
  /** `tokens[p][j]`: the `j`-th most probable id at hidden position `p`. */
  readonly tokens: readonly (readonly number[])[]
  /** `probs[p][j]`: its probability. */
  readonly probs: readonly (readonly number[])[]
}

/**
 * Fill-in with a masked language model: replace the given positions of a sequence with the mask id (all at once), run the
 * model, and list for each hidden position the `k` most probable tokens and their probabilities.
 *
 * @param model - A model from ids `[1, T]` to logits `[1, T, V]`.
 * @param ids - One sequence of token ids `[T]`.
 * @param positions - The positions to hide, each in `[0, T)`.
 * @param options - `maskId`, `k`, `params`, `exclude`.
 * @returns The positions with their ranked tokens and probabilities.
 * @throws OmaiError with code `shape` unless `ids` is a vector, and `value` for a position outside it.
 * @concept masked-language-modelling
 * @index function Fill-in: the most probable tokens at hidden positions of a masked language model.
 * @example
 * ```ts
 * import { fillMask } from 'omai-engine/nn'
 * import { tensor } from 'omai-engine/tensor'
 * // A model that gives every position the same distribution: 0.6 on token 2, 0.2 on token 0, 0.1 on tokens 1 and 3.
 * const row = [0.2, 0.1, 0.6, 0.1].map(Math.log)
 * const model = { params: {}, apply: () => tensor([[row, row, row]]) }
 * // Position 1 is hidden with the mask id 3, which is never a candidate.
 * fillMask(model, [0, 1, 3], [1], { maskId: 3, k: 2 }).tokens // => [[2, 0]]
 * ```
 */
export function fillMask(
  model: MaskedModel,
  ids: TensorLike,
  positions: readonly number[],
  options: FillMaskOptions,
): MaskFill {
  const row = asTensor(ids)
  if (row.shape.length !== 1)
    throw new OmaiError('shape', `fillMask: ids must be a vector of token ids, got [${row.shape.join(', ')}]`)
  const length = row.shape[0] ?? 0
  for (const p of positions)
    if (!Number.isInteger(p) || p < 0 || p >= length)
      throw new OmaiError('value', `fillMask: position ${p} is outside the ${length} tokens`)
  const hidden = greater(
    sum(
      cast(equal(reshape(arange(length), [length, 1]), reshape(asTensor(positions, 'int32'), [1, -1])), 'float64'),
      1,
    ),
    0,
  )
  const input = where(hidden, options.maskId, row)
  const out: unknown = model.apply(options.params ?? model.params, expandDims(cast(input, 'int32'), 0))
  const logits = squeeze(isValue(out) ? out : (out as { readonly output: Value }).output, 0)
  const probs = softmax(logits, -1)
  const vocabulary = probs.shape[1] ?? 0
  const excluded = new Set(options.exclude ?? [options.maskId])
  const keep = cast(
    equal(
      sum(
        cast(
          equal(reshape(arange(vocabulary), [vocabulary, 1]), reshape(asTensor([...excluded], 'int32'), [1, -1])),
          'float64',
        ),
        1,
      ),
      0,
    ),
    'float64',
  )
  const best = topk(mul(take(probs, asTensor(positions, 'int32'), 0), keep), options.k ?? 5)
  return {
    positions: [...positions],
    tokens: toArray(best.indices) as number[][],
    probs: toArray(best.values) as number[][],
  }
}
