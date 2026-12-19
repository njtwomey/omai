/**
 * What the attention heads of a transformer did on a prompt: the attention weights of every head and the size of what
 * each key's value writes into the residual stream. They are read inside the forward pass of `residualModel` (same
 * normalisation, rotary angles and mask as the model's own), so a hook that edits the stream upstream changes the
 * patterns of the later blocks, which is what circuit analysis and head ablations need to see.
 */
import { OmaiError } from '../base/index.ts'
import { reshape, sliceAxis, stack, type TensorLike, toVector, type Value } from '../tensor/index.ts'
import type { ResidualModel, SiteHook } from './residual.ts'

/** The attention of every head of every block on one prompt. */
export interface HeadReadouts {
  /** Attention weights `[layer, head, query, key]`: each row sums to one over the keys the head may see. */
  readonly weights: Value
  /** The length of what each key's value writes to the stream through the head, `|v_j W_O^h|`, `[layer, head, key]`. */
  readonly valueNorms: Value
}

/** Options of {@link headReadouts}. */
export interface HeadReadoutOptions {
  /** A hook applied during the run (an ablation or a patch); the readouts are those of the edited run. */
  readonly hook?: SiteHook
}

/**
 * The attention weights and value norms of every head on one prompt, computed inside the forward pass of an opened
 * model, so the weights are the model's own (including rotary angles, the causal or sliding mask, soft-capping and
 * grouped key-value heads) and hooks upstream are respected.
 *
 * @param model - A model opened with `residualModel`.
 * @param tokens - One prompt, as token ids.
 * @param options - A `hook` to run under.
 * @returns Weights `[layer, head, query, key]` and value norms `[layer, head, key]`.
 * @throws OmaiError with code `value` for a model without blocks.
 * @concept mechanistic-interpretability
 * @index function Per-head attention weights and value norms, read inside the forward pass.
 * @example
 * ```ts
 * import { headReadouts, residualModel } from 'omai-engine/explain'
 * import { blocks } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * const m = residualModel(new blocks.TransformerLM(7, 8, 2, 2, { key: key(0) }))
 * const r = headReadouts(m, [1, 2, 3, 4])
 * [r.weights.shape, r.valueNorms.shape] // => [[2, 2, 4, 4], [2, 2, 4]]
 * ```
 */
export function headReadouts(model: ResidualModel, tokens: TensorLike, options: HeadReadoutOptions = {}): HeadReadouts {
  const tokensFlat = toVector(tokens, 'headReadouts')
  const run = model.run([tokensFlat], options.hook, { readouts: true })
  const layers = run.heads ?? []
  if (layers.length === 0) throw new OmaiError('value', 'headReadouts: the model has no attention heads')
  // Drop the batch axis of the single prompt.
  const first = (v: Value): Value => reshape(sliceAxis(v, 0, 0, 1), v.shape.slice(1))
  return {
    weights: stack(layers.map((l) => first(l.weights))),
    valueNorms: stack(layers.map((l) => first(l.valueNorms))),
  }
}
