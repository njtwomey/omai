/**
 * Normalisation of the queries and keys of attention (QK-norm, Dehghani et al. 2023; used by Gemma 3, Qwen 3 and
 * OLMo 2): each head's query and key vector is normalised over the head dimension with a learned gain, after the
 * projection and before the rotary rotation, so the scores cannot grow with the norm of the activations and the softmax
 * stays away from saturation. `GroupedQueryAttention` and the transformer blocks call it through their `qkNorm` option.
 */

import { full, type Value, zeros } from '../../tensor/index.ts'
import { layerNorm, rmsNorm } from '../functional/normalisation.ts'
import type { Params } from './module.ts'

/** The normalisation of the queries and keys: RMS (gain only) or layer (gain and shift). */
export type QkNorm = 'rms' | 'layer'

/** The epsilon of the normalisation, as the LLaMA family. */
const EPS = 1e-6

/**
 * The parameters of one QK normalisation: a gain of ones over the head dimension (shared by the heads, as Qwen 3),
 * and a shift of zeros for the layer form.
 *
 * @param kind - `'rms'` or `'layer'`.
 * @param headDim - The width of one head.
 * @returns `weight` `[headDim]` and, for `'layer'`, `bias` `[headDim]`.
 * @example
 * ```ts
 * import { qkNormParams } from 'omai-engine/nn'
 * Object.keys(qkNormParams('layer', 4)) // => ['weight', 'bias']
 * ```
 */
export function qkNormParams(kind: QkNorm, headDim: number): Params {
  return { weight: full([headDim], 1), ...(kind === 'layer' ? { bias: zeros([headDim]) } : {}) }
}

/**
 * Normalise the queries or the keys of a layer over each head's vector, with the learned gain.
 *
 * @param x - Heads `[B, H, L, d_h]`.
 * @param params - What {@link qkNormParams} made (or its trained values).
 * @param kind - `'rms'` (divide by the root mean square) or `'layer'` (subtract the mean, divide by the deviation, add the
 *   shift).
 * @returns The normalised heads, of the same shape.
 * @throws OmaiError with code `shape` when the gain does not match the head width.
 * @concept attention
 * @reference Dehghani et al. (2023), Scaling vision transformers to 22 billion parameters.
 * @index function Normalise each head's queries or keys over the head dimension with a learned gain.
 * @example
 * ```ts
 * import { qkNormalise, qkNormParams } from 'omai-engine/nn'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * const q = tensor([[[[3, 4]]]])
 * toArray(qkNormalise(q, qkNormParams('rms', 2), 'rms')).flat(3).map((v) => Math.round(v * 1e4) / 1e4) // => [0.8485, 1.1314]
 * ```
 */
export function qkNormalise(x: Value, params: Params, kind: QkNorm): Value {
  const width = x.shape[x.shape.length - 1] ?? 0
  const weight = params['weight'] as Value
  return kind === 'rms'
    ? rmsNorm(x, width, { weight, eps: EPS })
    : layerNorm(x, width, { weight, bias: params['bias'] as Value, eps: EPS })
}
