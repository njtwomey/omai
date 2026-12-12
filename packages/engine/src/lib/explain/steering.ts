/**
 * Activation steering and directional ablation on an opened transformer: a steering vector read from the model's own
 * activations as a difference of means between prompts that show a behaviour and prompts that do not, a hook that adds
 * it to the residual stream with a scale, a hook that removes a direction from the stream (Arditi et al. 2024), and a
 * way to run several hooks together. All three are ordinary `SiteHook`s, so they work with `residualModel.run`, the
 * patching functions and `headReadouts`.
 */
import { OmaiError } from '../base/index.ts'
import {
  add,
  asTensor,
  div,
  expandDims,
  mean,
  mul,
  reshape,
  scatter,
  sliceAxis,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import type { ResidualModel, SiteHook, TokenRows } from './residual.ts'

/** Options of {@link steeringVector}. */
export interface SteeringVectorOptions {
  /** The site to read, such as `layer1.out` (a stream) or `layer0.mlp` (a component's write). */
  readonly site: string
  /** The position to read in every prompt; negative counts from the end (default -1, the last). */
  readonly position?: number
}

/** The stream of one prompt at a site and a position: `[D]`. */
function activationAt(model: ResidualModel, tokens: readonly number[], site: string, position: number): Value {
  const value = model.run([tokens]).sites.get(site)
  if (value === undefined) throw new OmaiError('value', `steering: unknown site '${site}'`)
  const t = value.shape[1] ?? 0
  const p = position < 0 ? t + position : position
  if (p < 0 || p >= t) throw new OmaiError('value', `steering: position ${position} is outside a prompt of ${t} tokens`)
  return reshape(sliceAxis(sliceAxis(value, 1, p, p + 1), 0, 0, 1), [value.shape[2] ?? 0])
}

/**
 * A steering vector: the mean of the activation at a site over positive prompts minus its mean over negative ones
 * (difference of means, as in activation addition and representation engineering). Adding it with a positive scale
 * moves a run towards what the positives share.
 *
 * @param model - A model opened with `residualModel`.
 * @param positives - Prompts that show the behaviour.
 * @param negatives - Prompts that do not.
 * @param options - The site and the position to read.
 * @returns The vector `[D]`.
 * @throws OmaiError with code `value` for an unknown site, a position outside a prompt or an empty group.
 * @concept mechanistic-interpretability
 * @index function Steering vector: difference of mean activations at a site.
 * @reference Turner et al. (2023), Activation addition: steering language models without optimization.
 * @example
 * ```ts
 * import { steeringVector } from 'omai-engine/explain'
 * import { plantedCopyCircuit, residualModel } from 'omai-engine/explain'
 * import { toFlat } from 'omai-engine/tensor'
 * const m = residualModel(plantedCopyCircuit().lm)
 * // The embedding at the last token is one-hot: token 0 minus token 1.
 * toFlat(steeringVector(m, [[3, 0]], [[3, 1]], { site: 'embed' })) // => [1, -1, 0, 0, 0, 0]
 * ```
 */
export function steeringVector(
  model: ResidualModel,
  positives: TokenRows,
  negatives: TokenRows,
  options: SteeringVectorOptions,
): Tensor {
  if (positives.length === 0 || negatives.length === 0)
    throw new OmaiError('value', 'steeringVector: give at least one positive and one negative prompt')
  const position = options.position ?? -1
  const groupMean = (rows: TokenRows): Value =>
    mean(stack(rows.map((r) => activationAt(model, r, options.site, position))), 0)
  return asTensor(sub(groupMean(positives), groupMean(negatives))) as Tensor
}

/** Options of {@link steer}. */
export interface SteerOptions {
  /** The site to add at. */
  readonly site: string
  /** The multiple of the vector to add (default 1). */
  readonly scale?: number
  /** Positions to add at (negative counts from the end), or `'all'` (default) or `'last'`. */
  readonly positions?: readonly number[] | 'all' | 'last'
}

/**
 * A hook that adds a steering vector, times a scale, to the activation at a site, at some or all positions.
 *
 * @param vector - The vector `[D]`.
 * @param options - The site, the scale and the positions.
 * @returns A hook for `residualModel.run`.
 * @concept mechanistic-interpretability
 * @index function Hook adding a steering vector to activations at a site.
 * @example
 * ```ts
 * import { plantedCopyCircuit, residualModel, steer } from 'omai-engine/explain'
 * import { toFlat } from 'omai-engine/tensor'
 * const m = residualModel(plantedCopyCircuit().lm)
 * const hook = steer([0, 0, 1, 0, 0, 0], { site: 'embed', scale: 2, positions: 'last' })
 * toFlat(m.run([[3, 0]], hook).sites.get('embed') as never) // => [0, 0, 0, 1, 0, 0, 1, 0, 2, 0, 0, 0]
 * ```
 */
export function steer(vector: TensorLike, options: SteerOptions): SiteHook {
  const v = asTensor(vector)
  const scale = options.scale ?? 1
  const where = options.positions ?? 'all'
  return (site, value) => {
    if (site !== options.site) return undefined
    const t = value.shape[1] ?? 1
    const shift = mul(v, scale)
    if (where === 'all') return add(value, shift)
    const wanted = where === 'last' ? [-1] : where
    const mask = scatter(
      zeros([t]),
      wanted.map((p) => [p < 0 ? t + p : p]),
      1,
    )
    return add(value, mul(expandDims(mask, 1), shift))
  }
}

/** Options of {@link ablateDirection}. */
export interface AblateDirectionOptions {
  /**
   * The sites to project at: their names, or a test of a name. Default: the embeddings and the write of every attention
   * and feed-forward sub-block (`embed`, `layer<i>.attn`, `layer<i>.mlp`), so nothing in the stream carries the direction.
   */
  readonly sites?: readonly string[] | ((site: string) => boolean)
}

const writesToStream = (site: string): boolean => site === 'embed' || /\.(attn|mlp)$/.test(site)

/**
 * A hook that removes a direction from the activations at some sites (directional ablation, Arditi et al. 2024):
 * `x - (x . d) d` for the unit vector `d`, at every position.
 *
 * @param direction - The direction `[D]` (any length; it is normalised).
 * @param options - The sites.
 * @returns A hook for `residualModel.run`.
 * @throws OmaiError with code `value` for a zero direction.
 * @concept mechanistic-interpretability
 * @reference Arditi et al. (2024), Refusal in language models is mediated by a single direction.
 * @index function Hook removing a direction from activations (directional ablation).
 * @example
 * ```ts
 * import { ablateDirection, plantedCopyCircuit, residualModel } from 'omai-engine/explain'
 * import { toFlat } from 'omai-engine/tensor'
 * const m = residualModel(plantedCopyCircuit().lm)
 * // The embeddings are one-hot: removing coordinate 0 empties token 0 and leaves token 1.
 * toFlat(m.run([[0, 1]], ablateDirection([1, 0, 0, 0, 0, 0])).sites.get('embed') as never) // => [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
 * ```
 */
export function ablateDirection(direction: TensorLike, options: AblateDirectionOptions = {}): SiteHook {
  const d = asTensor(direction)
  const length = sqrt(sum(square(d)))
  if (toFlat(length)[0] === 0) throw new OmaiError('value', 'ablateDirection: the direction is zero')
  const unit = div(d, length)
  const at = options.sites
  const applies = at === undefined ? writesToStream : typeof at === 'function' ? at : (s: string) => at.includes(s)
  return (site, value) => {
    if (!applies(site)) return undefined
    return sub(value, mul(sum(mul(value, unit), -1, true), unit))
  }
}

/**
 * Several hooks as one: each sees the site's activation as the previous ones left it.
 *
 * @param hooks - Hooks, applied in order.
 * @returns One hook.
 * @index function Several activation hooks combined into one.
 * @example
 * ```ts
 * import { ablateDirection, composeHooks, plantedCopyCircuit, residualModel, steer } from 'omai-engine/explain'
 * import { toFlat } from 'omai-engine/tensor'
 * const m = residualModel(plantedCopyCircuit().lm)
 * // Steer along coordinate 2, then remove coordinate 0: token 0 loses its one, the steered position gains a two.
 * const hook = composeHooks(
 *   steer([0, 0, 1, 0, 0, 0], { site: 'embed', scale: 2, positions: 'last' }),
 *   ablateDirection([1, 0, 0, 0, 0, 0]),
 * )
 * toFlat(m.run([[0, 0]], hook).sites.get('embed') as never) // => [0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0]
 * ```
 */
export function composeHooks(...hooks: readonly SiteHook[]): SiteHook {
  return (site, value) => {
    let current = value
    let changed = false
    for (const h of hooks) {
      const next = h(site, current)
      if (next !== undefined) {
        current = next
        changed = true
      }
    }
    return changed ? current : undefined
  }
}
