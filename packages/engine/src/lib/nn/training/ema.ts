/**
 * The exponential moving average of parameters, the slow target of self-distillation methods (BYOL, BGRL, DINO, mean teacher):
 * `target <- decay target + (1 - decay) online` on two parameter trees of one shape.
 */

import { OmaiError } from '../../base/index.ts'
import { add, mul, treeMap, type Value } from '../../tensor/index.ts'

/**
 * One step of the exponential moving average of a parameter tree (or a flat vector) towards another.
 *
 * @param target - The moving average so far.
 * @param online - The parameters it follows (the same structure).
 * @param decay - The weight kept by the target, in [0, 1] (0.99 is typical; 1 never moves, 0 copies the online side).
 * @returns The new target, `decay target + (1 - decay) online`, leaf by leaf.
 * @throws OmaiError with code `value` for a decay outside [0, 1] or trees that differ in structure.
 * @concept self-supervised-learning
 * @index function Exponential moving average step for a parameter tree, the target of BYOL-style methods.
 * @example
 * ```ts
 * import { emaUpdate } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * import { tensor } from 'omai-engine/tensor'
 * toArray(emaUpdate({ w: tensor([0, 10]) }, { w: tensor([10, 0]) }, 0.9).w) // => [1, 9]
 * ```
 */
export function emaUpdate<T>(target: T, online: T, decay: number): T {
  if (!(decay >= 0 && decay <= 1)) throw new OmaiError('value', `emaUpdate: decay must be in [0, 1], got ${decay}`)
  return treeMap((a, b) => add(mul(a, decay), mul(b as Value, 1 - decay)), target, online)
}
