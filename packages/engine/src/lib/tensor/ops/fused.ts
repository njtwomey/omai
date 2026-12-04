/**
 * Fused optimiser updates: the one-pass form of the chains of elementwise operations that Adam, RMSprop, momentum and the
 * other element-wise optimisers evaluate for each parameter array, for concrete float64 tensors of one shape. The result
 * equals the chain bit for bit; the optimisers use it where it applies and keep the chain inside a transformation.
 */

import type { FusedUpdate } from '../backend.ts'
import { isTensor, type Tensor } from '../tensor.ts'
import type { Value } from '../traced.ts'

/**
 * One fused optimiser update (a kind of {@link FusedUpdate}: Adam, AMSGrad, Adamax, NAdam, RAdam, RMSprop centred or not,
 * Adagrad, Adadelta, Lion, momentum with or without Nesterov, ADVI, and the decay of weights) over concrete float64 tensors of
 * one shape. Each kind takes the operands, the plain numbers and gives the outputs listed with {@link FusedUpdate}; the
 * numbers are those the chain of operations would use (`1 - b1` and the bias corrections are formed by the caller, so that
 * the result is the chain's, bit for bit). It is not differentiable: for a traced value, another dtype, shapes that
 * differ or a backend without the kernel it returns `undefined`, and the caller composes the operations instead.
 *
 * @param kind - The update.
 * @param inputs - The operand tensors of the kind.
 * @param scalars - The plain numbers of the kind.
 * @returns The output tensors of the kind, or `undefined` where the fused kernel does not apply.
 * @throws OmaiError with code `value` for a wrong number of operands or plain numbers.
 * @example
 * ```ts
 * import { fusedUpdate, tensor, toArray } from 'omai-engine/tensor'
 * // Momentum with decay 0.5 after a first step: trace = g + 0.5 t, from g = 2 and t = 2.
 * const out = fusedUpdate('momentum', [tensor([2]), tensor([2])], [1, 0.5])
 * toArray(out?.[0] as never) // => [3]
 * // The decay of weights: g + p w.
 * toArray(fusedUpdate('decay', [tensor([1, 1]), tensor([2, 4])], [0.5])?.[0] as never) // => [2, 3]
 * ```
 */
export function fusedUpdate(
  kind: FusedUpdate,
  inputs: readonly Value[],
  scalars: readonly number[],
): readonly Tensor[] | undefined {
  const first = inputs[0]
  if (first === undefined || !isTensor(first)) return undefined
  const tensors: Tensor[] = []
  for (const x of inputs) {
    if (!isTensor(x) || x.backend !== first.backend) return undefined
    tensors.push(x)
  }
  return first.backend.fusedUpdate?.(kind, tensors, scalars)
}
