/**
 * The type of an optimiser's state in the variational loops. An optimiser of the `optim` domain keeps its state as a tree
 * whose branches are records and arrays and whose leaves are tensors (the moments of Adam, the history of a running sum), counts
 * and the `undefined` of a link with no state; the loops used to hold it as `unknown`. `OptimiserState` says what it is, and
 * `typedOptimiser` gives any optimiser that type, checking at its boundary that the state is what the type says.
 */

import { OmaiError } from '../../../base/index.ts'
import type { GradientTransformation } from '../../../optim/index.ts'
import { isValue, type Value } from '../../../tensor/index.ts'

/**
 * The state of an optimiser: a tree of tensors, with the numbers (step counts) and the `undefined` (a link that keeps nothing)
 * that its links add. The tensors of the moments have the shapes of the parameters they belong to.
 *
 * @index structure The state of an optimiser as a tree of tensors, numbers and empty links.
 */
export type OptimiserState =
  | undefined
  | null
  | boolean
  | number
  | string
  | Value
  | readonly OptimiserState[]
  | { readonly [key: string]: OptimiserState }

function isPlainRecord(x: object): boolean {
  const proto = Object.getPrototypeOf(x) as unknown
  return proto === Object.prototype || proto === null
}

/**
 * Check that a value is an {@link OptimiserState} and return it typed: a tree of records and arrays whose leaves are tensors,
 * numbers, booleans, strings, `null` or `undefined`.
 *
 * @param state - What an optimiser returned.
 * @param path - Where it sits, for the message.
 * @returns The same value, typed.
 * @throws OmaiError with code `value` naming the path of the first leaf that is none of those (a function, a class instance, a
 *   typed array).
 * @example
 * ```ts
 * import { optimiserState } from 'omai-engine/probprog/variational/params'
 * import { tensor } from 'omai-engine/tensor'
 * optimiserState({ count: 0, mu: { w: tensor([0, 0]) } }) // => { count: 0, mu: { w: tensor([0, 0]) } }
 * ```
 */
export function optimiserState(state: unknown, path = 'state'): OptimiserState {
  if (state === undefined || state === null) return state
  if (typeof state === 'number' || typeof state === 'boolean' || typeof state === 'string') return state
  if (isValue(state)) return state
  if (Array.isArray(state)) {
    for (const [i, x] of state.entries()) optimiserState(x, `${path}[${i}]`)
    return state as readonly OptimiserState[]
  }
  if (typeof state === 'object' && isPlainRecord(state)) {
    for (const [k, v] of Object.entries(state)) optimiserState(v, `${path}.${k}`)
    return state as { readonly [key: string]: OptimiserState }
  }
  throw new OmaiError('value', `optimiser state: ${path} is not a tensor, a number or a tree of them`)
}

/**
 * An optimiser seen with a typed state: the same `init` and `update` (the numbers are the optimiser's own), with the state
 * checked to be an {@link OptimiserState} where it leaves the optimiser, so the loop that threads it does not hold `unknown`.
 *
 * @param transformation - Any gradient transformation.
 * @returns The transformation with `OptimiserState` as its state.
 * @throws OmaiError with code `value` (from `init` or `update`) when the state is not a tree of tensors.
 * @concept optimisers
 * @index function An optimiser with its state typed as a tree of tensors.
 * @example
 * ```ts
 * import { adam } from 'omai-engine/optim'
 * import { typedOptimiser } from 'omai-engine/probprog/variational/params'
 * import { tensor } from 'omai-engine/tensor'
 * const o = typedOptimiser(adam({ learningRate: 0.1 }))
 * Array.isArray(o.init({ w: tensor([0]) })) // => true
 * ```
 */
export function typedOptimiser(transformation: GradientTransformation): GradientTransformation<OptimiserState> {
  return {
    name: transformation.name,
    init: (params) => optimiserState(transformation.init(params), 'init'),
    update: (grads, state, params) => {
      const r = transformation.update(grads, state, params)
      return { updates: r.updates, state: optimiserState(r.state, 'update') }
    },
  }
}
