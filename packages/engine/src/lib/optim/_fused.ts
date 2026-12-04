/**
 * Runs a fused optimiser update over the leaves of trees: for each leaf the one-pass kernel of `tensor` where it applies (concrete
 * float64 tensors of one shape), and the composition of tensor operations it replaces otherwise (a traced value inside `grad`,
 * `jvp` or `vmap`, another dtype), so an optimiser step stays differentiable and gives the same bits either way. Private to the
 * domain.
 */

import { type FusedUpdate, fusedUpdate, treeFlatten, treeMap, treeUnflatten, type Value } from '../tensor/index.ts'

/**
 * Map a fused update over trees of one structure, leaf by leaf.
 *
 * @param kind - The fused update.
 * @param outputs - How many trees it gives (the outputs of the kind).
 * @param scalars - The plain numbers of the kind.
 * @param composed - The composition of tensor operations the kind replaces, for a leaf the kernel does not take: the same
 * operands in, the same outputs out.
 * @param trees - The operand trees, in the order of the kind's operands.
 * @returns The output trees, with the structure of the first operand tree.
 */
export function mapFused(
  kind: FusedUpdate,
  outputs: number,
  scalars: readonly number[],
  composed: (...leaves: Value[]) => Value[],
  ...trees: readonly [unknown, ...unknown[]]
): unknown[] {
  const columns = Array.from({ length: outputs }, (): Value[] => [])
  const first = treeMap(
    (...leaves: Value[]): Value => {
      const results = fusedUpdate(kind, leaves, scalars) ?? composed(...leaves)
      for (const [j, result] of results.entries()) columns[j]?.push(result)
      return results[0] as Value
    },
    ...trees,
  )
  const { def } = treeFlatten(first)
  return columns.map((column) => treeUnflatten(def, column))
}
