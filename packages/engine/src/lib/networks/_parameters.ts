/** Parameter trees as one vector, for the penalties and distances taken between sets of weights. */

import type { Params } from '../nn/index.ts'
import { concat, reshape, treeFlatten, type Value } from '../tensor/index.ts'

/** The leaves of a parameter tree as one vector, in the order of the tree. */
export const parameterVector = (params: Params): Value =>
  concat(
    treeFlatten(params).leaves.map((leaf) => reshape(leaf, [-1])),
    0,
  )
