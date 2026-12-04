/**
 * The reference CPU backend, `cpu`: plain loops over row-major typed arrays implementing every kernel of the backend
 * contract, favouring clarity over speed: each kernel allocates a fresh output and never mutates its inputs.
 */

import { wrap } from './_cpu/_util.ts'
import { binary, cast, compare, map, map2, predicate, unary, where } from './_cpu/elementwise.ts'
import { fusedUpdateData } from './_cpu/fused.ts'
import { argReduce, logsumexp, logsumexpGrad, reduce, scan, softmax } from './_cpu/reduce.ts'
import { argsort, argtopk } from './_cpu/sort.ts'
import {
  broadcastTo,
  concat,
  matmul,
  pad,
  putAlongAxisAdd,
  slice,
  sliceScatter,
  take,
  takeAlongAxis,
  takeScatter,
  transpose,
} from './_cpu/structure.ts'
import type { Backend, FusedUpdate } from './backend.ts'
import type { Tensor } from './tensor.ts'

/** The fused optimiser updates (see {@link Backend.fusedUpdate}): the storage of `_cpu/fused.ts` wrapped as tensors. */
function fusedUpdate(
  kind: FusedUpdate,
  inputs: readonly Tensor[],
  scalars: readonly number[],
): readonly Tensor[] | undefined {
  const result = fusedUpdateData(kind, inputs, scalars)
  return result?.data.map((data) => wrap('float64', result.shape, data))
}

/**
 * The reference CPU backend: plain loops over row-major typed arrays. It favours clarity over speed; every kernel
 * allocates a fresh output and never mutates its inputs.
 *
 * @returns The backend.
 * @concept tensor-backend
 * @example
 * ```ts
 * import { cpu } from 'omai-engine/tensor'
 * cpu.name // => 'cpu'
 * ```
 */
export const cpu: Backend = {
  name: 'cpu',
  wrap,
  unary,
  predicate,
  binary,
  compare,
  map,
  map2,
  reduce,
  logsumexp,
  logsumexpGrad,
  softmax,
  fusedUpdate,
  argReduce,
  scan,
  matmul,
  transpose,
  broadcastTo,
  slice,
  sliceScatter,
  concat,
  pad,
  take,
  takeScatter,
  takeAlongAxis,
  putAlongAxisAdd,
  where,
  cast,
  argsort,
  argtopk,
}
