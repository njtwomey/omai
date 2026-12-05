/**
 * The reference CPU backend, `cpu`: plain loops over row-major typed arrays implementing every kernel of the backend
 * contract, favouring clarity over speed: each kernel allocates a fresh output and never mutates its inputs.
 */

import { wrap } from './_cpu/_util.ts'
import { activationData, activationGradData } from './_cpu/activations.ts'
import { binary, cast, compare, map, map2, predicate, unary, where } from './_cpu/elementwise.ts'
import { fusedUpdateData } from './_cpu/fused.ts'
import { normaliseData, normaliseFixedData, normaliseGradData } from './_cpu/normalise.ts'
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
import { adaptiveAvgData, windowData } from './_cpu/windows.ts'
import type {
  ActivationKernel,
  Backend,
  FusedUpdate,
  NormSpec,
  NormWants,
  WindowKernel,
  WindowSpec,
} from './backend.ts'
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

/** The fused activation (see {@link Backend.activation}): the storage of `_cpu/activations.ts` wrapped as a tensor. */
function activation(kind: ActivationKernel, x: Tensor, scalars: readonly number[]): Tensor | undefined {
  const data = activationData(kind, x, scalars)
  return data === undefined ? undefined : wrap('float64', x.shape, data)
}

/** The fused slope of an activation times a cotangent (see {@link Backend.activationGrad}), wrapped as a tensor. */
function activationGrad(kind: ActivationKernel, x: Tensor, g: Tensor, scalars: readonly number[]): Tensor | undefined {
  const data = activationGradData(kind, x, g, scalars)
  return data === undefined ? undefined : wrap('float64', x.shape, data)
}

/** The fused normalisation (see {@link Backend.normalise}): the storage of `_cpu/normalise.ts` wrapped as tensors. */
function normalise(
  spec: NormSpec,
  x: Tensor,
  weight: Tensor | undefined,
  bias: Tensor | undefined,
  stats: boolean,
): readonly Tensor[] | undefined {
  const result = normaliseData(spec, x, weight, bias, stats)
  if (result === undefined) return undefined
  const y = wrap('float64', x.shape, result.y)
  if (result.mean === undefined || result.variance === undefined) return [y]
  return [y, wrap('float64', result.statsShape, result.mean), wrap('float64', result.statsShape, result.variance)]
}

/** The window kernels (see {@link Backend.window}): the storage of `_cpu/windows.ts` wrapped as a tensor. */
function window(kind: WindowKernel, spec: WindowSpec, inputs: readonly Tensor[]): Tensor | undefined {
  const result = windowData(kind, spec, inputs)
  return result === undefined ? undefined : wrap('float64', [...result.shape], result.data)
}

/** One stage of adaptive average pooling (see {@link Backend.adaptiveAvg}), wrapped as a tensor. */
function adaptiveAvg(x: Tensor, axis: number, size: number, adjoint: boolean): Tensor | undefined {
  const result = adaptiveAvgData(x, axis, size, adjoint)
  return result === undefined ? undefined : wrap('float64', [...result.shape], result.data)
}

/** The fused normalisation by given statistics (see {@link Backend.normaliseFixed}), wrapped as a tensor. */
function normaliseFixed(
  spec: NormSpec,
  x: Tensor,
  mean: Tensor,
  variance: Tensor,
  weight: Tensor | undefined,
  bias: Tensor | undefined,
): Tensor | undefined {
  const data = normaliseFixedData(spec, x, mean, variance, weight, bias)
  return data === undefined ? undefined : wrap('float64', x.shape, data)
}

/** The gradient of the fused normalisation (see {@link Backend.normaliseGrad}), wrapped as tensors. */
function normaliseGrad(
  spec: NormSpec,
  x: Tensor,
  g: Tensor,
  weight: Tensor | undefined,
  wants: NormWants,
): readonly (Tensor | undefined)[] | undefined {
  const result = normaliseGradData(spec, x, g, weight, wants)
  if (result === undefined) return undefined
  const flat = [result.length]
  return [
    result.dx === undefined ? undefined : wrap('float64', x.shape, result.dx),
    result.dweight === undefined ? undefined : wrap('float64', flat, result.dweight),
    result.dbias === undefined ? undefined : wrap('float64', flat, result.dbias),
  ]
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
  activation,
  activationGrad,
  normalise,
  normaliseGrad,
  normaliseFixed,
  fusedUpdate,
  argReduce,
  window,
  adaptiveAvg,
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
