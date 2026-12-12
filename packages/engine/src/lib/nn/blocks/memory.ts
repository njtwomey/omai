/**
 * Neural Turing machine memory (Graves, Wayne and Danihelka 2014): a memory matrix of N slots of width M that a controller
 * reads and writes through soft weightings over the slots. Addressing is in four differentiable stages, content
 * (`ntmContentWeights`: a softmax over the cosine similarity of a key to each slot, sharpened by a strength beta),
 * interpolation with the previous weighting (`ntmInterpolate`, a gate), a circular shift (`ntmShift`, a distribution over
 * neighbouring offsets) and sharpening (`ntmSharpen`, a power gamma), composed in `ntmAddress`. `ntmRead` takes the
 * weighted sum of the slots and `ntmWrite` erases then adds under the weighting. A controller that emits the head
 * parameters can be trained end to end with `fit`.
 */

import { OmaiError } from '../../base/index.ts'
import { cosineSimilarity } from '../../distances/index.ts'
import {
  add,
  asTensor,
  div,
  expandDims,
  matmul,
  mul,
  pow,
  reshape,
  roll,
  sliceAxis,
  softmax,
  sub,
  sum,
  type TensorLike,
  type Value,
} from '../../tensor/index.ts'

const val = (x: TensorLike): Value => asTensor(x) as Value

function memoryOf(memory: TensorLike, who: string): { value: Value; slots: number; width: number } {
  const value = val(memory)
  if (value.shape.length !== 2)
    throw new OmaiError('shape', `${who}: memory must be [N, M], got [${value.shape.join(', ')}]`)
  return { value, slots: value.shape[0] ?? 0, width: value.shape[1] ?? 0 }
}

function weightsOf(w: TensorLike, slots: number, who: string): Value {
  const value = val(w)
  if (value.shape.length !== 1 || value.shape[0] !== slots)
    throw new OmaiError('shape', `${who}: weighting must be [${slots}], got [${value.shape.join(', ')}]`)
  return value
}

/**
 * The content weighting: a softmax over the slots of beta times the cosine similarity between a key and each slot.
 *
 * @param memory - The memory `[N, M]`.
 * @param key - The key `[M]`.
 * @param beta - The key strength (at least 0): 0 gives the uniform weighting, a large beta a one-hot on the best match.
 * @returns The weighting `[N]`, positive and summing to 1.
 * @throws OmaiError with code `shape` for a memory that is not `[N, M]` or a key of another width.
 * @concept recurrent-networks
 * @index function Neural Turing machine content addressing.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(blocks.ntmContentWeights([[1, 0], [0, 1]], [1, 0], 0)) // => [0.5, 0.5]
 * ```
 */
export function ntmContentWeights(memory: TensorLike, key: TensorLike, beta: TensorLike): Value {
  const { value, width } = memoryOf(memory, 'ntmContentWeights')
  const k = val(key)
  if (k.shape.length !== 1 || k.shape[0] !== width)
    throw new OmaiError('shape', `ntmContentWeights: key must be [${width}], got [${k.shape.join(', ')}]`)
  return softmax(mul(val(beta), cosineSimilarity.compute(value, k, {})))
}

/**
 * Interpolate with the previous weighting: `g w_content + (1 - g) w_previous`.
 *
 * @param content - The content weighting `[N]`.
 * @param previous - The weighting of the previous step `[N]`.
 * @param gate - The gate g in [0, 1]: 1 takes the content, 0 keeps the previous weighting.
 * @returns The gated weighting `[N]`.
 * @throws OmaiError with code `shape` when the two weightings differ in length.
 * @concept recurrent-networks
 * @index function Neural Turing machine interpolation with the previous weighting.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(blocks.ntmInterpolate([1, 0], [0, 1], 0.25)) // => [0.25, 0.75]
 * ```
 */
export function ntmInterpolate(content: TensorLike, previous: TensorLike, gate: TensorLike): Value {
  const c = val(content)
  const p = weightsOf(previous, c.shape[0] ?? 0, 'ntmInterpolate')
  const g = val(gate)
  return add(mul(g, c), mul(sub(1, g), p))
}

/**
 * Shift a weighting circularly by convolution with a distribution over offsets: `w~_i = sum_d s_d w_(i-d)`, where entry j of
 * `s` is the weight of the offset `j - floor(S / 2)` (for three entries, -1, 0 and +1: the middle one leaves the weighting
 * where it is, the last one moves it to the next slot).
 *
 * @param w - The weighting `[N]`.
 * @param shift - The distribution over offsets `[S]`, normally a softmax output.
 * @returns The shifted weighting `[N]`.
 * @throws OmaiError with code `shape` for a weighting or shift that is not a vector.
 * @concept recurrent-networks
 * @index function Neural Turing machine circular shift of a weighting.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(blocks.ntmShift([0.1, 0.2, 0.7], [0, 0, 1])) // => [0.7, 0.1, 0.2]
 * ```
 */
export function ntmShift(w: TensorLike, shift: TensorLike): Value {
  const x = val(w)
  const s = val(shift)
  if (x.shape.length !== 1 || s.shape.length !== 1 || (s.shape[0] ?? 0) < 1)
    throw new OmaiError('shape', `ntmShift: need vectors, got [${x.shape.join(', ')}] and [${s.shape.join(', ')}]`)
  const size = s.shape[0] ?? 1
  const centre = Math.floor(size / 2)
  let out: Value = mul(x, 0)
  for (let j = 0; j < size; j++) out = add(out, mul(sliceAxis(s, 0, j, j + 1), roll(x, j - centre)))
  return out
}

/**
 * Sharpen a weighting: `w_i^gamma / sum_j w_j^gamma`.
 *
 * @param w - A weighting `[N]` of non-negative entries with a positive sum.
 * @param gamma - The exponent (at least 1 sharpens; 1 only renormalises).
 * @returns The sharpened weighting `[N]`, summing to 1.
 * @throws OmaiError with code `shape` for a weighting that is not a vector.
 * @concept recurrent-networks
 * @index function Neural Turing machine sharpening of a weighting.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(blocks.ntmSharpen([0.25, 0.75], 2)) // => [0.1, 0.9]
 * ```
 */
export function ntmSharpen(w: TensorLike, gamma: TensorLike): Value {
  const x = val(w)
  if (x.shape.length !== 1) throw new OmaiError('shape', `ntmSharpen: need a vector, got [${x.shape.join(', ')}]`)
  const powered = pow(x, val(gamma))
  return div(powered, sum(powered))
}

/** The parameters of one head: what a controller emits for the addressing of one read or write. */
export interface NtmHead {
  /** The key `[M]` the content lookup compares with every slot. */
  readonly key: TensorLike
  /** The key strength beta, at least 0. */
  readonly beta: TensorLike
  /** The interpolation gate in [0, 1]. */
  readonly gate: TensorLike
  /** The distribution over shifts `[S]` (entry j is the offset `j - floor(S / 2)`). */
  readonly shift: TensorLike
  /** The sharpening exponent gamma, at least 1. */
  readonly gamma: TensorLike
}

/**
 * The addressing of one head: content weighting, interpolation with the previous weighting, circular shift, sharpening.
 * Differentiable in the memory, the previous weighting and every head parameter.
 *
 * @param memory - The memory `[N, M]`.
 * @param previous - The head's weighting at the previous step `[N]` (summing to 1).
 * @param head - The key, strength, gate, shift distribution and sharpening of this step.
 * @returns The new weighting `[N]`.
 * @throws OmaiError with code `shape` for a memory, key or weighting of the wrong shape.
 * @concept recurrent-networks
 * @index function Neural Turing machine addressing: content, gate, shift and sharpen into a weighting.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * // Location only: the gate 0 ignores the key, the shift [0, 0, 1] moves the weighting one slot on.
 * const head = { key: [1, 0], beta: 1, gate: 0, shift: [0, 0, 1], gamma: 1 }
 * toArray(blocks.ntmAddress([[1, 0], [0, 1], [1, 1]], [1, 0, 0], head)) // => [0, 1, 0]
 * ```
 */
export function ntmAddress(memory: TensorLike, previous: TensorLike, head: NtmHead): Value {
  const { slots } = memoryOf(memory, 'ntmAddress')
  const before = weightsOf(previous, slots, 'ntmAddress')
  const content = ntmContentWeights(memory, head.key, head.beta)
  return ntmSharpen(ntmShift(ntmInterpolate(content, before, head.gate), head.shift), head.gamma)
}

/**
 * Read from the memory: the weighted sum of the slots `sum_i w_i M_i`.
 *
 * @param memory - The memory `[N, M]`.
 * @param w - The weighting `[N]`.
 * @returns The read vector `[M]`.
 * @throws OmaiError with code `shape` for a memory or weighting of the wrong shape.
 * @concept recurrent-networks
 * @index function Neural Turing machine memory read.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(blocks.ntmRead([[1, 2], [3, 4]], [0.5, 0.5])) // => [2, 3]
 * ```
 */
export function ntmRead(memory: TensorLike, w: TensorLike): Value {
  const { value, slots, width } = memoryOf(memory, 'ntmRead')
  return reshape(matmul(reshape(weightsOf(w, slots, 'ntmRead'), [1, slots]), value), [width])
}

/**
 * Write to the memory: erase then add under the weighting, `M_i <- M_i (1 - w_i e) + w_i a`.
 *
 * @param memory - The memory `[N, M]`.
 * @param w - The weighting `[N]`.
 * @param erase - The erase vector `[M]` in [0, 1].
 * @param addVector - The add vector `[M]`.
 * @returns The new memory `[N, M]`.
 * @throws OmaiError with code `shape` for a memory, weighting, erase or add vector of the wrong shape.
 * @concept recurrent-networks
 * @index function Neural Turing machine memory write.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(blocks.ntmWrite([[1, 1], [2, 2]], [1, 0], [1, 1], [5, 6])) // => [[5, 6], [2, 2]]
 * ```
 */
export function ntmWrite(memory: TensorLike, w: TensorLike, erase: TensorLike, addVector: TensorLike): Value {
  const { value, slots, width } = memoryOf(memory, 'ntmWrite')
  const column = expandDims(weightsOf(w, slots, 'ntmWrite'), 1)
  const [e, a] = [val(erase), val(addVector)]
  for (const [name, v] of [
    ['erase', e],
    ['add', a],
  ] as const)
    if (v.shape.length !== 1 || v.shape[0] !== width)
      throw new OmaiError('shape', `ntmWrite: ${name} must be [${width}], got [${v.shape.join(', ')}]`)
  return add(mul(value, sub(1, mul(column, expandDims(e, 0)))), mul(column, expandDims(a, 0)))
}
