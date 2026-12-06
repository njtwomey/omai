/**
 * Objectives of self-supervised pre-training that compare a learner with a target it builds for itself: the
 * cross-entropy of self-distillation from a centred, sharpened teacher (DINO) with the moving average of the centre that
 * keeps the teacher from collapsing, and the discriminator loss of Deep Graph Infomax, which tells the node embeddings
 * of a graph from those of a feature-shuffled copy.
 */

import { OmaiError } from '../base/index.ts'
import { type Key, permutation } from '../random/index.ts'
import {
  add,
  asTensor,
  broadcastTo,
  div,
  eye,
  logSoftmax,
  matmul,
  mean,
  mul,
  neg,
  ones,
  promoteFloat,
  reshape,
  sigmoid,
  softmax,
  stopGradient,
  sub,
  sum,
  type TensorLike,
  take,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { checkScalar } from './_reduce.ts'
import { binaryCrossEntropyWithLogits, crossEntropy } from './classification.ts'

/** Options of {@link selfDistillationLoss}. */
export interface SelfDistillationOptions {
  /** Temperature of the student softmax (default 0.1). */
  readonly studentTemperature?: number
  /** Temperature of the teacher softmax (default 0.04): below the student's it sharpens the target. */
  readonly teacherTemperature?: number
  /** The centre `[K]` subtracted from the teacher logits before the softmax; see {@link updateCentre}. */
  readonly centre?: TensorLike
  /**
   * Multi-crop pairing: the inputs are `[crops, B, K]` and every student crop is scored against every teacher crop
   * but its own (teacher crop t is student crop t), averaged over the pairs. The teacher has the first T of the
   * student's S crops. Without it the inputs are `[..., B, K]` and are compared element by element.
   */
  readonly multiCrop?: boolean
}

/**
 * The self-distillation loss of DINO (Caron et al., 2021): the cross-entropy from the teacher's distribution, a softmax
 * of its centred logits at a low temperature, to the student's softmax at a higher one, averaged over the batch.
 * Gradient flows to the student only. Centring pushes the teacher towards a uniform output and sharpening towards a
 * one-hot one; the two together stop it from collapsing.
 *
 * @param studentLogits - Student outputs `[..., B, K]`.
 * @param teacherLogits - Teacher outputs of the same shape (`[T, B, K]` against `[S, B, K]` for multi-crop).
 * @param options - studentTemperature, teacherTemperature, centre and multiCrop.
 * @returns The scalar loss, differentiable in the student logits.
 * @index function DINO self-distillation loss from a centred, sharpened teacher.
 * @concept self-supervised-learning
 * @example
 * ```ts
 * import { selfDistillationLoss } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * // Equal logits give equal distributions of two outcomes: the entropy ln 2.
 * Math.abs(item(selfDistillationLoss([[0, 0]], [[0, 0]], { studentTemperature: 1, teacherTemperature: 1 })) - Math.LN2) < 1e-15 // => true
 * ```
 */
export function selfDistillationLoss(
  studentLogits: TensorLike,
  teacherLogits: TensorLike,
  options: SelfDistillationOptions = {},
): Value {
  checkScalar('selfDistillationLoss', 'studentTemperature', options.studentTemperature, 'positive')
  checkScalar('selfDistillationLoss', 'teacherTemperature', options.teacherTemperature, 'positive')
  const [s, t] = promoteFloat(studentLogits, teacherLogits) as [Value, Value]
  const k = s.shape[s.shape.length - 1] ?? 0
  if (s.shape.length < 2 || t.shape.length !== s.shape.length || t.shape[t.shape.length - 1] !== k)
    throw new OmaiError(
      'shape',
      'selfDistillationLoss: student and teacher logits must be [..., B, K] of one rank and K',
    )
  const centred = options.centre === undefined ? t : sub(t, promoteFloat(options.centre)[0] as Value)
  const target = stopGradient(softmax(div(centred, options.teacherTemperature ?? 0.04), -1))
  const student = div(s, options.studentTemperature ?? 0.1)
  if (options.multiCrop !== true) return crossEntropy(student, target)
  if (s.shape.length !== 3 || t.shape[1] !== s.shape[1])
    throw new OmaiError('shape', 'selfDistillationLoss: multiCrop needs [crops, B, K] logits with one batch size')
  const [crops, batch] = [s.shape[0] ?? 0, s.shape[1] ?? 0]
  const views = t.shape[0] ?? 0
  if (views > crops) throw new OmaiError('shape', 'selfDistillationLoss: the teacher has more crops than the student')
  if (views * crops - views < 1)
    throw new OmaiError('value', 'selfDistillationLoss: multiCrop needs at least two crops')
  // pair[t, s] = mean over the batch of the cross-entropy from teacher crop t to student crop s.
  const logq = reshape(logSoftmax(student, -1), [crops, batch * k])
  const pair = neg(div(matmul(reshape(target, [views, batch * k]), transpose(logq)), batch))
  const others = sub(1, eye(views, crops))
  return div(sum(mul(pair, others)), views * crops - views)
}

/**
 * The moving-average centre of DINO: `momentum * centre + (1 - momentum) * mean of the teacher logits` over the batch
 * (and any leading crop axes), with no gradient. Pass the result as `centre` of {@link selfDistillationLoss} after each
 * step.
 *
 * @param centre - The current centre `[K]`.
 * @param teacherLogits - Teacher outputs `[..., K]`.
 * @param momentum - Weight of the old centre in [0, 1] (0.9 in DINO).
 * @returns The new centre `[K]`.
 * @example
 * ```ts
 * import { updateCentre } from 'omai-engine/losses'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(updateCentre([0, 0], [[2, 4], [4, 8]], 0.5)) // => [1.5, 3]
 * ```
 */
export function updateCentre(centre: TensorLike, teacherLogits: TensorLike, momentum: number): Value {
  checkScalar('updateCentre', 'momentum', momentum, 'unit')
  const [c, t] = promoteFloat(centre, teacherLogits) as [Value, Value]
  const k = c.shape[0] ?? 0
  if (c.shape.length !== 1 || t.shape[t.shape.length - 1] !== k)
    throw new OmaiError('shape', 'updateCentre: centre must be [K] and the logits [..., K]')
  const batchMean = mean(reshape(stopGradient(t), [-1, k]), 0)
  return add(mul(stopGradient(c), momentum), mul(batchMean, 1 - momentum))
}

/** Options of {@link dgiLoss}. */
export interface DgiOptions {
  /** Summary of the node embeddings `[n, d]` as a row `[1, d]` (default the sigmoid of their mean). */
  readonly readout?: (embeddings: Value) => Value
}

/**
 * Deep Graph Infomax (Velickovic et al., 2019): a discriminator scores node embeddings against a summary of the
 * whole graph, and must tell the embeddings of the real graph from those of a corrupted one (the node features
 * shuffled between nodes, the edges kept). The loss is the sum of the mean binary cross-entropies of the real nodes
 * (target 1) and the corrupted ones (target 0), which is twice their mean over all 2n scores. Everything composes
 * through `fit`: pass the encoder's and discriminator's `apply` as closures over the parameters.
 *
 * @param encode - Encoder from features `[n, f]` and an edge index to node embeddings `[n, d]`.
 * @param x - Node features `[n, f]`.
 * @param edgeIndex - Edges, as the encoder takes them.
 * @param discriminator - Scores of node embeddings `[n, d]` against the summary `[n, d]`, logits `[n]` or `[n, 1]`.
 * @param key - Key of the shuffle.
 * @param options - readout.
 * @returns The scalar loss, differentiable in whatever the closures read.
 * @index function Deep Graph Infomax loss: real against shuffled-feature node embeddings.
 * @concept self-supervised-learning
 * @example
 * ```ts
 * import { dgiLoss } from 'omai-engine/losses'
 * import { key } from 'omai-engine/random'
 * import { item, mul, sum } from 'omai-engine/tensor'
 * // A discriminator that cannot tell the two apart scores 0 everywhere: two terms of ln 2.
 * const loss = dgiLoss((x) => x, [[1], [2], [3]], [[0], [0]], (h) => mul(sum(h, 1), 0), key(0))
 * Math.abs(item(loss) - 2 * Math.LN2) < 1e-15 // => true
 * ```
 */
export function dgiLoss(
  encode: (x: Value, edgeIndex: Value) => Value,
  x: TensorLike,
  edgeIndex: TensorLike,
  discriminator: (embeddings: Value, summary: Value) => Value,
  key: Key,
  options: DgiOptions = {},
): Value {
  const [features] = promoteFloat(x) as [Value]
  const edges = asTensor(edgeIndex)
  const n = features.shape[0] ?? 0
  const real = encode(features, edges)
  const corrupted = encode(take(features, permutation(key, n), 0), edges)
  const summary = broadcastTo((options.readout ?? ((h) => sigmoid(mean(h, 0, true))))(real), real.shape)
  const scoreReal = discriminator(real, summary)
  const scoreFake = discriminator(corrupted, summary)
  return add(
    binaryCrossEntropyWithLogits(scoreReal, ones(scoreReal.shape)),
    binaryCrossEntropyWithLogits(scoreFake, zeros(scoreFake.shape)),
  )
}
