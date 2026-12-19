/**
 * A dual encoder over frozen towers (CLIP with the encoders locked, Zhai et al. 2022): each side of a pair (a picture and
 * its caption, two halves of a signal, two views of a subject) has already been turned into features by an encoder that
 * is not trained here, and only a small projection head on each side is learnt, so that the two codes of a pair are
 * closer than the codes of rows that do not belong together. The `loss` slot (`dualLosses`) is the softmax loss of CLIP,
 * which finds each row's partner among the batch, or the sigmoid loss of SigLIP, which scores every pair on its own; the
 * sharpness of the similarities is learnt with the heads. How it goes wrong: with few pairs the heads match them by
 * heart (`dual/recallForward` on the training pairs is then far above the recall on new pairs), and a batch too small
 * gives too few rows to tell a partner from.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError, range } from '../base/index.ts'
import { type ObservableEstimator, observable } from '../estimator/bases/observable.ts'
import { type LearnData, requireTargets, type Verbs } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { clipLoss, sigmoidContrastive } from '../losses/index.ts'
import { hitRate } from '../metrics/index.ts'
import { mlp, type Params, ReLU, Tanh } from '../nn/index.ts'
import { applyUpdates, type GradientTransformation, optimisers } from '../optim/index.ts'
import { foldIn, type Key, permutation } from '../random/index.ts'
import {
  choice,
  completeOption,
  dict,
  int,
  type OptionTable,
  optionTable,
  real,
  type SpaceValue,
} from '../space/index.ts'
import {
  arange,
  asTensor,
  cast,
  div,
  exp,
  eye,
  floor,
  item,
  matmul,
  maximum,
  mean,
  minimum,
  mul,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  topk,
  transpose,
  type Value,
} from '../tensor/index.ts'
import {
  type ChannelTable,
  onceChannel,
  type RealSteps,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'

const WHO = 'dualEncoder'

/** One way of scoring the pairs of a batch. */
export interface DualLoss {
  /** The natural logarithm of the starting sharpness, which is then learnt. */
  readonly logScale: number
  /** The starting bias of the pair logits, which is then learnt (used by the sigmoid loss). */
  readonly bias: number
  /** The loss of unit codes `[b, code]` whose rows with one number are pairs. */
  readonly loss: (left: Value, right: Value, scale: Value, bias: Value) => Value
}

/** What a kind of dual loss is called. */
export interface DualLossProperties {
  /** Whether every pair is scored on its own, instead of each row choosing among the batch. */
  readonly pairwise: boolean
}

/**
 * The losses of a dual encoder: `clip` (default: a softmax over the batch in both directions, starting at temperature
 * 0.07) and `sigmoid` (SigLIP: every pair a binary question, starting at scale 10 and bias -10).
 *
 * @index table Dual encoder losses: CLIP softmax and SigLIP sigmoid.
 * @example
 * ```ts
 * import { dualLosses } from 'omai-engine/networks'
 * dualLosses.names // => ['clip', 'sigmoid']
 * ```
 */
export const dualLosses: OptionTable<DualLoss, DualLossProperties> = optionTable(
  {
    clip: {
      description: 'each row finds its partner among the batch, in both directions',
      properties: { pairwise: false },
      space: dict({ temperature: real(0.01, 5, { log: true, default: 0.07, label: 'starting temperature' }) }),
      make: (k) => ({
        logScale: -Math.log(Number(k['temperature'])),
        bias: 0,
        loss: (left, right, scale) => clipLoss(left, right, { logitScale: scale, normalise: false }),
      }),
    },
    sigmoid: {
      description: 'every pair of the batch is matched or not, on its own',
      properties: { pairwise: true },
      space: dict({
        scale: real(1, 100, { log: true, default: 10, label: 'starting scale' }),
        bias: real(-30, 0, { default: -10, label: 'starting bias' }),
      }),
      make: (k) => ({
        logScale: Math.log(Number(k['scale'])),
        bias: Number(k['bias']),
        loss: (left, right, scale, bias) =>
          sigmoidContrastive(left, right, { logitScale: scale, bias, normalise: false }),
      }),
    },
  },
  { default: 'clip', label: 'pair loss' },
)

/** The hyperparameters of {@link dualEncoder}. */
export interface DualEncoderHyper {
  /** A `dualLosses` option (default CLIP's). */
  readonly loss: SpaceValue
  /** The width of the shared code (default 16). */
  readonly code: number
  /** The hidden widths of each head (default none: a linear projection). */
  readonly hidden: readonly number[]
  readonly activation: 'relu' | 'tanh'
  /** Pairs in each batch, drawn without repeats (default 64; all of them if there are fewer). */
  readonly batchSize: number
  /** Gradient steps (default 300). */
  readonly steps: number
  readonly optimiser: SpaceValue
  readonly learningRate: number
}

/**
 * The defaults of {@link dualEncoder}.
 *
 * @example
 * ```ts
 * import { DUAL_ENCODER_DEFAULTS } from 'omai-engine/networks'
 * DUAL_ENCODER_DEFAULTS.batchSize // => 64
 * ```
 */
export const DUAL_ENCODER_DEFAULTS: DualEncoderHyper = {
  loss: { kind: 'clip' },
  code: 16,
  hidden: [],
  activation: 'relu',
  batchSize: 64,
  steps: 300,
  optimiser: { kind: 'adam' },
  learningRate: 0.01,
}

/** What a dual encoder's training can report. The reference pairs are up to 256 spread over the training data. */
export interface DualEncoderFitChannels {
  /** The loss of the step's batch. */
  readonly 'dual/loss': RealSteps
  /** The learnt sharpness that multiplies the cosines. */
  readonly 'dual/scale': RealSteps
  /** The share of reference left rows whose partner is the nearest right row, and the other way round. */
  readonly 'dual/recallForward': RealSteps
  readonly 'dual/recallBackward': RealSteps
  /** The mean cosine of the codes of a pair, and of two rows that are not a pair. */
  readonly 'dual/matched': RealSteps
  readonly 'dual/unmatched': RealSteps
  /** The codes of the reference pairs `[rows, code]`. */
  readonly 'dual/leftCodes': TensorSteps<'float64'>
  readonly 'dual/rightCodes': TensorSteps<'float64'>
}

/** The fit channels of {@link dualEncoder}. */
export const DUAL_ENCODER_FIT: ChannelTable<DualEncoderFitChannels> = {
  'dual/loss': stepChannels.real('pair loss of the batch', 'lower'),
  'dual/scale': stepChannels.real('sharpness multiplying the cosines'),
  'dual/recallForward': stepChannels.real('recall at 1 of the partner, left to right', 'higher'),
  'dual/recallBackward': stepChannels.real('recall at 1 of the partner, right to left', 'higher'),
  'dual/matched': stepChannels.real('mean cosine of a pair', 'higher'),
  'dual/unmatched': stepChannels.real('mean cosine of rows that are not a pair'),
  'dual/leftCodes': stepChannels.float64('left codes of the reference pairs', 'rows', 'code'),
  'dual/rightCodes': stepChannels.float64('right codes of the reference pairs', 'rows', 'code'),
}

/** What lies behind a query. */
export interface DualEncoderPredictChannels {
  /** The code of each left query `[queries, code]`. */
  readonly 'query/code': Tensor<'float64'>
}

/** The predict channels of {@link dualEncoder}. */
export const DUAL_ENCODER_PREDICT: ChannelTable<DualEncoderPredictChannels> = {
  'query/code': onceChannel('the code of each query', valueTypes.float64(['queries', 'code'])),
}

/** A fitted dual encoder as data. */
export type DualEncoderParams = {
  readonly left: Json
  readonly right: Json
  readonly leftWidths: number[]
  readonly rightWidths: number[]
  readonly activation: 'relu' | 'tanh'
  readonly scale: number
  readonly bias: number
}

/** What a fitted dual encoder does. */
export interface DualEncoderVerbs extends Verbs {
  /** The unit code of each left row `[m, code]`. */
  readonly transform: (x: TensorLike) => Tensor
  readonly predict: (x: TensorLike) => Tensor
  /** The unit code of each right row `[m, code]`. */
  readonly encodeRight: (y: TensorLike) => Tensor
  /** The cosine of every left row with every right row `[m, k]`. */
  readonly similarity: (x: TensorLike, y: TensorLike) => Tensor
  /** For each left query, the right rows of the gallery nearest to it, nearest first `[m, k]`. */
  readonly retrieve: (x: TensorLike, gallery: TensorLike, k?: number) => Tensor
  /** The share of left rows whose own partner is among their `k` nearest right rows. */
  readonly recall: (data: LearnData, k?: number) => number
  /** Recall at 1. */
  readonly score: (data: LearnData) => number
}

/** The state of a training. */
export interface DualEncoderState {
  readonly params: { readonly left: Params; readonly right: Params; readonly logScale: Tensor; readonly bias: Tensor }
  readonly memory: unknown
  readonly step: number
}

/** {@link dualEncoder} with typed observables. */
export type DualEncoder = ObservableEstimator<
  DualEncoderHyper,
  DualEncoderState,
  DualEncoderParams,
  DualEncoderVerbs,
  string,
  { readonly predicted: Tensor },
  DualEncoderFitChannels,
  DualEncoderPredictChannels
>

const activations = { relu: ReLU, tanh: Tanh }

const headOf = (widths: readonly number[], activation: 'relu' | 'tanh', key?: Key) => {
  const Activation = activations[activation]
  return mlp(widths, { activation: () => new Activation(), ...(key === undefined ? {} : { key }) })
}

const unit = (z: Value): Value => div(z, sqrt(maximum(sum(square(z), 1, true), 1e-24)))

/** The most the sharpness may grow to, as CLIP clips it. */
const MAX_LOG_SCALE = Math.log(100)

function matrix(x: TensorLike, width: number | undefined, what: string): Tensor {
  const rows = asTensor(x, 'float64') as Tensor
  if (rows.shape.length !== 2 || (width !== undefined && rows.shape[1] !== width))
    throw new OmaiError('shape', `${WHO}: ${what} must be a matrix [n, ${width ?? 'd'}]`)
  return rows
}

function read(data: LearnData) {
  const x = matrix(data.x, undefined, 'the left features x')
  const y = matrix(requireTargets(data, WHO), undefined, 'the right features y')
  if (x.shape[0] !== y.shape[0]) throw new OmaiError('shape', `${WHO}: one right row for each left row`)
  if ((x.shape[0] ?? 0) < 2) throw new OmaiError('value', `${WHO}: needs at least two pairs`)
  return { x, y }
}

/** The share of rows of a square similarity matrix that rank their own column among the first k. */
const partnerRecall = (similarity: Value, k = 1): number =>
  hitRate(eye(similarity.shape[0] ?? 0), similarity as Tensor, { k }).estimate.value

/**
 * Two projection heads over the features of frozen towers, trained so that the codes of a pair lie together. `fit` takes
 * the left features in `x` and the right features in `y`, row for row; it returns `transform` (left codes),
 * `encodeRight`, `similarity`, `retrieve` and `recall`; `session` steps the training. Judge it on pairs it did not
 * train on, against a linear method on the same features (`cca`) and against chance, one over the number of rows.
 *
 * @param hyper - Changes to {@link DUAL_ENCODER_DEFAULTS}.
 * @returns The estimator.
 * @concept metric-learning
 * @index estimator Dual encoder over frozen towers: CLIP or SigLIP projection heads.
 * @example
 * ```ts
 * import { dualEncoder } from 'omai-engine/networks'
 * // Two sides that say the same thing in different coordinates.
 * const x = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]]
 * const y = [[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]]
 * const fitted = dualEncoder({ code: 4, steps: 200, learningRate: 0.05 }).fit({ x, y })
 * fitted.recall({ x, y }) // => 1
 * ```
 */
export function dualEncoder(hyper: Partial<DualEncoderHyper> = {}): DualEncoder {
  checkOptions('dualEncoder', hyper, {
    loss: 'any',
    code: 'number',
    hidden: 'any',
    activation: ['relu', 'tanh'],
    batchSize: 'number',
    steps: 'number',
    optimiser: 'any',
    learningRate: 'number',
  })
  const complete = (h: Partial<DualEncoderHyper>): DualEncoderHyper => {
    const all = { ...DUAL_ENCODER_DEFAULTS, ...h }
    return {
      ...all,
      loss: completeOption(dualLosses, all.loss),
      optimiser: completeOption(optimisers, all.optimiser),
    }
  }
  return observable<
    DualEncoderHyper,
    DualEncoderState,
    DualEncoderParams,
    DualEncoderVerbs,
    string,
    { readonly predicted: Tensor },
    DualEncoderFitChannels,
    DualEncoderPredictChannels
  >(
    {
      name: WHO,
      kind: 'transformer',
      defaults: DUAL_ENCODER_DEFAULTS,
      channels: { fit: DUAL_ENCODER_FIT, predict: DUAL_ENCODER_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          loss: dualLosses.space,
          code: int(1, 1024, { default: h.code, label: 'code width' }),
          activation: choice(['relu', 'tanh'], { default: h.activation, label: 'activation' }),
          batchSize: int(2, 4096, { default: h.batchSize, label: 'pairs per batch' }),
          steps: int(1, 100_000, { default: h.steps, label: 'steps' }),
          optimiser: optimisers.space,
          learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
        }),
      algorithm: (data, h, key) => {
        const { x, y } = read(data)
        const n = x.shape[0] ?? 0
        const leftNet = headOf([x.shape[1] ?? 0, ...h.hidden, h.code], h.activation, foldIn(key, 0))
        const rightNet = headOf([y.shape[1] ?? 0, ...h.hidden, h.code], h.activation, foldIn(key, 1))
        const method = dualLosses.make(h.loss)
        const tx: GradientTransformation = optimisers.make(h.optimiser)(h.learningRate)
        const sharpness = (logScale: Value): Value => exp(minimum(logScale, MAX_LOG_SCALE))
        const count = Math.min(n, 256)
        const shown = cast(floor(div(mul(arange(count), n), count)), 'int32') as Tensor
        const leftShown = take(x, shown, 0) as Tensor
        const rightShown = take(y, shown, 0) as Tensor
        const apart = sub(1, eye(count))
        const report = Object.keys(DUAL_ENCODER_FIT)
        return {
          name: 'dual-encoder',
          config: { loss: h.loss as Json, pairs: n },
          init: () => {
            const params = {
              left: leftNet.params,
              right: rightNet.params,
              logScale: tensor(method.logScale),
              bias: tensor(method.bias),
            }
            return { params, memory: tx.init(params), step: 0 }
          },
          step: (s, ctx) => {
            const order = permutation(foldIn(ctx.key, 2), n)
            const batch = sliceAxis(order, 0, 0, Math.min(h.batchSize, n)) as Tensor
            const left = take(x, batch, 0) as Tensor
            const right = take(y, batch, 0) as Tensor
            const lossOf = (p: DualEncoderState['params']): Value =>
              method.loss(
                unit(leftNet.apply(p.left, left)),
                unit(rightNet.apply(p.right, right)),
                sharpness(p.logScale),
                p.bias,
              )
            const { value, grad } = valueAndGrad(lossOf)(s.params)
            const u = tx.update(grad, s.memory, s.params)
            const params = applyUpdates(s.params, u.updates) as DualEncoderState['params']
            if (report.some((path) => ctx.wants(path))) {
              if (ctx.wants('dual/loss')) ctx.log('dual/loss', item(value as Tensor))
              if (ctx.wants('dual/scale')) ctx.log('dual/scale', item(sharpness(params.logScale) as Tensor))
              const zl = unit(leftNet.apply(params.left, leftShown)) as Tensor
              const zr = unit(rightNet.apply(params.right, rightShown)) as Tensor
              const cosines = matmul(zl, transpose(zr)) as Tensor
              if (ctx.wants('dual/recallForward')) ctx.log('dual/recallForward', partnerRecall(cosines))
              if (ctx.wants('dual/recallBackward')) ctx.log('dual/recallBackward', partnerRecall(transpose(cosines)))
              if (ctx.wants('dual/matched')) ctx.log('dual/matched', item(mean(sum(mul(zl, zr), 1)) as Tensor))
              if (ctx.wants('dual/unmatched')) {
                const others = item(sum(mul(cosines, apart)) as Tensor) / (count * (count - 1))
                ctx.log('dual/unmatched', others)
              }
              if (ctx.wants('dual/leftCodes')) ctx.log('dual/leftCodes', zl)
              if (ctx.wants('dual/rightCodes')) ctx.log('dual/rightCodes', zr)
            }
            return { params, memory: u.state, step: s.step + 1 }
          },
        }
      },
      maxSteps: (h) => h.steps,
      contract: () => ({
        'dual/loss': scalar({ description: 'pair loss of the batch', quantity: 'objective', direction: 'lower' }),
      }),
      params: (s, data, h) => {
        const { x, y } = read(data)
        return {
          left: stateToJson(s.params.left),
          right: stateToJson(s.params.right),
          leftWidths: [x.shape[1] ?? 0, ...h.hidden, h.code],
          rightWidths: [y.shape[1] ?? 0, ...h.hidden, h.code],
          activation: h.activation,
          scale: Math.exp(Math.min(item(s.params.logScale), MAX_LOG_SCALE)),
          bias: item(s.params.bias),
        }
      },
      chain: (p) => {
        const net = headOf(p.leftWidths, p.activation)
        const weights = stateFromJson(p.left) as Params
        return (x, step) => {
          const codes = step('query/code', () => {
            const rows = matrix(x, p.leftWidths[0], 'the left features')
            return unit(net.apply(weights, rows)) as Tensor<'float64'>
          })
          return { answers: { predicted: step('predicted', () => codes()) }, channels: { 'query/code': codes } }
        }
      },
      verbs: (p, _h, chain) => {
        const net = headOf(p.rightWidths, p.activation)
        const weights = stateFromJson(p.right) as Params
        const transform = (x: TensorLike): Tensor => chain(x).answers.predicted()
        const encodeRight = (y: TensorLike): Tensor =>
          unit(net.apply(weights, matrix(y, p.rightWidths[0], 'the right features'))) as Tensor
        const similarity = (x: TensorLike, y: TensorLike): Tensor =>
          matmul(transform(x), transpose(encodeRight(y))) as Tensor
        const recall = (data: LearnData, k = 1): number => {
          const cosines = similarity(data.x, requireTargets(data, WHO))
          if (cosines.shape[0] !== cosines.shape[1])
            throw new OmaiError('shape', `${WHO}: recall needs one right row for each left row`)
          return partnerRecall(cosines, k)
        }
        const width = p.leftWidths.at(-1) as number
        return {
          nFeaturesIn: p.leftWidths[0] as number,
          transform,
          predict: transform,
          featureNamesOut: () => range(width).map((i) => `code${i}`),
          encodeRight,
          similarity,
          retrieve: (x: TensorLike, gallery: TensorLike, k = 1): Tensor =>
            topk(similarity(x, gallery), k).indices as Tensor,
          recall,
          score: (data: LearnData): number => recall(data, 1),
        }
      },
      records: () => [],
    },
    complete(hyper),
  )
}
