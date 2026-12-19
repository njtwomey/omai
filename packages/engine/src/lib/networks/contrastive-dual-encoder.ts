/**
 * Two-tower contrastive training (CLIP, Radford et al. 2021; SigLIP, Zhai et al. 2023): one small network per view maps
 * its rows into a shared space, and the in-batch pairs are the positives of a symmetric contrastive loss whose temperature
 * is fixed or learned. A tower can be started from given parameters and frozen, as the locked image tower of locked-image
 * tuning is, or the anchor of ImageBind's binding of a new modality to a trained space; its embeddings of the training rows
 * are then computed once. What is recorded each step is what the figures of the modality gap and of binding show: the
 * retrieval of each row's partner, the alignment of the pairs and the gap between the two modalities' mean embeddings.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError } from '../base/index.ts'
import {
  type Chain,
  type ObservableEstimator,
  observable,
  type TransformerAnswers,
} from '../estimator/bases/observable.ts'
import { checkOptions } from '../estimator/options.ts'
import { matrixView } from '../estimator/validation.ts'
import { clipLoss, sigmoidContrastive } from '../losses/index.ts'
import { type Functional, functional, mlp, type Params as NetworkParams, ReLU, Tanh } from '../nn/index.ts'
import { applyUpdates, globalNorm, optimisers } from '../optim/index.ts'
import { foldIn, permutation } from '../random/index.ts'
import { choice, completeOption, dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  arange,
  argmax,
  cast,
  diagonal,
  div,
  equal,
  exp,
  fromStorage,
  item,
  matmul,
  maximum,
  mean,
  minimum,
  norm,
  primalOf,
  reshape,
  sliceAxis,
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
  type Algorithm,
  type ChannelTable,
  channelSchema,
  divergedIfNotFinite,
  onceChannel,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'

const WHO = 'contrastiveDualEncoder'

/** The parameters of one tower. */
export type TowerParams = NetworkParams

/** Which tower: the one embedding the rows of the first view (`a`) or of the second (`b`). */
export type Tower = 'a' | 'b'

/** Options of {@link contrastiveDualEncoderAlgorithm} and {@link contrastiveDualEncoder}. */
export interface ContrastiveDualEncoderOptions {
  /** The widths of the hidden layers of each tower (default `[16]`; none for linear heads over frozen features). */
  readonly hidden?: readonly number[]
  /** The activation between the layers of a tower (default `relu`). */
  readonly activation?: 'relu' | 'tanh'
  /** The width of the shared space (default 8). */
  readonly dim?: number
  /** `'softmax'` is CLIP's symmetric cross-entropy over the batch, `'sigmoid'` is SigLIP's loss over every pair (default `'softmax'`). */
  readonly loss?: 'softmax' | 'sigmoid'
  /** The temperature of the logits cos / tau: a number, or `'learned'` from 0.07 as CLIP does (default `'learned'`). */
  readonly temperature?: number | 'learned'
  /** The starting bias of the sigmoid loss, learnt with the rest (default -10, as SigLIP). */
  readonly bias?: number
  /** Hold one tower fixed: its parameters stay as they are started and its embeddings of the rows are computed once. */
  readonly freeze?: Tower
  /** Parameters to start a tower from, as a previous fit gives them (default: drawn from the key). */
  readonly start?: { readonly a?: TowerParams; readonly b?: TowerParams }
  /** Pairs in a minibatch (default 32, or all rows if fewer). */
  readonly batchSize?: number
  /** Minibatches (default 200). */
  readonly steps?: number
  /** An `optimisers` option (default Adam with torch's settings). */
  readonly optimiser?: SpaceValue
  /** The learning rate (default 0.01). */
  readonly learningRate?: number
}

/** Hyperparameters of {@link contrastiveDualEncoder}. */
export interface ContrastiveDualEncoderHyper {
  readonly hidden: readonly number[]
  readonly activation: 'relu' | 'tanh'
  readonly dim: number
  readonly loss: 'softmax' | 'sigmoid'
  readonly temperature: number | 'learned'
  readonly bias: number
  readonly freeze?: Tower
  readonly start?: { readonly a?: TowerParams; readonly b?: TowerParams }
  readonly batchSize: number
  readonly steps: number
  readonly optimiser: SpaceValue
  readonly learningRate: number
}

/**
 * The defaults of {@link contrastiveDualEncoder}: towers of one 16-unit hidden layer into 8 dimensions, CLIP's loss with a learned
 * temperature, 200 Adam steps at 0.01 on batches of 32.
 *
 * @example
 * ```ts
 * import { CONTRASTIVE_DUAL_ENCODER_DEFAULTS } from 'omai-engine/networks'
 * CONTRASTIVE_DUAL_ENCODER_DEFAULTS.dim // => 8
 * ```
 */
export const CONTRASTIVE_DUAL_ENCODER_DEFAULTS: ContrastiveDualEncoderHyper = {
  hidden: [16],
  activation: 'relu',
  dim: 8,
  loss: 'softmax',
  temperature: 'learned',
  bias: -10,
  batchSize: 32,
  steps: 200,
  optimiser: { kind: 'adam' },
  learningRate: 0.01,
}

const activations = { relu: ReLU, tanh: Tanh }

/** A tower: an MLP of the given widths with the chosen activation. */
const towerOf = (widths: readonly number[], activation: 'relu' | 'tanh'): Functional => {
  const Activation = activations[activation]
  return functional(mlp(widths, { activation: () => new Activation() }))
}

/** The options with their defaults, the optimiser's knobs filled in. */
function completeHyper(options: ContrastiveDualEncoderOptions): ContrastiveDualEncoderHyper {
  const h = { ...CONTRASTIVE_DUAL_ENCODER_DEFAULTS, ...options }
  return { ...h, optimiser: completeOption(optimisers, h.optimiser) }
}

/** CLIP clamps the logit scale at 100. */
const MAX_LOG_SCALE = Math.log(100)

function check(h: ContrastiveDualEncoderHyper): void {
  if (h.hidden.some((w) => !Number.isInteger(w) || w < 1))
    throw new OmaiError('value', `${WHO}: the hidden widths must be positive integers`)
  for (const [name, v] of [
    ['dim', h.dim],
    ['batchSize', h.batchSize],
  ] as const)
    if (!Number.isInteger(v) || v < 2) throw new OmaiError('value', `${WHO}: ${name} must be an integer of at least 2`)
  if (!Number.isInteger(h.steps) || h.steps < 0)
    throw new OmaiError('value', `${WHO}: steps must be a non-negative integer`)
  if (!(h.learningRate > 0)) throw new OmaiError('value', `${WHO}: learningRate must be positive`)
  if (h.temperature !== 'learned' && !(h.temperature > 0))
    throw new OmaiError('value', `${WHO}: the temperature must be positive or learned`)
  if (h.freeze !== undefined && h.freeze !== 'a' && h.freeze !== 'b')
    throw new OmaiError('value', `${WHO}: freeze must be a or b`)
  if (!(h.activation in activations)) throw new OmaiError('value', `${WHO}: the activation is relu or tanh`)
  if (!Number.isFinite(h.bias)) throw new OmaiError('value', `${WHO}: the bias must be a finite number`)
}

/** What is trained: the towers that are not frozen, the log logit scale if learned, the sigmoid loss's bias. */
interface Trainable {
  a?: TowerParams
  b?: TowerParams
  scale?: Value
  bias?: Value
}

/** The state of {@link contrastiveDualEncoderAlgorithm}. */
export interface ContrastiveDualEncoderState {
  readonly a: TowerParams
  readonly b: TowerParams
  /** The log of the logit scale 1 / tau. */
  readonly scale: Tensor
  /** The bias of the sigmoid loss. */
  readonly bias: Tensor
  readonly optimiser: unknown
  readonly order: Tensor<'int32'>
  readonly iteration: number
  readonly loss: number
  readonly gradNorm: number
  /** The temperature tau now. */
  readonly temperature: number
  /** The share of rows whose partner is the nearest of all, averaged over the two directions. */
  readonly retrieval: number
  /** The mean cosine between the two embeddings of a pair. */
  readonly alignment: number
  /** The distance between the mean embedding of the first view and of the second. */
  readonly gap: number
  /** The unit embeddings of every row, first view then second `[rows, dim]`. */
  readonly embeddingsA: Tensor
  readonly embeddingsB: Tensor
}

/** What {@link contrastiveDualEncoderAlgorithm} writes. */
export interface ContrastiveDualEncoderChannels {
  readonly loss: RealSteps
  readonly gradNorm: RealSteps
  readonly temperature: RealSteps
  readonly retrieval: RealSteps
  readonly alignment: RealSteps
  readonly gap: RealSteps
  readonly embeddingsA: TensorSteps<'float64'>
  readonly embeddingsB: TensorSteps<'float64'>
}

/**
 * The channels of {@link contrastiveDualEncoderAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { contrastiveDualEncoderChannels } from 'omai-engine/networks'
 * Object.keys(contrastiveDualEncoderChannels).length // => 8
 * ```
 */
export const contrastiveDualEncoderChannels: ChannelTable<ContrastiveDualEncoderChannels> = {
  loss: stepChannels.real('the contrastive loss on the minibatch', 'lower', 'objective'),
  gradNorm: stepChannels.real('the global norm of the gradient', 'lower', 'stationarity'),
  temperature: stepChannels.real('the temperature tau of the logits cos / tau'),
  retrieval: stepChannels.real(
    'the share of rows whose partner is the nearest in the other view, both directions',
    'higher',
  ),
  alignment: stepChannels.real('the mean cosine between the two embeddings of a pair', 'higher'),
  gap: stepChannels.real('the distance between the mean embeddings of the two views'),
  embeddingsA: stepChannels.float64('the unit embeddings of the rows of the first view', 'rows', 'dim'),
  embeddingsB: stepChannels.float64('the unit embeddings of the rows of the second view', 'rows', 'dim'),
}

const unit = (z: Value): Value => div(z, maximum(norm(z, 2, 1, true), 1e-12))

function rowsOf(x: TensorLike, who: string): Tensor<'float64'> {
  const m = matrixView(x, who)
  return fromStorage(m.data, [m.n, m.d], 'float64')
}

interface Setup {
  readonly h: ContrastiveDualEncoderHyper
  readonly nets: { readonly a: Functional; readonly b: Functional }
  readonly rows: { readonly a: Tensor<'float64'>; readonly b: Tensor<'float64'> }
}

function setup(
  data: { readonly a: TensorLike; readonly b: TensorLike },
  options: ContrastiveDualEncoderOptions,
): Setup {
  const h = completeHyper(options)
  check(h)
  const a = rowsOf(data.a, `${WHO} (first view)`)
  const b = rowsOf(data.b, `${WHO} (second view)`)
  if ((a.shape[0] ?? 0) !== (b.shape[0] ?? 0))
    throw new OmaiError('shape', `${WHO}: the two views must have the same number of rows`)
  if ((a.shape[0] ?? 0) < 2) throw new OmaiError('shape', `${WHO}: at least two pairs are needed`)
  return {
    h,
    nets: {
      a: towerOf([a.shape[1] ?? 1, ...h.hidden, h.dim], h.activation),
      b: towerOf([b.shape[1] ?? 1, ...h.hidden, h.dim], h.activation),
    },
    rows: { a, b },
  }
}

/** The retrieval, alignment and gap of the unit embeddings of the rows. */
function geometry(za: Value, zb: Value): { retrieval: number; alignment: number; gap: number } {
  const n = za.shape[0] ?? 0
  const sim = matmul(za, transpose(zb))
  const hit = (axis: number): number => item(mean(cast(equal(argmax(sim, axis), arange(n)), 'float64'))) as number
  return {
    retrieval: (hit(1) + hit(0)) / 2,
    alignment: item(mean(diagonal(sim))) as number,
    gap: item(norm(sub(mean(za, 0), mean(zb, 0)))) as number,
  }
}

/**
 * Two-tower contrastive training as a traced algorithm: Adam on minibatches of CLIP's or SigLIP's loss over the in-batch
 * pairs. A step records the loss, the gradient norm, the temperature, how often a row's partner is its nearest neighbour in
 * the other view, the mean cosine of the pairs, the gap between the two views' mean embeddings and every row's embedding.
 *
 * @param data - The two views of the same rows: `a` `[rows, inA]` and `b` `[rows, inB]`.
 * @param options - The towers, the loss, the temperature, a frozen tower and starting parameters, and the training.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for options out of range and `shape` for views with different rows or fewer than two.
 * @concept contrastive-learning
 * @index algorithm Train two towers contrastively on paired views, recording retrieval, alignment and the modality gap.
 * @example
 * ```ts
 * import { contrastiveDualEncoderAlgorithm } from 'omai-engine/networks'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const views = { a: [[0, 0], [1, 0], [0, 1], [1, 1]], b: [[1], [2], [3], [4]] }
 * const run = runAlgorithm(contrastiveDualEncoderAlgorithm(views, { steps: 3, hidden: [4], dim: 2 }), { maxSteps: 3 })
 * [run.status, run.state.embeddingsA.shape] // => ['completed', [4, 2]]
 * ```
 */
export function contrastiveDualEncoderAlgorithm(
  data: { readonly a: TensorLike; readonly b: TensorLike },
  options: ContrastiveDualEncoderOptions = {},
): Algorithm<ContrastiveDualEncoderState, keyof ContrastiveDualEncoderChannels> {
  const { h, nets, rows } = setup(data, options)
  const n = rows.a.shape[0] ?? 0
  const batch = Math.min(h.batchSize, n)
  const perPass = Math.ceil(n / batch)
  const learned = h.temperature === 'learned'
  const sigmoid = h.loss === 'sigmoid'
  const optimiser = optimisers.make(h.optimiser)(h.learningRate)
  const initialScale = Math.log(1 / (learned ? 0.07 : (h.temperature as number)))
  const initialBias = sigmoid ? h.bias : 0
  const fixed: { a?: Value; b?: Value } = {}

  /** The embeddings the frozen tower gives every row, once. */
  const frozen = (tower: Tower, params: TowerParams): Value => {
    fixed[tower] ??= nets[tower].apply(params, rows[tower])
    return fixed[tower] as Value
  }

  const objective = (p: Trainable, s: ContrastiveDualEncoderState, picked: Tensor<'int32'>): Value => {
    const za = p.a ? nets.a.apply(p.a, take(rows.a, picked, 0)) : take(frozen('a', s.a), picked, 0)
    const zb = p.b ? nets.b.apply(p.b, take(rows.b, picked, 0)) : take(frozen('b', s.b), picked, 0)
    const logitScale = exp(minimum(p.scale ?? s.scale, MAX_LOG_SCALE))
    return sigmoid
      ? sigmoidContrastive(za, zb, { logitScale, bias: p.bias ?? s.bias })
      : clipLoss(za, zb, { logitScale })
  }

  const everywhere = (s: { a: TowerParams; b: TowerParams }) => {
    const za = unit(nets.a.apply(s.a, rows.a)) as Tensor
    const zb = unit(nets.b.apply(s.b, rows.b)) as Tensor
    return { embeddingsA: za, embeddingsB: zb, ...geometry(za, zb) }
  }

  const trainable = (s: ContrastiveDualEncoderState): Trainable => ({
    ...(h.freeze === 'a' ? {} : { a: s.a }),
    ...(h.freeze === 'b' ? {} : { b: s.b }),
    ...(learned ? { scale: s.scale } : {}),
    ...(sigmoid ? { bias: s.bias } : {}),
  })

  return {
    name: 'dual-encoder',
    config: {
      hidden: [...h.hidden],
      activation: h.activation,
      dim: h.dim,
      loss: h.loss,
      temperature: h.temperature,
      ...(sigmoid ? { bias: h.bias } : {}),
      freeze: h.freeze ?? 'none',
      batchSize: batch,
      steps: h.steps,
      optimiser: h.optimiser as Json,
      learningRate: h.learningRate,
    },
    schema: channelSchema(contrastiveDualEncoderChannels),
    init: (key) => {
      const a = h.start?.a ?? nets.a.init(foldIn(key, 0))
      const b = h.start?.b ?? nets.b.init(foldIn(key, 1))
      const scale = tensor(initialScale) as Tensor
      const bias = tensor(initialBias) as Tensor
      const s = { a, b, scale, bias }
      return {
        ...s,
        optimiser: optimiser.init(trainable({ ...s, optimiser: null } as unknown as ContrastiveDualEncoderState)),
        order: permutation(foldIn(key, 2), n),
        iteration: 0,
        loss: Number.NaN,
        gradNorm: Number.NaN,
        temperature: Math.exp(-initialScale),
        ...everywhere(s),
      }
    },
    step: (state, ctx) => {
      const t = state.iteration
      const within = t % perPass
      const order = within === 0 && t > 0 ? permutation(ctx.key, n) : state.order
      const picked = sliceAxis(order, 0, within * batch, Math.min((within + 1) * batch, n)) as Tensor<'int32'>
      const params = trainable(state)
      let seen: Value | undefined
      const { grad } = valueAndGrad((p: Trainable) => {
        seen = objective(p, state, picked)
        return seen
      })(params)
      const move = optimiser.update(grad, state.optimiser as never, params)
      const next = applyUpdates(params, move.updates) as Trainable
      const a = next.a ?? state.a
      const b = next.b ?? state.b
      const scale = (next.scale ?? state.scale) as Tensor
      return {
        a,
        b,
        scale,
        bias: (next.bias ?? state.bias) as Tensor,
        optimiser: move.state,
        order,
        iteration: t + 1,
        loss: item(primalOf(seen as Value) as Tensor) as number,
        gradNorm: item(primalOf(globalNorm(grad)) as Tensor) as number,
        temperature: Math.exp(-Math.min(item(scale) as number, MAX_LOG_SCALE)),
        ...everywhere({ a, b }),
      }
    },
    done: (state) =>
      (state.iteration > 0 ? divergedIfNotFinite(state.loss) : undefined) ??
      (state.iteration >= h.steps ? 'completed' : undefined),
    reason: (state) => (state.iteration >= h.steps ? 'the steps are used up' : undefined),
    observe: (state) => ({
      metrics: {
        temperature: state.temperature,
        retrieval: state.retrieval,
        alignment: state.alignment,
        gap: state.gap,
        ...(state.iteration > 0 ? { loss: state.loss, gradNorm: state.gradNorm } : {}),
      },
      tensors: {
        embeddingsA: { role: 'output' as const, value: state.embeddingsA },
        embeddingsB: { role: 'output' as const, value: state.embeddingsB },
      },
    }),
  }
}

/** What a fitted {@link contrastiveDualEncoder} stores: the two towers' parameters (as the state serialises them), the scale and the sizes. */
export type ContrastiveDualEncoderParams = {
  readonly a: ReturnType<typeof stateToJson>
  readonly b: ReturnType<typeof stateToJson>
  readonly logScale: number
  readonly inputs: readonly [number, number]
}

/** The verbs of a fitted {@link contrastiveDualEncoder}. */
export interface ContrastiveDualEncoderVerbs {
  /** The unit embeddings of rows of one view `[rows, dim]`. */
  embed(x: TensorLike, tower: Tower): Tensor
  /** The same as `embed(x, 'a')`: what `transform` means for a model of two views. */
  transform(x: TensorLike): Tensor
  /** For each row of one view, the indices of the `k` nearest rows of `candidates` in the other view's space `[rows, k]`. */
  retrieve(x: TensorLike, tower: Tower, candidates: TensorLike, k?: number): Tensor
  /** The temperature of the logits now. */
  readonly temperature: number
  /** The parameters of one tower, to start another model from or to freeze. */
  tower(which: Tower): TowerParams
  /** The cosines between the first-view rows `x` and the second-view rows `y` `[rows of x, rows of y]`. */
  similarity(x: TensorLike, y: TensorLike): Tensor
  /** The share of the pairs `(x[i], y[i])` whose partner is among the `k` nearest of the second view (default 1). */
  recall(data: { readonly x: TensorLike; readonly y?: TensorLike }, k?: number): number
  /** The recall at 1 of the pairs. */
  score(data: { readonly x: TensorLike; readonly y?: TensorLike }): number
}

interface PredictChannels {
  readonly 'query/embedding': Tensor
}

type FitChannels = {
  readonly [K in keyof ContrastiveDualEncoderChannels as `solver/${K}`]: ContrastiveDualEncoderChannels[K]
}

const FIT: ChannelTable<FitChannels> = {
  'solver/loss': contrastiveDualEncoderChannels.loss,
  'solver/gradNorm': contrastiveDualEncoderChannels.gradNorm,
  'solver/temperature': contrastiveDualEncoderChannels.temperature,
  'solver/retrieval': contrastiveDualEncoderChannels.retrieval,
  'solver/alignment': contrastiveDualEncoderChannels.alignment,
  'solver/gap': contrastiveDualEncoderChannels.gap,
  'solver/embeddingsA': contrastiveDualEncoderChannels.embeddingsA,
  'solver/embeddingsB': contrastiveDualEncoderChannels.embeddingsB,
}

const PREDICT: ChannelTable<PredictChannels> = {
  'query/embedding': onceChannel(
    'the unit embedding of each query row in the first view',
    valueTypes.float64(['queries', 'dim']),
  ),
}

/**
 * A two-tower contrastive encoder on the iterative base. `fit` takes the first view as `x` and the second as `y` (rows that
 * belong together share an index); `transform` embeds a first-view row, and `embed(x, tower)` either view, into the shared
 * space, where `retrieve` finds a row's nearest partners in the other view. A tower can be started from the parameters of
 * another fit (`start`) and held fixed (`freeze`), so that locked-image tuning, and the binding of a new modality to a trained
 * space, are one fit each. A fit records the loss, the retrieval of each row's partner, the alignment of the pairs, the gap
 * between the two views' mean embeddings and the embeddings themselves.
 *
 * @param hyper - Changes to the defaults (one 16-unit hidden layer into 8 dimensions, CLIP's loss, learned temperature).
 * @returns The estimator.
 * @concept contrastive-learning
 * @index estimator Two-tower contrastive encoder (CLIP, SigLIP) with frozen or pretrained towers.
 * @example
 * ```ts
 * import { contrastiveDualEncoder } from 'omai-engine/networks'
 * import { key } from 'omai-engine/random'
 * const views = { x: [[0, 0], [1, 0], [0, 1], [1, 1]], y: [[1], [2], [3], [4]] }
 * const fitted = contrastiveDualEncoder({ steps: 3, hidden: [4], dim: 2 }).fit(views, { key: key(0) })
 * fitted.embed(views.x, 'a').shape // => [4, 2]
 * fitted.retrieve(views.x, 'a', views.y, 2).shape // => [4, 2]
 * ```
 */
export function contrastiveDualEncoder(
  hyper: ContrastiveDualEncoderOptions = {},
): ObservableEstimator<
  ContrastiveDualEncoderHyper,
  ContrastiveDualEncoderState,
  ContrastiveDualEncoderParams,
  ContrastiveDualEncoderVerbs,
  never,
  TransformerAnswers,
  FitChannels,
  PredictChannels
> {
  checkOptions('networks/dual-encoder', hyper, {
    hidden: 'any',
    activation: ['relu', 'tanh'],
    dim: 'number',
    loss: ['sigmoid', 'softmax'],
    temperature: 'any',
    bias: 'number',
    freeze: ['a', 'b'],
    start: 'any',
    batchSize: 'number',
    steps: 'number',
    optimiser: 'any',
    learningRate: 'number',
  })
  const given = completeHyper(hyper)
  check(given)
  return observable<
    ContrastiveDualEncoderHyper,
    ContrastiveDualEncoderState,
    ContrastiveDualEncoderParams,
    ContrastiveDualEncoderVerbs,
    never,
    TransformerAnswers,
    FitChannels,
    PredictChannels
  >(
    {
      name: 'networks/dual-encoder',
      kind: 'transformer',
      defaults: given,
      hyperSpace: (c) =>
        dict({
          dim: int(2, 64, { default: c.dim, log: true, label: 'shared dimension' }),
          activation: choice(['relu', 'tanh'], { default: c.activation, label: 'activation' }),
          loss: choice(['softmax', 'sigmoid'], { default: c.loss, label: 'loss' }),
          batchSize: int(2, 4096, { default: c.batchSize, label: 'pairs per batch' }),
          steps: int(1, 5000, { default: c.steps, label: 'steps' }),
          optimiser: optimisers.space,
          learningRate: real(1e-4, 0.1, { default: c.learningRate, log: true, label: 'learning rate' }),
        }),
      algorithm: (data, c) => contrastiveDualEncoderAlgorithm({ a: data.x, b: data.y ?? [] }, c),
      maxSteps: (c) => c.steps + 1,
      params: (s, data): ContrastiveDualEncoderParams => ({
        a: stateToJson(s.a),
        b: stateToJson(s.b),
        logScale: item(s.scale) as number,
        inputs: [rowsOf(data.x, WHO).shape[1] ?? 1, rowsOf(data.y ?? [], WHO).shape[1] ?? 1],
      }),
      channels: { fit: FIT, predict: PREDICT },
      chain: (p, c) => {
        const nets = {
          a: towerOf([p.inputs[0], ...c.hidden, c.dim], c.activation),
          b: towerOf([p.inputs[1], ...c.hidden, c.dim], c.activation),
        }
        const params = { a: stateFromJson(p.a) as TowerParams, b: stateFromJson(p.b) as TowerParams }
        const chain: Chain<TransformerAnswers, PredictChannels> = (x, step) => {
          const z = step('transformed', () => unit(nets.a.apply(params.a, rowsOf(x, WHO))) as Tensor)
          return { answers: { transformed: z }, channels: { 'query/embedding': z } }
        }
        return chain
      },
      verbs: (p, c, chain) => {
        const nets = {
          a: towerOf([p.inputs[0], ...c.hidden, c.dim], c.activation),
          b: towerOf([p.inputs[1], ...c.hidden, c.dim], c.activation),
        }
        const params = { a: stateFromJson(p.a) as TowerParams, b: stateFromJson(p.b) as TowerParams }
        const embed = (x: TensorLike, tower: Tower): Tensor => {
          if (tower !== 'a' && tower !== 'b') throw new OmaiError('value', `${WHO}: the tower is a or b`)
          return unit(nets[tower].apply(params[tower], rowsOf(x, WHO))) as Tensor
        }
        const similarity = (x: TensorLike, y: TensorLike): Tensor =>
          matmul(embed(x, 'a'), transpose(embed(y, 'b'))) as Tensor
        const recall = (data: { readonly x: TensorLike; readonly y?: TensorLike }, k = 1): number => {
          if (data.y === undefined) throw new OmaiError('value', `${WHO}: recall needs the second view as y`)
          const sim = similarity(data.x, data.y)
          const n = sim.shape[0] ?? 0
          if (n !== sim.shape[1])
            throw new OmaiError('shape', `${WHO}: recall needs one second-view row for each first-view row`)
          const nearest = topk(sim, Math.min(k, n), -1).indices as Tensor
          const hit = equal(nearest, reshape(arange(n), [n, 1]))
          return (item(sum(cast(hit, 'float64'))) as number) / n
        }
        return {
          embed,
          similarity,
          recall,
          score: (data) => recall(data, 1),
          transform: (x) => chain(x).answers.transformed(),
          retrieve: (x, tower, candidates, k = 1) => {
            const other: Tower = tower === 'a' ? 'b' : 'a'
            const sim = matmul(embed(x, tower), transpose(embed(candidates, other)))
            return topk(sim, k, -1).indices as Tensor
          },
          temperature: Math.exp(-Math.min(p.logScale, MAX_LOG_SCALE)),
          tower: (which) => params[which],
        }
      },
    },
    given,
  )
}
