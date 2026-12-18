/**
 * Transcoders (Dunefsky et al. 2024): a sparse autoencoder whose target differs from its input. A transcoder reads the
 * input of a feed-forward block and reconstructs the block's output through a wide, sparse code, so the dictionary
 * explains what the block computes rather than only what it holds, and each feature's effect on later layers can be
 * read from its decoder direction. Training is an `Algorithm` (one Adam step on a batch per step) with the L1, top-k and
 * JumpReLU codes of the autoencoders; the cross-layer variant (Ameisen et al. 2025) lets the features read at one layer
 * write to the outputs of every later layer through separate decoders. `collectMlpActivations` gathers the inputs and
 * outputs of one block's feed-forward layer from a corpus.
 */
import { valueAndGrad } from '../autodiff/index.ts'
import type { Json } from '../base/index.ts'
import { OmaiError } from '../base/index.ts'
import { matrixView } from '../learn/validation.ts'
import { adam, applyUpdates, globalNorm, type LearningRate } from '../optim/index.ts'
import { foldIn, type Key, normal, permutation } from '../random/index.ts'
import {
  add,
  asTensor,
  cast,
  concat,
  div,
  full,
  greater,
  item,
  less,
  matmul,
  mean,
  mul,
  primalOf,
  relu,
  reshape,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  type CountSteps,
  channels,
  defineContract,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  tensor as tensorSource,
  withContract,
} from '../trace/index.ts'
import { jumpRelu, type SparseMode, topkMask, unitRows } from './_sparse-code.ts'
import type { ResidualModel, TokenRows } from './residual.ts'

/** The parameters of a transcoder: an encoder `[d_in, h]` with bias `[h]`, a decoder `[h, d_out]` with bias `[d_out]`, and for JumpReLU the log of each feature's threshold `[h]`. */
export interface TranscoderParams {
  readonly encoder: Value
  readonly encoderBias: Value
  readonly decoder: Value
  readonly decoderBias: Value
  readonly logThreshold?: Value
}

/** How a transcoder's code is formed from its pre-activations. */
export interface TranscoderCode {
  /** `l1` and `jumprelu` keep the positive (or above-threshold) pre-activations; `topk` the `k` largest. Default `jumprelu` when the parameters have thresholds, else `l1`. */
  readonly sparsity?: SparseMode
  /** The number of active features kept by `topk` (default 2). */
  readonly k?: number
}

/** Options of {@link transcoderAlgorithm}. */
export interface TranscoderOptions extends TranscoderCode {
  /** The dictionary size (the hidden width). */
  readonly features: number
  /** The L1 weight on the code (default 0.05; used by `l1`). */
  readonly l1Coefficient?: number
  /** The L0 weight of JumpReLU (default 0.02), applied to the count of active features. */
  readonly l0Coefficient?: number
  /** The width of the straight-through window around each JumpReLU threshold (default 0.1). */
  readonly bandwidth?: number
  /** The initial JumpReLU threshold of every feature (default 0.05). */
  readonly initialThreshold?: number
  /** Adam's learning rate (default 0.01). */
  readonly learningRate?: LearningRate
  /** Rows per step (default all of them). */
  readonly batchSize?: number
  /** The number of steps before the algorithm reports completion (default 500). */
  readonly steps?: number
}

/** The state of {@link transcoderAlgorithm}. */
export interface TranscoderState {
  readonly params: TranscoderParams
  readonly optimiser: unknown
  readonly step: number
  /** The objective on the last batch. */
  readonly loss: number
  /** The mean squared error per row between the block's output and the transcoder's, over all the data. */
  readonly reconstruction: number
  /** The mean number of active features per row. */
  readonly l0: number
  /** The features that fire on no row. */
  readonly dead: number
}

/** The paths of {@link transcoderAlgorithm}. */
export type TranscoderPath =
  | 'transcoder/gradNorm'
  | 'transcoder/loss'
  | 'transcoder/reconstruction'
  | 'transcoder/l0'
  | 'transcoder/dead'
  | 'transcoder/dictionary'

/** What {@link transcoderAlgorithm} writes. */
export interface TranscoderChannels {
  readonly loss: RealSteps
  readonly reconstruction: RealSteps
  readonly l0: RealSteps
  readonly dead: CountSteps
  readonly 'transcoder/loss': RealSteps
  readonly 'transcoder/gradNorm': RealSteps
  readonly 'transcoder/reconstruction': RealSteps
  readonly 'transcoder/l0': RealSteps
  readonly 'transcoder/dead': CountSteps
  readonly dictionary: TensorSteps<'float64'>
  readonly 'transcoder/dictionary': TensorSteps<'float64'>
}

/**
 * The channels of {@link transcoderAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { transcoderChannels } from 'omai-engine/explain'
 * Object.keys(transcoderChannels).length // => 11
 * ```
 */
export const transcoderChannels: ChannelTable<TranscoderChannels> = {
  loss: stepChannels.real('the objective on the batch', 'lower'),
  reconstruction: stepChannels.real('the mean squared reconstruction error', 'lower'),
  l0: stepChannels.real('the mean number of active features per row'),
  dead: stepChannels.integer('the number of features that fire on no row'),
  'transcoder/loss': stepChannels.real('the objective on the batch: reconstruction plus the sparsity penalty', 'lower'),
  'transcoder/gradNorm': stepChannels.real('the L2 norm of the gradient of the objective', 'lower'),
  'transcoder/reconstruction': stepChannels.real(
    'the mean squared error between the target and the transcoder output over the data',
    'lower',
  ),
  'transcoder/l0': stepChannels.real('the mean number of active features per row', 'lower'),
  'transcoder/dead': stepChannels.integer('the number of features that fire on no row', 'lower'),
  dictionary: stepChannels.float64('the decoder directions, one per row', 'features', 'dim'),
  'transcoder/dictionary': stepChannels.float64('the decoder directions, one per row', 'features', 'dim'),
}

/** What {@link crossLayerTranscoderAlgorithm} writes. */
export interface CrossLayerTranscoderChannels {
  readonly loss: RealSteps
  readonly reconstruction: RealSteps
  readonly l0: RealSteps
  readonly dead: CountSteps
  readonly 'crosslayer/loss': RealSteps
  readonly 'crosslayer/gradNorm': RealSteps
  readonly 'crosslayer/reconstruction': RealSteps
  readonly 'crosslayer/l0': RealSteps
  readonly 'crosslayer/dead': RealSteps
}

/**
 * The channels of {@link crossLayerTranscoderAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { crossLayerTranscoderChannels } from 'omai-engine/explain'
 * Object.keys(crossLayerTranscoderChannels).length // => 9
 * ```
 */
export const crossLayerTranscoderChannels: ChannelTable<CrossLayerTranscoderChannels> = {
  loss: stepChannels.real('the objective on the batch', 'lower'),
  reconstruction: stepChannels.real('the mean squared reconstruction error', 'lower'),
  l0: stepChannels.real('the mean number of active features per row'),
  dead: stepChannels.integer('the number of features that fire on no row'),
  'crosslayer/loss': stepChannels.real(
    'the objective on the batch: reconstruction of every layer plus the sparsity penalty',
    'lower',
  ),
  'crosslayer/gradNorm': stepChannels.real('the L2 norm of the gradient of the objective', 'lower'),
  'crosslayer/reconstruction': stepChannels.real(
    'the mean over layers of the squared error of each layer output',
    'lower',
  ),
  'crosslayer/l0': stepChannels.real('the mean over layers of the active features per row', 'lower'),
  'crosslayer/dead': stepChannels.real('the features that fire on no row, over all layers', 'lower'),
}

/** The metrics both transcoders record of their state. */
const transcoderMetrics = {
  loss: { description: transcoderChannels.loss.description, direction: 'lower', quantity: 'objective' },
  reconstruction: { description: transcoderChannels.reconstruction.description, direction: 'lower' },
  l0: { description: transcoderChannels.l0.description },
  dead: { description: transcoderChannels.dead.description },
} as const

/** What a transcoder run logs. */
export const transcoderContract: Contract<TranscoderState, TranscoderPath> = defineContract({
  'transcoder/loss': scalar({
    description: transcoderChannels['transcoder/loss'].description,
    direction: 'lower',
    quantity: 'objective',
  }),
  'transcoder/gradNorm': scalar({
    description: transcoderChannels['transcoder/gradNorm'].description,
    direction: 'lower',
    quantity: 'stationarity',
  }),
  'transcoder/reconstruction': scalar({
    description: transcoderChannels['transcoder/reconstruction'].description,
    direction: 'lower',
  }),
  'transcoder/l0': scalar({ description: transcoderChannels['transcoder/l0'].description, direction: 'lower' }),
  'transcoder/dead': scalar({ description: transcoderChannels['transcoder/dead'].description, direction: 'lower' }),
  'transcoder/dictionary': tensorSource({
    role: 'param',
    shape: ['features', 'dim'],
    description: transcoderChannels['transcoder/dictionary'].description,
  }),
})

/** The code of pre-activations under a sparsity mode, and what the L0 penalty reads (JumpReLU only). */
function sparseCode(
  pre: Value,
  logThreshold: Value | undefined,
  mode: SparseMode,
  k: number,
  bandwidth: number,
): { readonly code: Value; readonly active: Value | undefined } {
  if (mode === 'jumprelu') {
    if (logThreshold === undefined)
      throw new OmaiError('value', 'transcoder: a JumpReLU code needs thresholds (logThreshold)')
    const j = jumpRelu(pre, logThreshold, bandwidth)
    return { code: j.code, active: j.active }
  }
  return { code: mode === 'topk' ? mul(relu(pre), topkMask(pre, k)) : relu(pre), active: undefined }
}

const modeOf = (p: { readonly logThreshold?: Value | readonly Value[] }, code: TranscoderCode): SparseMode =>
  code.sparsity ?? (p.logThreshold === undefined ? 'l1' : 'jumprelu')

function encodeValue(
  p: TranscoderParams,
  x: Value,
  code: TranscoderCode,
  bandwidth = 0.1,
): { code: Value; active: Value | undefined } {
  const pre = add(matmul(x, p.encoder), p.encoderBias)
  return sparseCode(pre, p.logThreshold, modeOf(p, code), code.k ?? 2, bandwidth)
}

/**
 * The sparse code of a block's inputs under a trained transcoder.
 *
 * @param params - The parameters ({@link TranscoderState.params}).
 * @param x - Block inputs `[n, d_in]`.
 * @param code - The sparsity mode (and `k`) it was trained with.
 * @returns The codes `[n, features]`.
 * @index function Sparse code of a block's inputs under a transcoder.
 * @example
 * ```ts
 * import { transcoderEncode } from 'omai-engine/explain'
 * import { tensor } from 'omai-engine/tensor'
 * const p = { encoder: tensor([[1, 0], [0, 1]]), encoderBias: tensor([0, 0]), decoder: tensor([[1, 1], [1, -1]]), decoderBias: tensor([0, 0]) }
 * transcoderEncode(p, [[2, -1]]).shape // => [1, 2]
 * ```
 */
export function transcoderEncode(params: TranscoderParams, x: TensorLike, code: TranscoderCode = {}): Tensor {
  return primalOf(encodeValue(params, asTensor(x), code).code) as Tensor
}

/**
 * The block output a transcoder predicts from a code.
 *
 * @param params - The parameters.
 * @param codes - Codes `[n, features]`.
 * @returns The predicted outputs `[n, d_out]`.
 * @index function Block output a transcoder predicts from its code.
 * @example
 * ```ts
 * import { transcoderDecode } from 'omai-engine/explain'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * const p = { encoder: tensor([[1, 0], [0, 1]]), encoderBias: tensor([0, 0]), decoder: tensor([[1, 1], [1, -1]]), decoderBias: tensor([0.5, 0]) }
 * toFlat(transcoderDecode(p, [[2, 1]])) // => [3.5, 1]
 * ```
 */
export function transcoderDecode(params: TranscoderParams, codes: TensorLike): Tensor {
  return primalOf(add(matmul(asTensor(codes), params.decoder), params.decoderBias)) as Tensor
}

/** The measures of a transcoder on data. */
function measure(
  p: TranscoderParams,
  x: Value,
  y: Value,
  code: TranscoderCode,
  bandwidth: number,
): { reconstruction: number; l0: number; dead: number } {
  const f = primalOf(encodeValue(p, x, code, bandwidth).code)
  const yhat = add(matmul(f, p.decoder), p.decoderBias)
  const firing = cast(greater(f, 0), 'float64')
  return {
    reconstruction: toFlat(primalOf(mean(sum(square(sub(y, yhat)), -1))))[0] as number,
    l0: toFlat(primalOf(mean(sum(firing, -1))))[0] as number,
    dead: toFlat(primalOf(sum(cast(greater(0.5, sum(firing, 0)), 'float64'))))[0] as number,
  }
}

/**
 * Train a transcoder as an algorithm: it reads `inputs` (a block's feed-forward inputs) and reconstructs `outputs` (the
 * block's outputs) through a sparse code. Each step is one Adam step on a batch of `mean ||y - (W_dec f(x) + b_dec)||^2`
 * plus the penalty (`l1`: `lambda mean ||f||_1`; `jumprelu`: `lambda0 mean ||f||_0` with straight-through thresholds;
 * `topk`: none), the decoder's rows are renormalised to unit length after every update, and the run logs the loss, the
 * reconstruction error and the active and dead feature counts over the whole data. With equal inputs and outputs it is
 * a sparse autoencoder without the decoder-bias centring.
 *
 * @param inputs - The block's inputs `[n, d_in]`.
 * @param outputs - The block's outputs `[n, d_out]`.
 * @param options - Dictionary size, sparsity mode and weights, optimiser and batching.
 * @returns The algorithm (its key seeds the dictionary and the batches).
 * @throws OmaiError with code `shape` when inputs and outputs have different numbers of rows, `value` for a non-positive dictionary.
 * @concept sparse-autoencoders
 * @index algorithm Transcoder: sparse code from a block's input to its output (L1, top-k, JumpReLU).
 * @reference Dunefsky, Chlenski and Nanda (2024), Transcoders find interpretable LLM feature circuits.
 * @example
 * ```ts
 * import { transcoderAlgorithm } from 'omai-engine/explain'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // The block doubles one of two directions and triples the other: four features are plenty.
 * const x = Array.from({ length: 40 }, (_, i) => (i % 2 === 0 ? [1, 0] : [0, 1]))
 * const y = x.map(([a, b]) => [2 * (a ?? 0), 3 * (b ?? 0)])
 * const r = runAlgorithm(transcoderAlgorithm(x, y, { features: 4, steps: 200, sparsity: 'topk', k: 1 }), { maxSteps: 200 })
 * r.state.reconstruction < 0.5 // => true
 * ```
 */
export function transcoderAlgorithm(
  inputs: TensorLike,
  outputs: TensorLike,
  options: TranscoderOptions,
): Algorithm<TranscoderState, TranscoderPath> {
  const inView = matrixView(inputs, 'transcoderAlgorithm')
  const outView = matrixView(outputs, 'transcoderAlgorithm')
  if (inView.n !== outView.n)
    throw new OmaiError('shape', 'transcoderAlgorithm: inputs and outputs must have the same rows')
  const { n } = inView
  const dIn = inView.d
  const dOut = outView.d
  const h = options.features
  if (!Number.isInteger(h) || h < 1)
    throw new OmaiError('value', 'transcoderAlgorithm: features must be a positive integer')
  const mode: SparseMode = options.sparsity ?? 'l1'
  const code: TranscoderCode = { sparsity: mode, k: options.k ?? 2 }
  const lambda = options.l1Coefficient ?? 0.05
  const lambda0 = options.l0Coefficient ?? 0.02
  const bandwidth = options.bandwidth ?? 0.1
  const steps = options.steps ?? 500
  const batch = Math.min(options.batchSize ?? n, n)
  const x = asTensor(inputs)
  const y = asTensor(outputs)
  const optimiser = adam({ learningRate: options.learningRate ?? 0.01 })
  const objective = (p: TranscoderParams, xs: Value, ys: Value): Value => {
    const { code: f, active } = encodeValue(p, xs, code, bandwidth)
    const rec = mean(sum(square(sub(ys, add(matmul(f, p.decoder), p.decoderBias))), -1))
    if (mode === 'l1') return add(rec, mul(mean(sum(f, -1)), lambda))
    if (mode === 'jumprelu' && active !== undefined) return add(rec, mul(mean(sum(active, -1)), lambda0))
    return rec
  }
  return {
    name: 'transcoder',
    config: {
      features: h,
      sparsity: mode,
      l1Coefficient: lambda,
      l0Coefficient: lambda0,
      k: code.k,
      batch,
      steps,
    } as Json,
    init: (key: Key) => {
      const params: TranscoderParams = {
        encoder: mul(normal(foldIn(key, 1), [dIn, h]), 1 / Math.sqrt(dIn)),
        encoderBias: zeros([h]),
        decoder: unitRows(normal(foldIn(key, 0), [h, dOut])),
        decoderBias: mean(y, 0),
        ...(mode === 'jumprelu' ? { logThreshold: full([h], Math.log(options.initialThreshold ?? 0.05)) } : {}),
      }
      return {
        params,
        optimiser: optimiser.init(params),
        step: 0,
        loss: Number.NaN,
        ...measure(params, x, y, code, bandwidth),
      }
    },
    step: (s, ctx) => {
      const rows = batch === n ? undefined : sliceAxis(permutation(ctx.key, n), 0, 0, batch)
      const xs = rows === undefined ? x : take(x, rows, 0)
      const ys = rows === undefined ? y : take(y, rows, 0)
      const { value, grad } = valueAndGrad<TranscoderParams>((p) => objective(p, xs, ys))(s.params)
      if (ctx.wants('transcoder/gradNorm')) ctx.log('transcoder/gradNorm', item(globalNorm(grad)))
      const { updates, state } = optimiser.update(grad, s.optimiser as unknown[], s.params)
      const moved = applyUpdates(s.params, updates) as TranscoderParams
      const params: TranscoderParams = { ...moved, decoder: unitRows(primalOf(moved.decoder)) }
      const stats = measure(params, x, y, code, bandwidth)
      const loss = toFlat(asTensor(value))[0] as number
      ctx.log('transcoder/loss', loss)
      ctx.log('transcoder/reconstruction', stats.reconstruction)
      ctx.log('transcoder/l0', stats.l0)
      ctx.log('transcoder/dead', stats.dead)
      if (ctx.wants('transcoder/dictionary')) ctx.log('transcoder/dictionary', asTensor(params.decoder) as Tensor)
      return { params, optimiser: state, step: s.step + 1, loss, ...stats }
    },
    done: (s) =>
      (s.step > 0 ? divergedIfNotFinite(s.loss, s.reconstruction) : undefined) ??
      (s.step >= steps ? 'completed' : undefined),
    reason: (_s, _t, status) =>
      status === 'diverged' ? 'the loss is not finite' : 'every training step has been taken',
    schema: withContract(
      channels({
        metrics: transcoderMetrics,
        tensors: {
          dictionary: {
            role: 'param',
            shape: ['features', 'dim'],
            description: transcoderChannels.dictionary.description,
          },
        },
      }),
      transcoderContract,
    ),
    observe: (s): ObservationOf<TranscoderChannels> => ({
      metrics: { loss: s.loss, reconstruction: s.reconstruction, l0: s.l0, dead: s.dead },
      tensors: { dictionary: { role: 'param', value: s.params.decoder } },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as TranscoderState,
  }
}

/**
 * The inputs and outputs of one block's feed-forward layer over a corpus, one row per token, ready for
 * {@link transcoderAlgorithm}. The input is the normalised stream the block reads (site `layer<i>.mlpin`), the output
 * what it writes (`layer<i>.mlp`).
 *
 * @param model - A model opened with `residualModel`.
 * @param corpus - Token rows (they may differ in length).
 * @param layer - The block.
 * @returns `inputs` `[n, D]` and `outputs` `[n, D]`, `n` the total number of tokens.
 * @throws OmaiError with code `value` for a block the model does not have or an empty corpus.
 * @concept sparse-autoencoders
 * @index function Feed-forward layer inputs and outputs over a corpus.
 * @example
 * ```ts
 * import { collectMlpActivations, residualModel } from 'omai-engine/explain'
 * import { blocks } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * const m = residualModel(new blocks.TransformerLM(7, 8, 2, 2, { key: key(0) }))
 * collectMlpActivations(m, [[1, 2, 3], [4, 5]], 1).inputs.shape // => [5, 8]
 * ```
 */
export function collectMlpActivations(
  model: ResidualModel,
  corpus: TokenRows,
  layer: number,
): { readonly inputs: Tensor; readonly outputs: Tensor } {
  if (!Number.isInteger(layer) || layer < 0 || layer >= model.numLayers)
    throw new OmaiError(
      'value',
      `collectMlpActivations: layer ${layer} is not one of the model's ${model.numLayers} blocks`,
    )
  if (corpus.length === 0) throw new OmaiError('value', 'collectMlpActivations: the corpus is empty')
  if (!model.sites.includes(`layer${layer}.mlp`))
    throw new OmaiError('value', `collectMlpActivations: block ${layer} has no feed-forward`)
  const runs = corpus.map((tokens) => model.run([tokens]))
  const gather = (site: string): Tensor => {
    const rows = runs.map((r) => {
      const v = r.sites.get(site) as Value
      return reshape(v, [v.shape[1] ?? 1, v.shape[2] ?? 1])
    })
    return asTensor(concat(rows, 0)) as Tensor
  }
  return { inputs: gather(`layer${layer}.mlpin`), outputs: gather(`layer${layer}.mlp`) }
}

/** The parameters of a cross-layer transcoder over `L` layers. */
export interface CrossLayerTranscoderParams {
  /** The encoder of each layer `[d_l, h]`. */
  readonly encoders: readonly Value[]
  readonly encoderBiases: readonly Value[]
  /** `decoders[l][k]` `[h, d_(l+k)]` carries layer `l`'s features to the output of layer `l + k`. */
  readonly decoders: readonly (readonly Value[])[]
  /** The output bias of each layer `[d_l]`. */
  readonly decoderBiases: readonly Value[]
  /** For JumpReLU, the log thresholds of each layer's features `[h]`. */
  readonly logThresholds?: readonly Value[]
}

/** The state of {@link crossLayerTranscoderAlgorithm}. */
export interface CrossLayerTranscoderState {
  readonly params: CrossLayerTranscoderParams
  readonly optimiser: unknown
  readonly step: number
  readonly loss: number
  /** The mean over layers of the mean squared error per row of each layer's output. */
  readonly reconstruction: number
  /** The mean over layers of the mean number of active features per row. */
  readonly l0: number
  /** The features, over all layers, that fire on no row. */
  readonly dead: number
}

/** The paths of {@link crossLayerTranscoderAlgorithm}. */
export type CrossLayerTranscoderPath =
  | 'crosslayer/gradNorm'
  | 'crosslayer/loss'
  | 'crosslayer/reconstruction'
  | 'crosslayer/l0'
  | 'crosslayer/dead'

/** What a cross-layer transcoder run logs. */
export const crossLayerTranscoderContract: Contract<CrossLayerTranscoderState, CrossLayerTranscoderPath> =
  defineContract({
    'crosslayer/loss': scalar({
      description: crossLayerTranscoderChannels['crosslayer/loss'].description,
      direction: 'lower',
      quantity: 'objective',
    }),
    'crosslayer/gradNorm': scalar({
      description: crossLayerTranscoderChannels['crosslayer/gradNorm'].description,
      direction: 'lower',
      quantity: 'stationarity',
    }),
    'crosslayer/reconstruction': scalar({
      description: crossLayerTranscoderChannels['crosslayer/reconstruction'].description,
      direction: 'lower',
    }),
    'crosslayer/l0': scalar({
      description: crossLayerTranscoderChannels['crosslayer/l0'].description,
      direction: 'lower',
    }),
    'crosslayer/dead': scalar({
      description: crossLayerTranscoderChannels['crosslayer/dead'].description,
      direction: 'lower',
    }),
  })

function crossCodes(
  p: CrossLayerTranscoderParams,
  xs: readonly Value[],
  mode: SparseMode,
  k: number,
  bandwidth: number,
): { code: Value; active: Value | undefined }[] {
  return xs.map((x, l) =>
    sparseCode(
      add(matmul(x, p.encoders[l] as Value), p.encoderBiases[l] as Value),
      p.logThresholds?.[l],
      mode,
      k,
      bandwidth,
    ),
  )
}

/** The outputs of every layer from the codes: the bias plus every earlier-or-equal layer's code through its decoder. */
function crossOutputs(p: CrossLayerTranscoderParams, codes: readonly Value[]): Value[] {
  return codes.map((_, m) => {
    let out: Value = p.decoderBiases[m] as Value
    for (let l = 0; l <= m; l++)
      out = add(out, matmul(codes[l] as Value, (p.decoders[l] as readonly Value[])[m - l] as Value))
    return out
  })
}

/** Each layer's decoders scaled so that a feature's rows, taken over every layer it writes to, have unit length together. */
function jointUnitRows(decoders: readonly (readonly Value[])[]): Value[][] {
  return decoders.map((row) => {
    const lengthSquared = row.map((d) => sum(square(d), -1, true)).reduce((a, b) => add(a, b))
    const scale = where(less(lengthSquared, 1e-24), 1, sqrt(lengthSquared))
    return row.map((d) => div(primalOf(d), primalOf(scale)))
  })
}

/**
 * The outputs a cross-layer transcoder predicts for every layer from the codes of every layer.
 *
 * @param params - The parameters.
 * @param codes - One code per layer `[n, features]`.
 * @returns The predicted output of each layer `[n, d_l]`.
 * @index function Every layer's outputs predicted by a cross-layer transcoder.
 * @example
 * ```ts
 * import { crossLayerTranscoderDecode } from 'omai-engine/explain'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * // One layer with one feature, whose decoder writes (1, 2), and no bias.
 * const params = { encoders: [], encoderBiases: [], decoders: [[tensor([[1, 2]])]], decoderBiases: [tensor([0, 0])] }
 * const [out] = crossLayerTranscoderDecode(params, [[[3]]])
 * toArray(out) // => [[3, 6]]
 * ```
 */
export function crossLayerTranscoderDecode(params: CrossLayerTranscoderParams, codes: readonly TensorLike[]): Tensor[] {
  return crossOutputs(
    params,
    codes.map((c) => asTensor(c)),
  ).map((v) => primalOf(v) as Tensor)
}

/**
 * Train a cross-layer transcoder as an algorithm (Ameisen et al. 2025): layer `l`'s features are read from the layer's
 * input and write to the output of layer `l` and of every later layer through separate decoders, so one feature stands
 * for a computation spread over several layers. The objective is the summed squared error of every layer's output plus
 * the sparsity penalty on every layer's code (as in {@link transcoderAlgorithm}), and a feature's decoder rows, taken over
 * all the layers it writes to, are renormalised to unit length together.
 *
 * @param inputs - The inputs of each layer's feed-forward block, `[n, d_l]` each, over the same `n` rows.
 * @param outputs - The outputs of each layer's block, `[n, d_l]` each.
 * @param options - As {@link TranscoderOptions}; `features` is the width per layer.
 * @returns The algorithm.
 * @throws OmaiError with code `shape` when the lists differ in length or the rows differ, `value` for a non-positive dictionary.
 * @concept sparse-autoencoders
 * @index algorithm Cross-layer transcoder: features at one layer write to the outputs of all later layers.
 * @reference Ameisen et al. (2025), Circuit tracing: revealing computational graphs in language models.
 * @example
 * ```ts
 * import { crossLayerTranscoderAlgorithm } from 'omai-engine/explain'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // Layer 0 doubles the first coordinate; layer 1 adds the same quantity again.
 * const x = Array.from({ length: 30 }, (_, i) => [i % 3, 1 - (i % 2)])
 * const y0 = x.map(([a, b]) => [2 * (a ?? 0), 0 * (b ?? 0)])
 * const y1 = x.map(([a]) => [2 * (a ?? 0), 0])
 * const alg = crossLayerTranscoderAlgorithm([x, x], [y0, y1], { features: 3, steps: 150, learningRate: 0.03 })
 * runAlgorithm(alg, { maxSteps: 150 }).state.reconstruction < 0.5 // => true
 * ```
 */
export function crossLayerTranscoderAlgorithm(
  inputs: readonly TensorLike[],
  outputs: readonly TensorLike[],
  options: TranscoderOptions,
): Algorithm<CrossLayerTranscoderState, CrossLayerTranscoderPath> {
  const layers = inputs.length
  if (layers === 0 || outputs.length !== layers)
    throw new OmaiError('shape', 'crossLayerTranscoderAlgorithm: give one input and one output per layer')
  const xv = inputs.map((x) => matrixView(x, 'crossLayerTranscoderAlgorithm'))
  const yv = outputs.map((y) => matrixView(y, 'crossLayerTranscoderAlgorithm'))
  const n = xv[0]?.n ?? 0
  if (xv.some((v) => v.n !== n) || yv.some((v) => v.n !== n))
    throw new OmaiError('shape', 'crossLayerTranscoderAlgorithm: every layer needs the same rows')
  const h = options.features
  if (!Number.isInteger(h) || h < 1)
    throw new OmaiError('value', 'crossLayerTranscoderAlgorithm: features must be a positive integer')
  const mode: SparseMode = options.sparsity ?? 'l1'
  const k = options.k ?? 2
  const lambda = options.l1Coefficient ?? 0.05
  const lambda0 = options.l0Coefficient ?? 0.02
  const bandwidth = options.bandwidth ?? 0.1
  const steps = options.steps ?? 500
  const batch = Math.min(options.batchSize ?? n, n)
  const xs = inputs.map((x) => asTensor(x))
  const ys = outputs.map((y) => asTensor(y))
  const optimiser = adam({ learningRate: options.learningRate ?? 0.01 })
  const objective = (p: CrossLayerTranscoderParams, bx: readonly Value[], by: readonly Value[]): Value => {
    const coded = crossCodes(p, bx, mode, k, bandwidth)
    const predicted = crossOutputs(
      p,
      coded.map((c) => c.code),
    )
    let total: Value = zeros([])
    predicted.forEach((yhat, m) => {
      total = add(total, mean(sum(square(sub(by[m] as Value, yhat)), -1)))
    })
    coded.forEach((c) => {
      if (mode === 'l1') total = add(total, mul(mean(sum(c.code, -1)), lambda))
      if (mode === 'jumprelu' && c.active !== undefined) total = add(total, mul(mean(sum(c.active, -1)), lambda0))
    })
    return total
  }
  const measureAll = (p: CrossLayerTranscoderParams): { reconstruction: number; l0: number; dead: number } => {
    const coded = crossCodes(p, xs, mode, k, bandwidth).map((c) => primalOf(c.code))
    const predicted = crossOutputs(p, coded)
    let rec = 0
    let l0 = 0
    let dead = 0
    predicted.forEach((yhat, m) => {
      rec += toFlat(primalOf(mean(sum(square(sub(ys[m] as Value, yhat)), -1))))[0] as number
      const firing = cast(greater(coded[m] as Value, 0), 'float64')
      l0 += toFlat(primalOf(mean(sum(firing, -1))))[0] as number
      dead += toFlat(primalOf(sum(cast(greater(0.5, sum(firing, 0)), 'float64'))))[0] as number
    })
    return { reconstruction: rec / layers, l0: l0 / layers, dead }
  }
  return {
    name: 'crossLayerTranscoder',
    config: {
      layers,
      features: h,
      sparsity: mode,
      l1Coefficient: lambda,
      l0Coefficient: lambda0,
      k,
      batch,
      steps,
    } as Json,
    init: (key: Key) => {
      const dims = ys.map((y) => y.shape[1] ?? 1)
      const params: CrossLayerTranscoderParams = jointNormalised({
        encoders: xs.map((x, l) =>
          mul(normal(foldIn(foldIn(key, 1), l), [x.shape[1] ?? 1, h]), 1 / Math.sqrt(x.shape[1] ?? 1)),
        ),
        encoderBiases: xs.map(() => zeros([h])),
        decoders: dims.map((_, l) => dims.slice(l).map((d, j) => normal(foldIn(foldIn(foldIn(key, 0), l), j), [h, d]))),
        decoderBiases: ys.map((y) => mean(y, 0)),
        ...(mode === 'jumprelu'
          ? { logThresholds: xs.map(() => full([h], Math.log(options.initialThreshold ?? 0.05))) }
          : {}),
      })
      return { params, optimiser: optimiser.init(params), step: 0, loss: Number.NaN, ...measureAll(params) }
    },
    step: (s, ctx) => {
      const rows = batch === n ? undefined : sliceAxis(permutation(ctx.key, n), 0, 0, batch)
      const bx = rows === undefined ? xs : xs.map((x) => take(x, rows, 0))
      const by = rows === undefined ? ys : ys.map((y) => take(y, rows, 0))
      const { value, grad } = valueAndGrad<CrossLayerTranscoderParams>((p) => objective(p, bx, by))(s.params)
      if (ctx.wants('crosslayer/gradNorm')) ctx.log('crosslayer/gradNorm', item(globalNorm(grad)))
      const { updates, state } = optimiser.update(grad, s.optimiser as unknown[], s.params)
      const params = jointNormalised(applyUpdates(s.params, updates) as CrossLayerTranscoderParams)
      const stats = measureAll(params)
      const loss = toFlat(asTensor(value))[0] as number
      ctx.log('crosslayer/loss', loss)
      ctx.log('crosslayer/reconstruction', stats.reconstruction)
      ctx.log('crosslayer/l0', stats.l0)
      ctx.log('crosslayer/dead', stats.dead)
      return { params, optimiser: state, step: s.step + 1, loss, ...stats }
    },
    done: (s) =>
      (s.step > 0 ? divergedIfNotFinite(s.loss, s.reconstruction) : undefined) ??
      (s.step >= steps ? 'completed' : undefined),
    reason: (_s, _t, status) =>
      status === 'diverged' ? 'the loss is not finite' : 'every training step has been taken',
    schema: withContract(channels({ metrics: transcoderMetrics }), crossLayerTranscoderContract),
    observe: (s): ObservationOf<CrossLayerTranscoderChannels> => ({
      metrics: { loss: s.loss, reconstruction: s.reconstruction, l0: s.l0, dead: s.dead },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as CrossLayerTranscoderState,
  }
}

const jointNormalised = (p: CrossLayerTranscoderParams): CrossLayerTranscoderParams => ({
  ...p,
  decoders: jointUnitRows(p.decoders),
})
