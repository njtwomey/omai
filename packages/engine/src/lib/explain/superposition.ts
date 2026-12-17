/**
 * The toy model of superposition (Elhage et al. 2022): n sparse features squeezed into m < n hidden dimensions by
 * `h = W x` and read back by `x_hat = ReLU(W^T h + b)`, trained on the importance-weighted squared error. With dense
 * features the model keeps the m most important ones and drops the rest; with sparse features it packs more than m
 * of them into the space as non-orthogonal directions and lives with the interference. Training is an `Algorithm` (one
 * Adam step on all the rows per step), `superpositionToy` runs it from a few restarts on data from the `toySuperposition`
 * generator and keeps the best, and `featureDimensionality` measures how much of a dimension each feature gets.
 */
import { valueAndGrad } from '../autodiff/index.ts'
import type { Json } from '../base/index.ts'
import { OmaiError } from '../base/index.ts'
import { generate } from '../data/index.ts'
import { toySuperposition } from '../datasets/index.ts'
import { matrixView } from '../learn/validation.ts'
import { adam, applyUpdates, globalNorm, type LearningRate } from '../optim/index.ts'
import { foldIn, type Key, key as makeKey, normal } from '../random/index.ts'
import {
  add,
  arange,
  asTensor,
  div,
  item,
  less,
  matmul,
  mean,
  mul,
  pow,
  primalOf,
  relu,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  transpose,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  tensor as tensorSource,
  traceTarget,
  withContract,
} from '../trace/index.ts'

/** The parameters of the toy model: the projection `[hidden, features]` (column i is feature i's direction) and the bias `[features]`. */
export interface SuperpositionParams {
  readonly weights: Value
  readonly bias: Value
}

/** Options of {@link superpositionAlgorithm}. */
export interface SuperpositionAlgorithmOptions {
  /** Hidden dimensions m. */
  readonly hidden: number
  /** The importance of each feature `[features]`, or a number d for importance `d^i` (default 1: all equal). */
  readonly importance?: number | TensorLike
  /** Adam's learning rate (default 0.02). */
  readonly learningRate?: LearningRate
  /** The number of steps before the algorithm reports completion (default 1000). */
  readonly steps?: number
}

/** The state of {@link superpositionAlgorithm}. */
export interface SuperpositionState {
  readonly params: SuperpositionParams
  readonly optimiser: unknown
  readonly step: number
  /** The importance-weighted loss on the data, before the last update. */
  readonly loss: number
}

/** The paths of {@link superpositionAlgorithm}. */
export type SuperpositionPath = 'superposition/loss' | 'superposition/gradNorm' | 'superposition/weights'

/** What a toy-model-of-superposition run logs. */
export const superpositionContract: Contract<SuperpositionState, SuperpositionPath> = defineContract({
  'superposition/loss': scalar({
    description: 'the importance-weighted squared reconstruction error',
    direction: 'lower',
    quantity: 'objective',
  }),
  'superposition/gradNorm': scalar({
    description: 'the L2 norm of the gradient of the objective',
    direction: 'lower',
    quantity: 'stationarity',
  }),
  'superposition/weights': tensorSource({
    role: 'param',
    shape: ['hidden', 'features'],
    description: 'the projection W: column i is the direction of feature i',
  }),
})

/** The importance vector of a number (decay) or a vector. */
function importanceOf(importance: number | TensorLike | undefined, features: number): Value {
  if (importance === undefined) return pow(1, arange(features))
  if (typeof importance === 'number') return pow(importance, arange(features))
  const v = asTensor(importance)
  if (v.shape.length !== 1 || v.shape[0] !== features)
    throw new OmaiError('shape', `superposition: importance must have ${features} entries`)
  return v
}

/** `mean_rows sum_i I_i (x_i - ReLU(W^T W x + b)_i)^2`. */
function weightedLoss(p: SuperpositionParams, x: Value, importance: Value): Value {
  const hidden = matmul(x, transpose(p.weights))
  const xhat = relu(add(matmul(hidden, p.weights), p.bias))
  return mean(sum(mul(square(sub(x, xhat)), importance), -1))
}

/** What {@link superpositionAlgorithm} writes. */
export interface SuperpositionChannels {
  readonly loss: RealSteps
  readonly 'superposition/loss': RealSteps
  readonly 'superposition/gradNorm': RealSteps
  readonly weights: TensorSteps<'float64'>
  readonly 'superposition/weights': TensorSteps<'float64'>
}

/**
 * The channels of {@link superpositionAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { superpositionChannels } from 'omai-engine/explain'
 * Object.keys(superpositionChannels).length // => 5
 * ```
 */
export const superpositionChannels: ChannelTable<SuperpositionChannels> = {
  loss: stepChannels.real('the weighted reconstruction error', 'lower'),
  'superposition/loss': stepChannels.real(superpositionContract['superposition/loss'].description, 'lower'),
  'superposition/gradNorm': stepChannels.real(superpositionContract['superposition/gradNorm'].description, 'lower'),
  weights: stepChannels.float64('the projection W', 'hidden', 'features'),
  'superposition/weights': stepChannels.float64(
    superpositionContract['superposition/weights'].description,
    'hidden',
    'features',
  ),
}

/**
 * Train the toy model of superposition on feature vectors as an algorithm: Xavier-normal `W`, zero bias, one Adam step
 * on the importance-weighted squared error of `ReLU(W^T W x + b)` against `x` per step, over all the rows. The run
 * logs the loss and the projection.
 *
 * @param features - Feature vectors `[rows, features]` (sparse, in [0, 1]).
 * @param options - Hidden dimensions, importance, learning rate and steps.
 * @returns The algorithm (its key draws the initial `W`).
 * @throws OmaiError with code `value` for a non-positive number of hidden dimensions.
 * @concept superposition
 * @reference Elhage et al. (2022), Toy models of superposition.
 * @index algorithm Train the toy model of superposition.
 * @example
 * ```ts
 * import { superpositionAlgorithm } from 'omai-engine/explain'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // One feature, one dimension: the model learns to reproduce it.
 * const x = [[0], [0.5], [1], [0.25], [0.75]]
 * const r = runAlgorithm(superpositionAlgorithm(x, { hidden: 1, steps: 300 }), { maxSteps: 300, seed: 0 })
 * r.state.loss < 0.01 // => true
 * ```
 */
export function superpositionAlgorithm(
  features: TensorLike,
  options: SuperpositionAlgorithmOptions,
): Algorithm<SuperpositionState, SuperpositionPath> {
  const m = matrixView(features, 'superpositionAlgorithm')
  const n = m.d
  const hidden = options.hidden
  if (!Number.isInteger(hidden) || hidden < 1)
    throw new OmaiError('value', 'superpositionAlgorithm: hidden must be a positive integer')
  const steps = options.steps ?? 1000
  const x = asTensor(features)
  const importance = importanceOf(options.importance, n)
  const optimiser = adam({ learningRate: options.learningRate ?? 0.02 })
  return {
    name: 'toyModelOfSuperposition',
    config: { hidden, features: n, steps } as Json,
    init: (key: Key) => {
      const params: SuperpositionParams = {
        weights: mul(normal(key, [hidden, n]), Math.sqrt(2 / (hidden + n))),
        bias: zeros([n]),
      }
      return {
        params,
        optimiser: optimiser.init(params),
        step: 0,
        loss: toFlat(primalOf(weightedLoss(params, x, importance)))[0] ?? Number.NaN,
      }
    },
    step: (s, ctx) => {
      const { value, grad } = valueAndGrad<SuperpositionParams>((p) => weightedLoss(p, x, importance))(s.params)
      if (ctx.wants('superposition/gradNorm')) ctx.log('superposition/gradNorm', item(globalNorm(grad)))
      const { updates, state } = optimiser.update(grad, s.optimiser as unknown[], s.params)
      const params = applyUpdates(s.params, updates) as SuperpositionParams
      const loss = toFlat(asTensor(value))[0] as number
      ctx.log('superposition/loss', loss)
      if (ctx.wants('superposition/weights')) ctx.log('superposition/weights', primalOf(params.weights) as Tensor)
      return { params, optimiser: state, step: s.step + 1, loss }
    },
    done: (s) => (s.step > 0 ? divergedIfNotFinite(s.loss) : undefined) ?? (s.step >= steps ? 'completed' : undefined),
    reason: (_s, _t, status) =>
      status === 'diverged' ? 'the loss is not finite' : 'every training step has been taken',
    schema: withContract(
      channels({
        metrics: {
          loss: { description: superpositionChannels.loss.description, direction: 'lower', quantity: 'objective' },
        },
        tensors: {
          weights: {
            role: 'param',
            shape: ['hidden', 'features'],
            description: superpositionChannels.weights.description,
          },
        },
      }),
      superpositionContract,
    ),
    observe: (s): ObservationOf<SuperpositionChannels> => ({
      metrics: { loss: s.loss },
      tensors: { weights: { role: 'param', value: s.params.weights } },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as SuperpositionState,
  }
}

/**
 * How much of a dimension each feature has to itself: `||W_i||^2 / sum_j (W_i_hat . W_j)^2 = G_ii^2 / sum_j G_ij^2` with
 * `G = W^T W` (Elhage et al. 2022). A feature orthogonal to every other has dimensionality 1, `k` identical features
 * share one dimension (1 / k each), a feature that is not represented has 0. The sum over features is the number of
 * dimensions used.
 *
 * @param weights - The projection `[hidden, features]`, column i the direction of feature i.
 * @returns One value per feature.
 * @index function Share of a dimension each feature has in superposition.
 * @example
 * ```ts
 * import { featureDimensionality } from 'omai-engine/explain'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(featureDimensionality([[1, 1, 0], [0, 0, 0]])) // => [0.5, 0.5, 0]
 * ```
 */
export function featureDimensionality(weights: TensorLike): Tensor {
  const w = asTensor(weights)
  const norms = sum(square(w), 0)
  const squares = sum(square(matmul(transpose(w), w)), 1)
  const used = less(1e-12, norms)
  return primalOf(where(used, div(square(norms), where(used, squares, 1)), 0)) as Tensor
}

/** Options of {@link superpositionToy}. */
export interface SuperpositionOptions extends TraceTarget {
  /** Features n. */
  readonly features: number
  /** Hidden dimensions m. */
  readonly hidden: number
  /** The chance that a feature is zero in a vector (default 0.9). */
  readonly sparsity?: number
  /** The importance of each feature `[features]`, or a number d for `d^i` (default 1: all equal). */
  readonly importance?: number | TensorLike
  /** Steps per restart (default 1000). */
  readonly steps?: number
  readonly learningRate?: LearningRate
  /** Restarts, the best kept (default 3). */
  readonly restarts?: number
  /** Rows of feature vectors drawn (default 512). */
  readonly rows?: number
  /** Seeds the data and the restarts (default key 0). */
  readonly key?: Key
}

/** The trained toy model and its geometry. */
export interface SuperpositionResult {
  /** W `[hidden, features]`: column i is the direction of feature i in the hidden space. */
  readonly weights: Tensor
  /** The read-out bias `[features]`. */
  readonly bias: Tensor
  /** The importance-weighted loss of the kept run. */
  readonly loss: number
  /** The loss of every restart. */
  readonly restartLosses: readonly number[]
  /** The loss of reconstructing every vector as zero, for scale. */
  readonly zeroLoss: number
  /** Feature dimensionality `[features]` (see {@link featureDimensionality}). */
  readonly dimensionality: Tensor
  /** The length of each feature's direction `[features]`. */
  readonly norms: Tensor
  /** `W^T W` `[features, features]`: squared norms on the diagonal, interference off it. */
  readonly gram: Tensor
  readonly importance: Tensor
}

/**
 * The toy model of superposition on data from the `toySuperposition` generator: the best of a few restarts of
 * {@link superpositionAlgorithm}, with the geometry of the kept projection (norms, Gram matrix, feature dimensionality).
 *
 * @param options - Features, hidden dimensions, sparsity, importance, steps, learning rate, restarts and key.
 * @returns The projection, bias, loss and geometry.
 * @throws OmaiError with code `value` for fewer than one feature or hidden dimension.
 * @concept superposition
 * @index function Toy model of superposition: sparse features packed into fewer dimensions, best of restarts.
 * @reference Elhage et al. (2022), Toy models of superposition.
 * @example
 * ```ts
 * import { superpositionToy } from 'omai-engine/explain'
 * // Dense features, two dimensions: only two features survive.
 * const r = superpositionToy({ features: 4, hidden: 2, sparsity: 0, importance: 0.6, steps: 400 })
 * r.weights.shape // => [2, 4]
 * ```
 */
export function superpositionToy(options: SuperpositionOptions): SuperpositionResult {
  const n = options.features
  if (!Number.isInteger(n) || n < 1)
    throw new OmaiError('value', 'superpositionToy: features must be a positive integer')
  const base = options.key ?? makeKey(0)
  const importance = importanceOf(options.importance, n)
  const data = generate(toySuperposition, {
    key: foldIn(base, 0),
    knobs: { n: options.rows ?? 512, features: n, sparsity: options.sparsity ?? 0.9, decay: 1 },
  }).data.x
  const steps = options.steps ?? 1000
  const restarts = Math.max(1, Math.round(options.restarts ?? 3))
  const algorithm = superpositionAlgorithm(data, {
    hidden: options.hidden,
    importance,
    steps,
    ...(options.learningRate === undefined ? {} : { learningRate: options.learningRate }),
  })
  let best: { loss: number; params: SuperpositionParams } | undefined
  const restartLosses: number[] = []
  for (let r = 0; r < restarts; r++) {
    // The seed only names the run on the tape: each restart is a run of its own.
    const run = runAlgorithm(algorithm, {
      maxSteps: steps,
      key: foldIn(base, 1 + r),
      seed: 1 + r,
      ...traceTarget(options),
    })
    const loss = toFlat(primalOf(weightedLoss(run.state.params, asTensor(data), importance)))[0] ?? Number.NaN
    restartLosses.push(loss)
    if (best === undefined || loss < best.loss) best = { loss, params: run.state.params }
  }
  const params = best?.params as SuperpositionParams
  const w = primalOf(params.weights) as Tensor
  const zeroLoss = toFlat(primalOf(mean(sum(mul(square(asTensor(data)), importance), -1))))[0] ?? Number.NaN
  return {
    weights: w,
    bias: primalOf(params.bias) as Tensor,
    loss: best?.loss ?? Number.NaN,
    restartLosses,
    zeroLoss,
    dimensionality: featureDimensionality(w),
    norms: primalOf(sqrt(sum(square(w), 0))) as Tensor,
    gram: primalOf(matmul(transpose(w), w)) as Tensor,
    importance: primalOf(importance) as Tensor,
  }
}
