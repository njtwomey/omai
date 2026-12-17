/**
 * Streaming PCA by Oja's rule: the principal subspace of data that arrives in batches, learned in constant memory by a
 * stochastic gradient step per batch, W <- W + eta (x - W y) y', with y = W' x on the centred rows (the subspace rule),
 * or with the lower-triangular form of Sanger's generalised Hebbian algorithm, which finds the axes themselves in order
 * of variance. The step is scaled by the running total variance, so the rate does not depend on the units of the data.
 * Each step reads one batch, so a session is the stream; the fitted model rotates the subspace to its principal axes
 * (Rayleigh-Ritz) on the training rows.
 */

import { OmaiError } from '../base/index.ts'
import { matrixView, observable, type TransformerAnswers } from '../learn/index.ts'
import { linalg } from '../numerics/index.ts'
import { normal } from '../random/index.ts'
import { bool, choice, dict, int, real } from '../space/index.ts'
import {
  add,
  asTensor,
  diagonal,
  div,
  equal,
  flip,
  fromStorage,
  item,
  matmul,
  mean,
  mul,
  sign,
  sliceAxis,
  square,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  toArray,
  toFlat,
  tril,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { flipSigns } from './_linear.ts'
import {
  type ObservableTransformer,
  OJA_FIT,
  type OjaFitChannels,
  PROJECTION_PREDICT,
  type ProjectionPredictChannels,
} from './channels.ts'
import { batchRanges, type PcaParams, type ProjectionVerbs, pcaChain, pcaVerbs } from './pca.ts'

/** The two forms of the rule: the subspace rule (any basis of the principal subspace) and Sanger's rule (the axes, in order). */
export type OjaRule = 'subspace' | 'sanger'

/** How a batch moves the axes: one step on its averaged gradient, or one step for each of its rows in order. */
export type OjaUpdate = 'batch' | 'row'

/** Options of {@link ojaPcaAlgorithm}. */
export interface OjaOptions {
  /** The number of components. */
  readonly nComponents: number
  /** The step size, over the running total variance unless `normalise` is false (default 0.2). */
  readonly rate?: number
  /**
   * Divide the step by the running total variance (default true), so that `rate` does not depend on the units. With
   * false, `rate` is the step itself, as in the textbook rule, and too large a rate makes the axes diverge.
   */
  readonly normalise?: boolean
  /** Subtract the running mean (default true); false reads the rows as already centred. */
  readonly centre?: boolean
  /**
   * `'batch'` (default) takes one step per batch on the averaged gradient; `'row'` takes one step per row, in order, and
   * the batch is how often the axes are orthonormalised and recorded.
   */
  readonly update?: OjaUpdate
  /** The starting axes as rows, `[k, d]` (default orthonormal axes drawn from the run's key). */
  readonly start?: TensorLike
  /** The rate at step t is rate / (1 + decay t) (default 0, a constant rate). */
  readonly decay?: number
  /** Rows per step (default 10). */
  readonly batchSize?: number
  /** Passes over the data (default 1). */
  readonly epochs?: number
  /** The update (default `'subspace'`). */
  readonly rule?: OjaRule
  /** `'qr'` (default) restores orthonormal axes after each step; `'none'` leaves them to the rule. */
  readonly orthonormalise?: 'qr' | 'none'
}

/** The state of the stream: the running mean and scale and the axes so far. */
export interface OjaState {
  /** The running mean of the rows seen, `[d]`. */
  readonly mean: Tensor
  /** The running mean of the squared norm of a centred row: the total variance. */
  readonly scale: number
  /** The axes as rows, `[k, d]` (empty before the first batch). */
  readonly components: Tensor
  readonly seen: number
  readonly batch: number
  /** The share of the batch's variance the axes captured at the last step. */
  readonly captured: number
}

/** What {@link ojaPcaAlgorithm} writes. */
export interface OjaPcaChannels {
  readonly captured: RealSteps
  readonly rate: RealSteps
  readonly seen: RealSteps
  readonly components: TensorSteps<'float64'>
}

/**
 * The channels of {@link ojaPcaAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { ojaPcaChannels } from 'omai-engine/decomposition'
 * Object.keys(ojaPcaChannels) // => ['captured', 'rate', 'seen', 'components']
 * ```
 */
export const ojaPcaChannels: ChannelTable<OjaPcaChannels> = {
  captured: stepChannels.real('the share of the last batch’s variance the axes capture', 'higher'),
  rate: stepChannels.real('the step size of the last step'),
  seen: stepChannels.real('the rows read so far'),
  components: stepChannels.float64('the axes so far', 'k', 'd'),
}

const schema = channels({
  metrics: {
    captured: {
      description: ojaPcaChannels.captured.description,
      direction: 'higher',
      quantity: 'objective',
    },
    rate: { description: ojaPcaChannels.rate.description },
    seen: { description: ojaPcaChannels.seen.description },
  },
  tensors: { components: { role: 'state', description: ojaPcaChannels.components.description, shape: ['k', 'd'] } },
})

/** The Q factor of the columns of a matrix with the signs of R's diagonal removed, so a nearly orthonormal input barely moves. */
function orthonormalColumns(a: Tensor): Tensor {
  const { q, r } = linalg.qr(a)
  const d = diagonal(r)
  return mul(q, where(equal(d, 0), 1, sign(d))) as Tensor
}

/**
 * Oja's rule as a traced {@link Algorithm}: each step reads one batch of rows, updates the running mean and total
 * variance, and moves the axes by W <- W + (rate / variance) (C W - W (W C W')) on the centred batch, where C is the
 * batch covariance (for Sanger's rule the second product is lower-triangular), then optionally orthonormalises by QR.
 * The first step draws the starting axes from the run's key unless `start` gives them. With `normalise: false` and
 * `update: 'row'` it is the textbook rule, w <- w + rate y (x - y w) for one axis; a run whose axes stop being finite
 * ends as `'diverged'`.
 *
 * @param x - Rows `[n, d]`, read in order, `epochs` times.
 * @param options - Components, `rate`, `decay`, `batchSize`, `epochs`, `rule`, `orthonormalise`, `normalise`, `centre`,
 *   `update` and `start`.
 * @returns The algorithm; one step per batch.
 * @throws OmaiError with code `value` for more components than features, or a rate, batch size or epoch count that is not positive.
 * @example
 * ```ts
 * import { ojaPcaAlgorithm } from 'omai-engine/decomposition'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[-4, 0.1], [-2, -0.1], [2, 0.1], [4, -0.1], [-3, 0], [3, 0]]
 * runAlgorithm(ojaPcaAlgorithm(x, { nComponents: 1, batchSize: 3, epochs: 30 }), { maxSteps: 60, key: key(0) }).state.components.shape // => [1, 2]
 * ```
 */
export function ojaPcaAlgorithm(x: TensorLike, options: OjaOptions): Algorithm<OjaState, keyof OjaPcaChannels> {
  const m = matrixView(x, 'ojaPca', { minSamples: 2 })
  const { nComponents: k } = options
  if (!(Number.isInteger(k) && k >= 1 && k <= m.d))
    throw new OmaiError('value', `ojaPca: nComponents must be in 1..${m.d}, got ${k}`)
  const rate = options.rate ?? 0.2
  const decay = options.decay ?? 0
  const rule = options.rule ?? 'subspace'
  const retract = (options.orthonormalise ?? 'qr') === 'qr'
  const epochs = options.epochs ?? 1
  const size = options.batchSize ?? 10
  const normalise = options.normalise ?? true
  const centred = options.centre ?? true
  const update = options.update ?? 'batch'
  const given = options.start === undefined ? undefined : (asTensor(options.start) as Tensor)
  if (given !== undefined && (given.shape.length !== 2 || given.shape[0] !== k || given.shape[1] !== m.d))
    throw new OmaiError('shape', `ojaPca: start must be [${k}, ${m.d}], got [${given.shape.join(', ')}]`)
  if (!(rate > 0)) throw new OmaiError('value', `ojaPca: rate must be positive, got ${rate}`)
  if (!(decay >= 0)) throw new OmaiError('value', `ojaPca: decay must not be negative, got ${decay}`)
  if (!(Number.isInteger(size) && size >= 1))
    throw new OmaiError('value', `ojaPca: batchSize must be a positive integer, got ${size}`)
  if (!(Number.isInteger(epochs) && epochs >= 1))
    throw new OmaiError('value', `ojaPca: epochs must be a positive integer, got ${epochs}`)
  const rows = fromStorage(m.data, [m.n, m.d], 'float64')
  const batches = batchRanges(m.n, size)
  const total = batches.length * epochs
  return {
    name: 'oja-pca',
    config: {
      nComponents: k,
      rate,
      decay,
      batchSize: size,
      epochs,
      rule,
      orthonormalise: retract ? 'qr' : 'none',
      normalise,
      centre: centred,
      update,
    },
    schema,
    init: () => ({
      mean: zeros([m.d]) as Tensor,
      scale: 0,
      components: zeros([0, m.d]) as Tensor,
      seen: 0,
      batch: 0,
      captured: 0,
    }),
    step: (s, ctx) => {
      const [a, b] = batches[s.batch % batches.length] as [number, number]
      const nb = b - a
      const seen = s.seen + nb
      const batch = sliceAxis(rows, 0, a, b) as Tensor
      const centre = centred ? (add(s.mean, mul(sub(mean(batch, 0), s.mean), nb / seen)) as Tensor) : s.mean
      const xc = sub(batch, centre) as Tensor
      const spread = item(sum(square(xc))) / nb
      const scale = (s.scale * s.seen + spread * nb) / seen
      const axes =
        s.components.shape[0] !== 0
          ? s.components
          : (given ??
            (swapaxes(orthonormalColumns(swapaxes(normal(ctx.key, [k, m.d]), 0, 1) as Tensor), 0, 1) as Tensor))
      const y = matmul(xc, swapaxes(axes, 0, 1)) as Tensor
      const step = rate / (1 + decay * s.batch) / (normalise ? scale : 1)
      // One step on a block of rows: W + step (y' x - W-inner W) / rows.
      const move = (w: Tensor, block: Tensor): Tensor => {
        const scores = matmul(block, swapaxes(w, 0, 1)) as Tensor
        const rowsInBlock = block.shape[0] ?? 1
        const cross = div(matmul(swapaxes(scores, 0, 1), block), rowsInBlock) as Tensor
        const inner = div(matmul(swapaxes(scores, 0, 1), scores), rowsInBlock) as Tensor
        const correction = matmul(rule === 'sanger' ? tril(inner) : inner, w) as Tensor
        return add(w, mul(sub(cross, correction), step)) as Tensor
      }
      let moved = axes
      // A normalised step needs some variance seen.
      if (Number.isFinite(step)) {
        if (update === 'batch') moved = move(axes, xc)
        else for (let i = 0; i < nb; i++) moved = move(moved, sliceAxis(xc, 0, i, i + 1) as Tensor)
      }
      const finite = Number.isFinite(item(sum(square(moved))))
      const next =
        retract && finite ? (swapaxes(orthonormalColumns(swapaxes(moved, 0, 1) as Tensor), 0, 1) as Tensor) : moved
      return {
        mean: centre,
        scale,
        components: next,
        seen,
        batch: s.batch + 1,
        captured: spread > 0 ? item(sum(square(y))) / nb / spread : 0,
      }
    },
    done: (s) => {
      if (s.components.shape[0] !== 0 && !Number.isFinite(item(sum(square(s.components))))) return 'diverged'
      return s.batch >= total ? 'completed' : undefined
    },
    reason: (_s, _t, status) =>
      status === 'completed'
        ? `all ${total} batches read, in ${epochs} ${epochs === 1 ? 'pass' : 'passes'}`
        : undefined,
    observe: (s): ObservationOf<OjaPcaChannels> => ({
      metrics: { captured: s.captured, rate: rate / (1 + decay * Math.max(0, s.batch - 1)), seen: s.seen },
      tensors: { components: { role: 'state', value: s.components } },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as OjaState,
  }
}

/** The hyperparameters of {@link ojaPca}. */
export interface OjaPcaHyper {
  readonly nComponents: number
  readonly rate: number
  readonly decay: number
  readonly batchSize: number
  readonly epochs: number
  readonly rule: OjaRule
  readonly orthonormalise: 'qr' | 'none'
  readonly normalise: boolean
  readonly centre: boolean
  readonly update: OjaUpdate
  readonly whiten: boolean
}

/**
 * The parameters of a stream state: the axes rotated to the principal axes of the data inside their span (the
 * eigenvectors of the covariance of the scores), ordered by variance, with the PCA facts computed on the rows.
 */
function paramsOf(s: OjaState, x: TensorLike, whiten: boolean): PcaParams {
  const m = matrixView(x, 'ojaPca', { minSamples: 2 })
  const rows = fromStorage(m.data, [m.n, m.d], 'float64')
  const centred = sub(rows, s.mean) as Tensor
  const scores = matmul(centred, swapaxes(s.components, 0, 1)) as Tensor
  const { eigenvalues, eigenvectors } = linalg.eigh(div(matmul(swapaxes(scores, 0, 1), scores), m.n - 1))
  const rotation = swapaxes(flip(eigenvectors, 1), 0, 1) as Tensor
  const axes = toArray(matmul(rotation, s.components)) as number[][]
  flipSigns(undefined, axes)
  const variances = Array.from(toFlat(flip(eigenvalues, 0)), (v) => Math.max(v, 0))
  const total = item(sum(square(centred))) / (m.n - 1)
  const k = variances.length
  return {
    mean: Array.from(toFlat(s.mean)),
    components: axes,
    explainedVariance: variances,
    explainedVarianceRatio: variances.map((v) => (total > 0 ? v / total : 0)),
    singularValues: variances.map((v) => Math.sqrt(v * (m.n - 1))),
    noiseVariance: Math.max(0, total - variances.reduce((acc, v) => acc + v, 0)) / Math.max(1, Math.min(m.n, m.d) - k),
    whiten,
  }
}

/**
 * Streaming PCA by Oja's rule on the iterative base: one batch per step, so a session shows the subspace turning
 * towards the principal subspace as the stream goes by (compare it with an exact fit through `subspaceAngles`). The
 * fitted parameters are those of a PCA: the axes rotated to the principal axes inside the learned subspace, their
 * variances and the share of the total, with the verbs of {@link pca}.
 *
 * @index estimator Streaming PCA by Oja's rule or Sanger's rule, one batch per step.
 * @example
 * ```ts
 * import { ojaPca } from 'omai-engine/decomposition'
 * import { key } from 'omai-engine/random'
 * const x = [[-4, 0.1], [-2, -0.1], [2, 0.1], [4, -0.1], [-3, 0], [3, 0], [1, 0.2], [-1, -0.2]]
 * ojaPca.with({ nComponents: 1, batchSize: 4, epochs: 40 }).fit({ x }, { key: key(0) }).params.components.length // => 1
 * ```
 */
export const ojaPca: ObservableTransformer<OjaPcaHyper, OjaState, PcaParams, ProjectionVerbs, OjaFitChannels> =
  observable<
    OjaPcaHyper,
    OjaState,
    PcaParams,
    ProjectionVerbs,
    never,
    TransformerAnswers,
    OjaFitChannels,
    ProjectionPredictChannels
  >({
    name: 'decomposition/oja-pca',
    kind: 'transformer',
    defaults: {
      nComponents: 2,
      rate: 0.2,
      decay: 0,
      batchSize: 10,
      epochs: 5,
      rule: 'subspace',
      orthonormalise: 'qr',
      normalise: true,
      centre: true,
      update: 'batch',
      whiten: false,
    },
    hyperSpace: (h) =>
      dict({
        nComponents: int(1, 50, { default: h.nComponents, label: 'components' }),
        rate: real(1e-3, 2, { default: h.rate, log: true, label: 'rate' }),
        decay: real(0, 1, { default: h.decay, label: 'decay' }),
        batchSize: int(1, 1000, { default: h.batchSize, label: 'batch size' }),
        epochs: int(1, 100, { default: h.epochs, label: 'passes' }),
        rule: choice(['subspace', 'sanger'] as const, { default: h.rule, label: 'rule' }),
        orthonormalise: choice(['qr', 'none'] as const, { default: h.orthonormalise, label: 'orthonormalise' }),
        normalise: bool({ default: h.normalise, label: 'scale the step' }),
        centre: bool({ default: h.centre, label: 'centre' }),
        update: choice(['batch', 'row'] as const, { default: h.update, label: 'update' }),
      }),
    algorithm: (data, h) =>
      ojaPcaAlgorithm(data.x, {
        nComponents: h.nComponents,
        rate: h.rate,
        decay: h.decay,
        batchSize: h.batchSize,
        epochs: h.epochs,
        rule: h.rule,
        orthonormalise: h.orthonormalise,
        normalise: h.normalise,
        centre: h.centre,
        update: h.update,
      }),
    maxSteps: (h, data) =>
      batchRanges(matrixView(data.x, 'ojaPca', { minSamples: 2 }).n, h.batchSize).length * h.epochs,
    params: (s, data, h) => paramsOf(s, data.x, h.whiten),
    channels: { fit: OJA_FIT, predict: PROJECTION_PREDICT },
    chain: (p) => pcaChain(p),
    verbs: (p, _h, chain) => pcaVerbs(p, 'oja', chain),
  })
