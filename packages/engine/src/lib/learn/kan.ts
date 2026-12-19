/**
 * Kolmogorov-Arnold networks as estimators on the trainer base (`nn/trainer`): `kanRegressor` (squared error) and
 * `kanClassifier` (cross-entropy over a logit per class). The network is `nn`'s `KAN`, with every choice a slot or a
 * hyperparameter: the widths, the grid and degree of the edge functions, the family of the edges (`kanBases`: B-spline,
 * radial, Chebyshev, Fourier), the residual base function (`kanBaseFunctions`), the knots (`splineKnots`: fixed, at
 * quantiles, or trained with the weights), the optimiser and its schedule (`optimisers`, `schedules`) and the strengths of
 * the paper's sparsification penalties (L1 on the edge magnitudes, their entropy, the coefficients' L1), which enter
 * the loss through the trainer base's `penalty` hook. Beyond the base's paths the tape holds, at any logged step, every
 * edge's function on a grid with its magnitude (`kan/curves`, and one path per edge), the grids and knots, the
 * penalty terms and the share of negligible edges, so a view can play the edges as they learn. A fitted network
 * can be pruned, read symbolically and turned into a formula. The paper's whole loop (train, prune, refine the grid,
 * train again) is `progressiveKan` in `kan-progressive.ts`.
 */

import type { Json } from '../base/index.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import { crossEntropy, mse } from '../losses/index.ts'
import {
  edgeSparsity,
  type FixSymbolicOptions,
  fixSymbolic,
  KAN,
  type KanCurves,
  type KanGrid,
  type KanSparsity,
  type KanState,
  kanBaseFunctions,
  kanBases,
  kanCurves,
  kanGrids,
  kanPenalties,
  type Module,
  type Params,
  type Pruned,
  type PruneOptions,
  pruneKan,
  type SymbolicFormula,
  type SymbolicKan,
  symbolicFormula,
  type TrainState,
} from '../nn/index.ts'
import { optimisers } from '../optim/index.ts'
import { type Key, key as makeKey } from '../random/index.ts'
import { completeOption, dict, int, real, type SpaceValue } from '../space/index.ts'

export { completeOption }

import type { IterativeSession } from '../estimator/bases/iterative.ts'
import type { ClassifierAnswers, RegressorAnswers } from '../estimator/bases/observable.ts'
import type { FittedFacts, LearnData, Verbs } from '../estimator/estimator.ts'
import { sideBySideLayers } from '../nn/trainer/layers.ts'
import {
  CLASSIFIER_TRAINER_FIT,
  type ClassifierTrainerFitChannels,
  type NetworkSteps,
  type ObservableTrainerEstimator,
  observableTrainer,
  REGRESSOR_TRAINER_FIT,
  type RegressorTrainerFitChannels,
} from '../nn/trainer/observable-trainer.ts'
import { trainerClasses } from '../nn/trainer/rows.ts'
import type { TrainerFitted, TrainerParams, TrainerPath } from '../nn/trainer/trainer.ts'
import { asTensor, item, reshape, type Tensor, toFlat, type Value } from '../tensor/index.ts'
import { type ChannelTable, type Contract, type DerivedSource, derived } from '../trace/index.ts'
import { KAN_FIT, KAN_PREDICT, type KanFitChannels, type KanPredictChannels } from './channels.ts'

/** The paths a KAN trainer's session adds to the trainer base's. */
export type KanPath =
  | 'kan/curves'
  | 'kan/grids'
  | 'kan/penalty'
  | 'kan/l1'
  | 'kan/entropy'
  | 'kan/coef'
  | 'kan/sparsity'
  | 'kan/scales'
  | `kan/edge/${number}/${number}/${number}`

/** The hyperparameters of the KAN trainers. */
export interface KanHyper {
  /** The hidden widths (default `[5]`); the input width is the data's and the output width the targets'. */
  readonly hidden: readonly number[]
  /** The whole widths `[n_in, ..., n_out]`, instead of `hidden` (checked against the data). */
  readonly widths?: readonly number[]
  /** The grid size `G` of the edge functions (default 5): intervals of the spline. */
  readonly grid: number
  readonly degree: number
  /** The `kanBases` option: the family of the edge functions. */
  readonly basis: SpaceValue
  /** The `kanBaseFunctions` option: the residual base function of each edge. */
  readonly base: SpaceValue
  /** The `splineKnots` option of the spline family. */
  readonly knots: SpaceValue
  /** A bias per node (default false). */
  readonly bias: boolean
  /** The weights of the paper's penalties: the L1 of the edge magnitudes, their entropy per layer, the coefficients' L1. */
  readonly lambdaL1: number
  readonly lambdaEntropy: number
  readonly lambdaCoef: number
  /** The rows (spread over the data) on which the edge magnitudes of the penalty are measured (default 128). */
  readonly regRows: number
  /** The `optimisers` option; the learning rate and schedule are separate. */
  readonly optimiser: SpaceValue
  readonly learningRate: number
  /** A `schedules` option shaping the learning rate (default constant). */
  readonly schedule?: SpaceValue
  readonly epochs: number
  /** Minibatches in all, instead of epochs. */
  readonly steps?: number
  /** Minibatch size (default the whole data). */
  readonly batchSize?: number
  readonly clipNorm?: number
  readonly validationFraction?: number
  /** Points per edge curve on the tape (default 41). */
  readonly curvePoints: number
  /** An edge is negligible when its mean magnitude is below this (default 0.01). */
  readonly sparsityThreshold: number
}

/** The default hyperparameters. */
export const KAN_DEFAULTS: KanHyper = {
  hidden: [5],
  grid: 5,
  degree: 3,
  basis: { kind: 'bspline' },
  base: { kind: 'silu' },
  knots: { kind: 'uniform' },
  bias: false,
  lambdaL1: 0,
  lambdaEntropy: 0,
  lambdaCoef: 0,
  regRows: 128,
  optimiser: { kind: 'adam' },
  learningRate: 0.01,
  epochs: 100,
  curvePoints: 41,
  sparsityThreshold: 0.01,
}

/** What a fitted KAN offers beyond the verbs of its kind. */
export interface KanVerbs {
  /** The network and its trained state. */
  readonly network: KAN
  readonly state: KanState
  /** One edge on a grid (default over the layer's input range). */
  readonly edgeCurve: (layer: number, i: number, j: number, grid?: ArrayLike<number>) => Tensor
  /** Every edge on its grid with its magnitude on the training rows. */
  readonly curves: (points?: number) => KanCurves
  /** The grids: input ranges and spline knots, per layer. */
  readonly grids: () => KanGrid[]
  /** The mean magnitude of every edge on the training rows, per layer `[out, in]`. */
  readonly edgeScales: () => Tensor[]
  /** The share of negligible edges. */
  readonly sparsity: (threshold?: number) => KanSparsity
  /** The network pruned on the training rows. */
  readonly prune: (options?: PruneOptions) => Pruned
  /** Every edge fixed to its best symbolic function on the training rows. */
  readonly symbolic: (options?: FixSymbolicOptions) => SymbolicKan
  /** The closed form of the symbolic network. */
  readonly formula: (names?: readonly string[], options?: FixSymbolicOptions) => SymbolicFormula
}

/** A fitted KAN trainer: the trainer base's fitted value and the KAN verbs. */
export type KanFitted = TrainerFitted & KanVerbs

/** A session of KAN training: the trainer base's, whose `fittedAt(t)` has the KAN verbs. */
export type KanSession = IterativeSession<
  TrainState,
  TrainerParams,
  Verbs & FittedFacts & KanVerbs,
  TrainerPath<KanPath>
>

/**
 * A KAN estimator: the trainer base's with typed observables and the KAN verbs on what it fits. The defaults are those
 * of the regressor; the classifier's has a classifier's answers and curves.
 */
export type KanEstimator<
  A = RegressorAnswers,
  F = RegressorTrainerFitChannels & KanFitChannels,
> = ObservableTrainerEstimator<KanHyper, KanPath, KanVerbs, A, F, KanPredictChannels>

/** The classifier's {@link KanEstimator}. */
export type KanClassifierEstimator = KanEstimator<ClassifierAnswers, ClassifierTrainerFitChannels & KanFitChannels>

/** About `count` rows spread evenly over the data, as `[m, d]`. */
export function referenceRows(x: Value, count: number): Value {
  const [n, d] = [x.shape[0] ?? 0, x.shape[1] ?? 1]
  const flat = toFlat(x)
  const m = Math.max(1, Math.min(n, count))
  return asTensor(
    Array.from({ length: m }, (_, r) => {
      const src = m === n ? r : Math.floor((r * n) / m)
      return Array.from({ length: d }, (__, i) => flat[src * d + i] as number)
    }),
  ) as Value
}

const build = (data: LearnData, h: KanHyper, key: Key, outputs: number): KAN =>
  new KAN(h.widths === undefined ? [asTensor(data.x).shape[1] ?? 1, ...h.hidden, outputs] : [...h.widths], {
    grid: h.grid,
    degree: h.degree,
    basis: h.basis,
    base: h.base,
    knots: h.knots,
    bias: h.bias,
    sample: asTensor(data.x),
    key,
  })

const weightsOf = (h: KanHyper): { l1: number; entropy: number; coef: number } => ({
  l1: h.lambdaL1,
  entropy: h.lambdaEntropy,
  coef: h.lambdaCoef,
})

/**
 * The KAN verbs of a network and its state: curves, scales, sparsity, pruning and the symbolic reading, over a reference
 * sample (the magnitudes, `curves`, `sparsity`) and the rows pruning and symbolic fitting use.
 *
 * @param kan - The network.
 * @param state - Its parameters and buffers.
 * @param rows - The reference sample and the rows pruning and symbolic fitting see.
 * @param options - The points per curve and the negligible-magnitude threshold.
 * @returns The verbs.
 * @concept kolmogorov-arnold-networks
 * @example
 * ```ts
 * import { kanVerbs } from 'omai-engine/learn'
 * import { KAN } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { asTensor } from 'omai-engine/tensor'
 * const net = new KAN([1, 1], { key: key(0) })
 * const x = asTensor([[0.1], [0.5], [-0.3]])
 * kanVerbs(net, net.state, { reference: x, training: x }, { curvePoints: 5, sparsityThreshold: 0.01 }).curves().edges.length // => 1
 * ```
 */
export function kanVerbs(
  kan: KAN,
  state: KanState,
  rows: { readonly reference: Value; readonly training: Value },
  options: { readonly curvePoints: number; readonly sparsityThreshold: number },
): KanVerbs {
  const s = state
  const points = options.curvePoints
  return {
    network: kan,
    state: s,
    edgeCurve: (layer, i, j, grid) => {
      const [lo, hi] = kan.layers[layer]?.inputRange(s.buffers[String(layer)] as Params)[i] ?? [-1, 1]
      const g = grid ?? Array.from({ length: points }, (_, k) => lo + ((hi - lo) * k) / Math.max(1, points - 1))
      return kan.edgeCurve(layer, i, j, g, s)
    },
    curves: (n) => kanCurves(kan, s, rows.reference, n ?? points),
    grids: () => kanGrids(kan, s),
    edgeScales: () => kan.edgeScales(s.params, rows.reference, s.buffers) as Tensor[],
    sparsity: (threshold) => edgeSparsity(kan, s, rows.reference, threshold ?? options.sparsityThreshold),
    prune: (o) => pruneKan(kan, s, rows.training, o),
    symbolic: (o) => fixSymbolic(kan, s, rows.training, o),
    formula: (names, o) => symbolicFormula(fixSymbolic(kan, s, rows.training, o), names),
  }
}

function verbsOf(
  model: Module,
  state: { readonly params: Params; readonly buffers: Params },
  data: LearnData,
  h: KanHyper,
): KanVerbs {
  const x = asTensor(data.x) as Value
  return kanVerbs(
    model as KAN,
    { params: state.params, buffers: state.buffers },
    { reference: referenceRows(x, h.regRows), training: x },
    h,
  )
}

const targetLike = (t: Value, shapeOf: Value): Value => reshape(t, shapeOf.shape)

/** A query of a KAN: the output, the values at the hidden nodes and the value on every edge. */
function kanQuery(
  model: Module,
  state: { readonly params: Params; readonly buffers: Params },
): NetworkSteps<KanPredictChannels> {
  const kan = model as KAN
  return (x, step, forward) => {
    const traced = step('layers', () => kan.trace(state.params, x, state.buffers))
    const rows = (): number => asTensor(x).shape[0] ?? 0
    return {
      'query/score': step('query/score', () => forward() as Tensor<'float64'>),
      'query/activations': step('query/activations', () => sideBySideLayers(traced().inputs.slice(1), rows())),
      'query/edges': step('query/edges', () => sideBySideLayers(traced().activations, rows())),
    }
  }
}

function kanTrainer<A, F>(kind: 'regressor' | 'classifier'): KanEstimator<A, F> {
  const completed = (changes: Partial<KanHyper>): KanHyper => ({
    ...KAN_DEFAULTS,
    ...changes,
    basis: completeOption(kanBases, changes.basis ?? KAN_DEFAULTS.basis),
    base: completeOption(kanBaseFunctions, changes.base ?? KAN_DEFAULTS.base),
    optimiser: completeOption(optimisers, changes.optimiser ?? KAN_DEFAULTS.optimiser),
  })
  const curves = kind === 'classifier' ? CLASSIFIER_TRAINER_FIT : REGRESSOR_TRAINER_FIT
  const outputsOf = (data: LearnData): number => {
    if (kind === 'classifier') return (trainerClasses(kind, data, 'kan-classifier') ?? [0, 1]).length
    const y = data.y === undefined ? undefined : asTensor(data.y)
    return y === undefined || y.shape.length < 2 ? 1 : (y.shape[1] ?? 1)
  }
  return observableTrainer<KanHyper, KanPath, KanVerbs, A, F, KanPredictChannels>(
    {
      channels: {
        fit: { ...curves, ...KAN_FIT } as unknown as ChannelTable<F>,
        predict: KAN_PREDICT,
      },
      query: kanQuery,
      update: (h, changes) => completed({ ...h, ...changes }),
      name: kind === 'regressor' ? 'kan-regressor' : 'kan-classifier',
      kind,
      defaults: KAN_DEFAULTS,
      hyperSpace: (h) =>
        dict({
          grid: int(2, 200, { default: h.grid, label: 'grid size' }),
          degree: int(1, 7, { default: h.degree, label: 'spline degree' }),
          basis: kanBases.space,
          base: kanBaseFunctions.space,
          optimiser: optimisers.space,
          learningRate: real(1e-4, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
          lambdaL1: real(0, 10, { default: h.lambdaL1, label: 'edge L1 weight' }),
          lambdaEntropy: real(0, 10, { default: h.lambdaEntropy, label: 'edge entropy weight' }),
          lambdaCoef: real(0, 10, { default: h.lambdaCoef, label: 'coefficient L1 weight' }),
        }),
      model: (data, h, key) => build(data, h, key, outputsOf(data)),
      objective: () => (kind === 'classifier' ? (p, t) => crossEntropy(p, t) : (p, t) => mse(p, targetLike(t, p))),
      penalty: (h, data, model) => {
        const w = weightsOf(h)
        if (w.l1 === 0 && w.entropy === 0 && w.coef === 0) return () => asTensor(0)
        const reference = referenceRows(asTensor(data.x) as Value, h.regRows)
        const kan = model as KAN
        return (params) => kanPenalties(kan, params, reference, w, kan.buffers).total
      },
      optimiser: (lr, h) => optimisers.make(h.optimiser)(lr),
      settings: (h) => ({
        learningRate: h.learningRate,
        epochs: h.epochs,
        ...(h.schedule === undefined ? {} : { schedule: h.schedule }),
        ...(h.steps === undefined ? {} : { steps: h.steps }),
        ...(h.batchSize === undefined ? {} : { batchSize: h.batchSize }),
        ...(h.clipNorm === undefined ? {} : { clipNorm: h.clipNorm }),
        ...(h.validationFraction === undefined ? {} : { validationFraction: h.validationFraction }),
      }),
      verbs: (model, state, data, h) =>
        ({ ...verbsOf(model, state, data, h) }) as KanVerbs & Readonly<Record<string, unknown>>,
      contract: (data, h): Contract<TrainState, KanPath> => {
        const kan = build(data, h, makeKey(0), outputsOf(data))
        const reference = referenceRows(asTensor(data.x) as Value, h.regRows)
        const w = weightsOf(h)
        const at = (s: TrainState): KanState => ({ params: s.params, buffers: s.buffers })
        const out: Record<string, DerivedSource<TrainState>> = {
          'kan/curves': derived<TrainState>({
            description:
              'every edge’s function on a grid over its input range, with its magnitude and whether it is on',
            cost: 'dear',
            compute: (s) => kanCurves(kan, at(s), reference, h.curvePoints) as unknown as Json,
          }),
          'kan/grids': derived<TrainState>({
            description: 'each layer’s input ranges and the interior knots of its spline edges',
            compute: (s) => kanGrids(kan, at(s)) as unknown as Json,
          }),
          'kan/penalty': derived<TrainState>({
            description: 'the sparsification penalty added to the loss (weighted)',
            compute: (s) => item(kanPenalties(kan, s.params, reference, w, s.buffers).total),
          }),
          'kan/l1': derived<TrainState>({
            description: 'the sum of the edges’ mean magnitudes (before its weight)',
            compute: (s) => item(kanPenalties(kan, s.params, reference, w, s.buffers).l1),
          }),
          'kan/entropy': derived<TrainState>({
            description: 'the per-layer entropy of the edges’ magnitudes, summed (before its weight)',
            compute: (s) => item(kanPenalties(kan, s.params, reference, w, s.buffers).entropy),
          }),
          'kan/coef': derived<TrainState>({
            description: 'the mean absolute coefficient of the edges, summed (before its weight)',
            compute: (s) => item(kanPenalties(kan, s.params, reference, { ...w, coef: 1 }, s.buffers).coef),
          }),
          'kan/sparsity': derived<TrainState>({
            description: 'the share of switched-on edges whose mean magnitude is negligible',
            compute: (s) => edgeSparsity(kan, at(s), reference, h.sparsityThreshold).fraction,
          }),
          'kan/scales': derived<TrainState>({
            description: 'the mean magnitude of every edge, per layer [out, in]',
            compute: (s) => kan.edgeScales(s.params, reference, s.buffers).map((m) => Array.from(toFlat(m))) as Json,
          }),
        }
        kan.layers.forEach((layer, l) => {
          for (let i = 0; i < layer.inFeatures; i++)
            for (let j = 0; j < layer.outFeatures; j++)
              out[`kan/edge/${l}/${i}/${j}`] = derived<TrainState>({
                description: `the function on the edge from node ${i} of layer ${l} to node ${j} of layer ${l + 1}`,
                compute: (s) =>
                  (kanCurves(kan, at(s), reference, h.curvePoints).edges.find(
                    (e) => e.layer === l && e.i === i && e.j === j,
                  ) ?? null) as unknown as Json,
              })
        })
        return out as unknown as Contract<TrainState, KanPath>
      },
    },
    completed({}),
  )
}

/**
 * A Kolmogorov-Arnold regression network trained by squared error with the paper's sparsification penalties (zero by
 * default). `fit(data)` trains `KAN([d, ...hidden, outputs])`; `with(...)` changes any hyperparameter, the slots
 * (`basis`, `base`, `knots`, `optimiser`) included.
 *
 * @concept kolmogorov-arnold-networks
 * @index estimator Kolmogorov-Arnold network regressor.
 * @example
 * ```ts
 * import { kanRegressor } from 'omai-engine/learn'
 * import { key } from 'omai-engine/random'
 * const x = Array.from({ length: 30 }, (_, i) => [-1 + i / 14.5])
 * const y = x.map(([t]) => (t ?? 0) ** 2)
 * const fit = kanRegressor({ hidden: [], epochs: 30, learningRate: 0.05 }).fit({ x, y }, { key: key(1) })
 * fit.network.widths // => [1, 1]
 * ```
 */
export const kanRegressor: EstimatorFactory<KanEstimator> = estimatorFactory(kanTrainer('regressor'), {
  hidden: 'any',
  widths: 'any',
  grid: 'number',
  degree: 'number',
  basis: 'any',
  base: 'any',
  knots: 'any',
  bias: 'boolean',
  lambdaL1: 'number',
  lambdaEntropy: 'number',
  lambdaCoef: 'number',
  regRows: 'number',
  optimiser: 'any',
  learningRate: 'number',
  schedule: 'any',
  epochs: 'number',
  steps: 'number',
  batchSize: 'number',
  clipNorm: 'number',
  validationFraction: 'number',
  curvePoints: 'number',
  sparsityThreshold: 'number',
})

/**
 * A Kolmogorov-Arnold classifier: a logit per class, trained by cross-entropy.
 *
 * @concept kolmogorov-arnold-networks
 * @index estimator Kolmogorov-Arnold network classifier.
 * @example
 * ```ts
 * import { kanClassifier } from 'omai-engine/learn'
 * kanClassifier().name // => 'kan-classifier'
 * ```
 */
export const kanClassifier: EstimatorFactory<KanClassifierEstimator> = estimatorFactory(kanTrainer('classifier'), {
  hidden: 'any',
  widths: 'any',
  grid: 'number',
  degree: 'number',
  basis: 'any',
  base: 'any',
  knots: 'any',
  bias: 'boolean',
  lambdaL1: 'number',
  lambdaEntropy: 'number',
  lambdaCoef: 'number',
  regRows: 'number',
  optimiser: 'any',
  learningRate: 'number',
  schedule: 'any',
  epochs: 'number',
  steps: 'number',
  batchSize: 'number',
  clipNorm: 'number',
  validationFraction: 'number',
  curvePoints: 'number',
  sparsityThreshold: 'number',
})
