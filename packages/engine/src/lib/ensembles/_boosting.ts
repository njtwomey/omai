// The machinery shared by the gradient-boosting estimators (exact trees and histograms): the losses, the boosting
// algorithm that adds one stage per step, a stage grower to plug in, the verbs of a fitted model and the estimator.
import { argmaxOf, OmaiError, quantileOf } from '../base/index.ts'
import { categorical, type Distribution } from '../dists/index.ts'
import {
  type Chain,
  type ClassifierAnswers,
  type ObservableEstimator,
  observable,
  type PredictChain,
} from '../estimator/bases/observable.ts'
import { type FittedFacts, type LearnData, type Verbs, withDefaultScore } from '../estimator/estimator.ts'
import { featureNamesOf } from '../estimator/explained.ts'
import {
  encodeLabels,
  fromView,
  type MatrixView,
  matrixView,
  rowsOf,
  sampleWeightsOf,
  takeRows,
  targetVector,
} from '../estimator/validation.ts'
import type { Exposition } from '../exposition/index.ts'
import { weightedPercentile } from '../metrics/index.ts'
import { foldIn, type Key, permutation } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import { aftPredictSurvival, baselineHazardAt, concordanceIndex } from '../survival/index.ts'
import {
  add,
  any,
  arange,
  asTensor,
  concat,
  cumsum,
  equal,
  fromStorage,
  reshape,
  stack,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  unstack,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type Contract,
  channelWriter,
  defineContract,
  derived,
  divergedIfNotFinite,
  scalar,
  steps,
} from '../trace/index.ts'
import { interactionGroups, monotoneValues, monotonicOf } from '../trees/constraints.ts'
import { type GrowOptions, growTree, type MaxFeatures, type TreeData } from '../trees/grow.ts'
import { type TreeAccount, treeContributions } from '../trees/shap.ts'
import { applyTree, ensembleFeatureImportances, type FittedTree, fittedTreeRecord } from '../trees/tree.ts'
import { stagesFromRun, stagesOf } from './_stages.ts'
import {
  aftErrorOf,
  isSurvivalLoss,
  type SurvivalFit,
  type SurvivalLoss,
  type SurvivalTargets,
  survivalFit,
  survivalLossSpec,
  survivalTargets,
} from './_survival-loss.ts'
import {
  BOOSTING_FIT,
  BOOSTING_PREDICT,
  type BoostingFitChannels,
  type BoostingPredictChannels,
  type CategorySplits,
  type EnsembleAnswers,
} from './channels.ts'

/** Losses for regression. */
export type RegressionLoss = 'squared_error' | 'absolute_error' | 'huber' | 'quantile' | 'poisson'
/** Losses for classification. */
export type ClassificationLoss = 'log_loss' | 'exponential'

/** The regression losses, as an option table lists them. */
export const REGRESSION_LOSSES: readonly RegressionLoss[] = [
  'squared_error',
  'absolute_error',
  'huber',
  'quantile',
  'poisson',
]
/** The classification losses, as an option table lists them. */
export const CLASSIFICATION_LOSSES: readonly ClassificationLoss[] = ['log_loss', 'exponential']
/** The ways a leaf's value is set, as an option table lists them. */
export const LEAF_MODES: readonly BoostingSettings['leaves'][] = ['friedman', 'newton', 'mean']

/**
 * What a boosting run reads: the options of the exact and the histogram boosters together, each completed. An estimator's
 * hyperparameters are its own ({@link GradientBoostingHyper}, `HistGradientBoostingHyper`), and its `settings` turn them
 * into these.
 */
export interface BoostingSettings {
  readonly nEstimators: number
  readonly learningRate: number
  readonly maxDepth: number
  readonly minSamplesLeaf: number
  readonly minSamplesSplit: number
  readonly minImpurityDecrease: number
  /** Fraction of rows each stage's tree sees (stochastic gradient boosting when below 1). */
  readonly subsample: number
  readonly maxFeatures: MaxFeatures
  readonly maxLeafNodes?: number
  readonly loss: RegressionLoss | ClassificationLoss | SurvivalLoss
  /** The scale `sigma` of the error of an `aft_*` survival loss (default 1). */
  readonly sigma?: number
  /** The quantile of the quantile loss and the Huber cutoff quantile (default 0.9). */
  readonly alpha: number
  /**
   * `friedman`: leaf values by the loss's own line search; `newton`: second-order leaves with penalty `l2`; `mean`: the
   * weighted mean of the negative gradient in the leaf, a plain least-squares step (scikit-survival's boosting).
   */
  readonly leaves: 'friedman' | 'newton' | 'mean'
  /** The L2 penalty on leaf values in Newton mode (default 0). */
  readonly l2: number
  /** Fraction of rows held out to stop early (0: none), rounds without improvement allowed, and the tolerance. */
  readonly validationFraction: number
  readonly nIterNoChange?: number
  readonly tol: number
  /** Histogram boosting: the most bins per feature (default 255) and the smallest hessian sum in a leaf. */
  readonly maxBins?: number
  readonly minHessian?: number
  /**
   * Monotonic constraints, one entry per feature (scikit-learn's `monotonic_cst`): 1 and the raw score may not fall as
   * the feature rises, -1 and it may not rise, 0 free. Regression, survival and two classes (the second's probability).
   */
  readonly monotonic?: readonly number[]
  /**
   * Interaction constraints, groups of feature indices (scikit-learn's `interaction_cst`): the features split on along
   * one path of one tree all belong to one group. Features in no group form a group of their own.
   */
  readonly interactions?: readonly (readonly number[])[]
  /**
   * Indices of the features whose values are category codes. A split sends a set of them left; nothing is one-hot or
   * target encoded. A code not seen in training is read as missing.
   */
  readonly categorical?: readonly number[]
}

/**
 * Hyperparameters of the exact gradient-boosting estimators: the settings without the histogram's bins. `alpha` (the
 * quantile of the quantile loss and the Huber cutoff, default 0.9) is the regressor's; `sigma` (the AFT scale) the
 * survival booster's.
 */
export type GradientBoostingHyper = Omit<BoostingSettings, 'maxBins' | 'minHessian' | 'alpha'> & {
  readonly alpha?: number
}

/** The category codes a categorical feature had in training. */
export type CategoryCodes = {
  readonly feature: number
  readonly codes: number[]
}

/** Parameters of a fitted gradient-boosting model: the initial raw predictions and the trees of each stage. */
export type GradientBoostingParams = {
  /** One raw value per output (one for regression and binary problems, K otherwise). */
  readonly init: number[]
  /** `stages[m][k]`: the tree for output k at stage m (leaf values final, before the learning rate). */
  readonly stages: FittedTree[][]
  readonly learningRate: number
  readonly loss: string
  readonly classes: number[]
  readonly nFeatures: number
  /** A survival loss: the baseline hazard of the Cox model or the scale of the AFT error. */
  readonly survival?: SurvivalFit
  /** The codes each categorical feature had in training: any other code is read as missing. */
  readonly categories?: CategoryCodes[]
}

/** Verbs and facts of a fitted gradient-boosting model. */
export interface GradientBoostingVerbs extends Verbs, FittedFacts {
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba?: (x: TensorLike) => Tensor
  readonly predictDistribution?: (x: TensorLike) => Distribution
  /** The raw predictions (log odds or scores for classifiers). */
  readonly decisionFunction: (x: TensorLike) => Tensor
  /**
   * The raw predictions after each stage, `[stages][m * K]`, in time linear in the stages; with `includeInit` a first
   * row holds the initial constant, so that row `t` is the model of `t` stages.
   */
  readonly stagedDecisionFunction: (x: TensorLike, options?: { readonly includeInit?: boolean }) => Float64Array[]
  /** The prediction after each stage (scikit-learn's `staged_predict`): one tensor per stage, as `predict` gives. */
  readonly stagedPredict: (x: TensorLike) => Tensor[]
  /** Classifiers: the class probabilities after each stage (scikit-learn's `staged_predict_proba`), `[m, classes]` each. */
  readonly stagedPredictProba?: (x: TensorLike) => Tensor[]
  readonly nFeaturesIn: number
  readonly featureImportances: readonly number[]
  /** Survival loss only: the survival function at each of the given times for each row, `[m, times]`. */
  readonly predictSurvival?: (x: TensorLike, times: ArrayLike<number>) => Tensor
}

/** The state of the boosting algorithm. */
export interface BoostingState {
  /** Raw predictions on all training rows, `[n * k]`. */
  readonly f: Float64Array
  readonly stages: readonly (readonly FittedTree[])[]
  /** After each stage: the loss on the rows the stage was fitted to, on the held-out rows, out of bag. */
  readonly trainLoss: readonly number[]
  readonly validLoss: readonly number[]
  readonly oobLoss: readonly number[]
  readonly bestValid: number
  readonly sinceBest: number
  readonly stopped: boolean
  /** The rows held out for early stopping (1), fixed by the run's key. */
  readonly held: Uint8Array
  /** The initial raw prediction, one per output, computed from the rows not held out. */
  readonly init: readonly number[]
}

const expit = (z: number): number => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)))
const EPS = Number.EPSILON

/** The probabilities of raw predictions `[m * k]`: expit for one output (binary), softmax otherwise. */
function probabilities(f: ArrayLike<number>, m: number, k: number, classes: number, loss: string): Float64Array {
  const out = new Float64Array(m * classes)
  for (let i = 0; i < m; i++) {
    if (k === 1) {
      const q = expit((loss === 'exponential' ? 2 : 1) * (f[i] ?? 0))
      out[i * 2] = 1 - q
      out[i * 2 + 1] = q
    } else {
      let max = Number.NEGATIVE_INFINITY
      for (let c = 0; c < k; c++) max = Math.max(max, f[i * k + c] ?? 0)
      let z = 0
      for (let c = 0; c < k; c++) z += Math.exp((f[i * k + c] ?? 0) - max)
      for (let c = 0; c < k; c++) out[i * k + c] = Math.exp((f[i * k + c] ?? 0) - max) / z
    }
  }
  return out
}

/**
 * The raw predictions of the first `stages` stages on rows of x, and with `visit` also after each of them: the stages
 * are added one by one to a running sum, so the predictions after every stage cost one pass over the stages, not one
 * pass per stage. `visit` is given the running sum after each stage (a buffer reused by the next).
 */
function accumulateRaw(
  p: GradientBoostingParams,
  x: TensorLike,
  stages: number,
  visit?: (f: Float64Array, m: number) => void,
): { readonly m: number; readonly f: Float64Array } {
  const view = matrixView(x, 'gradientBoosting', { nFeatures: p.nFeatures, allowNaN: true })
  const m = view.n
  const input = p.categories === undefined ? x : unseenAsMissing(view, p.categories)
  const k = p.init.length
  const f = new Float64Array(m * k)
  for (let i = 0; i < m; i++) for (let c = 0; c < k; c++) f[i * k + c] = p.init[c] ?? 0
  for (const stage of p.stages.slice(0, stages)) {
    for (const [c, tree] of stage.entries()) {
      const leaves = applyTree(tree, input)
      for (let i = 0; i < m; i++)
        f[i * k + c] = (f[i * k + c] ?? 0) + p.learningRate * (tree.value[leaves[i] ?? 0]?.[0] ?? 0)
    }
    visit?.(f, m)
  }
  return { m, f }
}

/** The rows with every category code that training did not have made a missing value. */
function unseenAsMissing(m: MatrixView, categories: readonly CategoryCodes[]): Tensor<'float64'> {
  const columns = unstack(fromView(m), 1) as Tensor<'float64'>[]
  for (const { feature, codes } of categories) {
    const column = columns[feature] as Tensor<'float64'>
    const known = any(equal(reshape(column, [m.n, 1]), reshape(tensor(codes), [1, codes.length])), 1)
    columns[feature] = where(known, column, Number.NaN) as Tensor<'float64'>
  }
  return stack(columns, 1) as Tensor<'float64'>
}

/** The codes of each categorical feature among the training rows, ascending. */
function categoryCodes(m: MatrixView, categorical: readonly number[]): CategoryCodes[] {
  return categorical.map((feature) => {
    const seen = new Set<number>()
    for (let at = feature; at < m.n * m.d; at += m.d)
      if (!Number.isNaN(m.data[at] as number)) seen.add(m.data[at] as number)
    return { feature, codes: [...seen].sort((a, b) => a - b) }
  })
}

/** The raw predictions of the first `stages` stages on rows of x. */
export function rawOf(
  p: GradientBoostingParams,
  x: TensorLike,
  stages: number = p.stages.length,
): { readonly m: number; readonly f: Float64Array } {
  return accumulateRaw(p, x, stages)
}

/**
 * The raw predictions after each stage, `[stages][m * k]`, in time linear in the number of stages: the stages are added
 * to one running sum and a copy is kept after each (the same sums, in the same order, as `rawOf` at each stage).
 */
export function stagedRawOf(p: GradientBoostingParams, x: TensorLike, includeInit = false): Float64Array[] {
  const stages = stagedMap(p, x, (f) => f)
  if (!includeInit) return stages
  return [rawOf(p, x, 0).f, ...stages]
}

/** Something made from the raw predictions after each stage (`make` gets a copy of the running sum and the row count). */
function stagedMap<T>(p: GradientBoostingParams, x: TensorLike, make: (f: Float64Array, m: number) => T): T[] {
  const out: T[] = []
  accumulateRaw(p, x, p.stages.length, (f, m) => out.push(make(Float64Array.from(f), m)))
  return out
}

/** The raw predictions of m rows as `[m, outputs]`. */
function scoreOf(x: Chained): Tensor<'float64'> {
  return x.channels['query/score']()
}

type Chained = PredictChain<EnsembleAnswers, BoostingPredictChannels>

/**
 * The account of the raw predictions: the trees of each output summed over the stages (Tree SHAP), the initial constant
 * in the baseline.
 */
function accountOfRaw(p: GradientBoostingParams, x: TensorLike): TreeAccount {
  if (p.stages.length === 0) {
    const m = matrixView(x, 'gradientBoosting', { nFeatures: p.nFeatures, allowNaN: true })
    return {
      contributions: zeros([m.n, m.d, p.init.length]) as Tensor<'float64'>,
      baseline: asTensor(p.init, 'float64') as Tensor<'float64'>,
    }
  }
  const columns = p.init.map((_, c) =>
    treeContributions(
      p.stages.map((s) => s[c] as FittedTree),
      x,
      { combine: 'sum', scale: p.learningRate },
    ),
  )
  return {
    contributions: stack(
      columns.map((column) => column.contributions),
      2,
    ) as Tensor<'float64'>,
    baseline: add(asTensor(p.init, 'float64'), concat(columns.map((column) => column.baseline))) as Tensor<'float64'>,
  }
}

/** Prediction of a fitted model: the raw score (and its value after each stage), and the answer read from it. */
function boostingChain(p: GradientBoostingParams): Chain<EnsembleAnswers, BoostingPredictChannels> {
  const k = p.init.length
  const kc = p.classes.length
  const answersOf = (f: Float64Array, m: number): Tensor => {
    if (p.survival !== undefined) return survivalValues(p, p.survival, f, m)
    if (kc === 0) return fromStorage(p.loss === 'poisson' ? f.map(Math.exp) : f, [m], 'float64')
    return labelsOf(p, f, m)
  }
  return (x, step) => {
    const raw = step('stages', () => rawOf(p, x))
    const score = step('score', () => fromStorage(raw().f, [raw().m, k], 'float64'))
    const stages = step(
      'stage table',
      () =>
        stack(
          stagedMap(p, x, (f, m) => fromStorage(f, [m, k], 'float64')),
          1,
        ) as Tensor<'float64'>,
    )
    const account = step('account', () => accountOfRaw(p, x))
    const channels = {
      'query/score': score,
      'query/stages': stages,
      'query/contributions': step('query/contributions', () => account().contributions),
      'query/baseline': step('query/baseline', () => account().baseline),
    }
    const predicted = step('predicted', () => answersOf(raw().f, raw().m))
    if (kc === 0) return { answers: { predicted }, channels }
    const proba = step('proba', () => probaOf(p, raw().f, raw().m))
    return { answers: { predicted, proba }, channels }
  }
}

/** The class probabilities from the raw predictions of m rows. */
function probaOf(p: GradientBoostingParams, f: Float64Array, m: number): Tensor {
  const kc = p.classes.length
  return fromStorage(probabilities(f, m, p.init.length, kc, p.loss), [m, kc], 'float64')
}

/** The most probable class from the raw predictions of m rows. */
function labelsOf(p: GradientBoostingParams, f: Float64Array, m: number): Tensor {
  const kc = p.classes.length
  const pr = probabilities(f, m, p.init.length, kc, p.loss)
  return fromStorage(
    Float64Array.from({ length: m }, (_, i) => p.classes[argmaxOf(pr.subarray(i * kc, (i + 1) * kc))] ?? 0),
    [m],
    'float64',
  )
}

/** The AFT error's location-scale family and the median of its standard form. */
function aftOf(loss: string): {
  readonly distribution: 'lognormal' | 'loglogistic' | 'weibull'
  readonly median: number
} {
  const error = aftErrorOf(loss as SurvivalLoss)
  return {
    distribution: error === 'normal' ? 'lognormal' : error === 'logistic' ? 'loglogistic' : 'weibull',
    median: error === 'extreme' ? Math.log(Math.log(2)) : 0,
  }
}

/** What a survival model predicts from its scores: the risk score (Cox) or the median time (AFT). */
function survivalValues(p: GradientBoostingParams, survival: SurvivalFit, f: Float64Array, m: number): Tensor {
  if (p.loss === 'cox') return fromStorage(f, [m], 'float64')
  const { median } = aftOf(p.loss)
  return fromStorage(
    f.map((v) => Math.exp(v + survival.sigma * median)),
    [m],
    'float64',
  )
}

/** The verbs of a model fitted with a survival loss: the risk score or the median time, and survival curves. */
function survivalVerbs(
  p: GradientBoostingParams,
  survival: SurvivalFit,
  chain: (x: TensorLike) => Chained,
): GradientBoostingVerbs {
  const cox = p.loss === 'cox'
  const scores = (x: TensorLike): Float64Array => Float64Array.from(toFlat(scoreOf(chain(x))))
  const importances = ensembleFeatureImportances(p.stages.flat(), p.nFeatures, 'raw')
  const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
  return {
    predict,
    decisionFunction: (x: TensorLike) => {
      const f = scores(x)
      return fromStorage(f, [f.length], 'float64')
    },
    stagedDecisionFunction: (x, options) => stagedRawOf(p, x, options?.includeInit),
    stagedPredict: (x: TensorLike) => stagedMap(p, x, (f, m) => survivalValues(p, survival, f, m)),
    nFeaturesIn: p.nFeatures,
    featureImportances: importances,
    predictSurvival: (x: TensorLike, times: ArrayLike<number>): Tensor => {
      const f = scores(x)
      const { distribution } = aftOf(p.loss)
      const out = new Float64Array(f.length * times.length)
      for (let i = 0; i < f.length; i++)
        for (let j = 0; j < times.length; j++) {
          const t = times[j] ?? 0
          out[i * times.length + j] = cox
            ? Math.exp(-baselineHazardAt({ baseline: [survival.baseline] }, t) * Math.exp(f[i] ?? 0))
            : (aftPredictSurvival(
                { distribution, intercept: f[i] ?? 0, beta: [], scale: survival.sigma },
                [],
                [t],
              )[0] ?? 0)
        }
      return fromStorage(out, [f.length, times.length], 'float64')
    },
    score: (data: LearnData) => {
      const t = toFlat(asTensor(data.y ?? []))
      const m = t.length / 2
      const time = t.filter((_, i) => i % 2 === 0)
      const event = t.filter((_, i) => i % 2 === 1)
      const risk = toFlat(predict(data.x))
      return concordanceIndex(time, event, risk.slice(0, m), { score: cox ? 'risk' : 'time' }).concordance
    },
  }
}

/** The verbs of a fitted model, reading its prediction chain. */
export function boostingVerbs(
  p: GradientBoostingParams,
  chain: (x: TensorLike) => Chained = (x) => boostingChain(p)(x, steps()),
): GradientBoostingVerbs {
  const classifier = p.classes.length > 0
  const k = p.init.length
  if (p.survival !== undefined) return survivalVerbs(p, p.survival, chain)
  const importances = ensembleFeatureImportances(p.stages.flat(), p.nFeatures, 'raw')
  const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
  const common = {
    decisionFunction: (x: TensorLike) => {
      const score = scoreOf(chain(x))
      if (k !== 1) return score
      const f = Float64Array.from(toFlat(score))
      return fromStorage(f, [f.length], 'float64')
    },
    stagedDecisionFunction: (x: TensorLike, options?: { readonly includeInit?: boolean }) =>
      stagedRawOf(p, x, options?.includeInit),
    nFeaturesIn: p.nFeatures,
    featureImportances: importances,
  }
  if (!classifier)
    return withDefaultScore('regressor', {
      ...common,
      predict,
      stagedPredict: (x: TensorLike) =>
        stagedMap(p, x, (f, m) => fromStorage(p.loss === 'poisson' ? f.map(Math.exp) : f, [m], 'float64')),
    })
  const proba = (x: TensorLike): Tensor => chain(x).answers.proba?.() as Tensor
  return withDefaultScore('classifier', {
    ...common,
    predict,
    stagedPredict: (x: TensorLike) => stagedMap(p, x, (f, m) => labelsOf(p, f, m)),
    predictProba: proba,
    stagedPredictProba: (x: TensorLike) => stagedMap(p, x, (f, m) => probaOf(p, f, m)),
    predictDistribution: (x: TensorLike) => categorical({ probs: proba(x) }),
    classes: p.classes,
  })
}

/** A loss: its raw outputs, initial prediction, negative gradient, hessian, leaf value and value. */
export interface LossSpec {
  /** Raw outputs per row. */
  readonly k: number
  init(): number[]
  /** The negative gradient for output c at the raw predictions `f`. */
  gradient(f: Float64Array, c: number): Float64Array
  /** The hessian for output c (undefined: the loss has no Newton form). */
  hessian?(f: Float64Array, c: number): Float64Array
  /** The leaf value Friedman's line search gives for the in-bag rows of a leaf. */
  leaf(rows: readonly number[], residual: Float64Array, f: Float64Array, c: number): number
  /** The mean loss over some rows. */
  loss(f: Float64Array, rows: readonly number[]): number
}

export function lossSpec(
  h: Pick<BoostingSettings, 'loss' | 'alpha' | 'sigma'>,
  y: ArrayLike<number>,
  w: ArrayLike<number>,
  classes: number,
  survival?: SurvivalTargets,
): LossSpec {
  if (isSurvivalLoss(h.loss)) {
    if (survival === undefined) throw new OmaiError('value', 'gradientBoosting: a survival loss needs targets [n, 2]')
    return survivalLossSpec(h, survival)
  }
  const n = y.length
  const kind = h.loss
  const ws = (rows: readonly number[]): number[] => rows.map((r) => w[r] ?? 0)
  const sumW = (rows: readonly number[]): number => rows.reduce((a, r) => a + (w[r] ?? 0), 0)
  const unweighted = Array.from(w).every((v) => v === w[0])
  if (classes > 0) {
    const k = classes === 2 ? 1 : classes
    if (kind === 'exponential') {
      if (classes !== 2) throw new OmaiError('value', 'gradientBoosting: the exponential loss needs two classes')
      const sign = (i: number): number => 2 * (y[i] ?? 0) - 1
      return {
        k,
        init: () => {
          let pos = 0
          let total = 0
          for (let i = 0; i < n; i++) {
            total += w[i] ?? 0
            if (y[i] === 1) pos += w[i] ?? 0
          }
          const p = Math.min(Math.max(pos / total, EPS), 1 - EPS)
          return [0.5 * Math.log(p / (1 - p))]
        },
        gradient: (f) => Float64Array.from({ length: n }, (_, i) => sign(i) * Math.exp(-sign(i) * (f[i] ?? 0))),
        hessian: (f) => Float64Array.from({ length: n }, (_, i) => Math.exp(-sign(i) * (f[i] ?? 0))),
        leaf: (rows, _r, f) => {
          let num = 0
          let den = 0
          for (const r of rows) {
            const e = Math.exp(-sign(r) * (f[r] ?? 0))
            num += (w[r] ?? 0) * sign(r) * e
            den += (w[r] ?? 0) * e
          }
          return den < 1e-150 ? 0 : num / den
        },
        loss: (f, rows) => {
          let s = 0
          for (const r of rows) s += (w[r] ?? 0) * Math.exp(-sign(r) * (f[r] ?? 0))
          return s / sumW(rows)
        },
      }
    }
    return {
      k,
      init: () => {
        const p = new Array<number>(classes).fill(0)
        let total = 0
        for (let i = 0; i < n; i++) {
          p[y[i] ?? 0] = (p[y[i] ?? 0] ?? 0) + (w[i] ?? 0)
          total += w[i] ?? 0
        }
        const probs = p.map((v) => Math.min(Math.max(v / total, EPS), 1 - EPS))
        return k === 1 ? [Math.log((probs[1] ?? 0.5) / (probs[0] ?? 0.5))] : probs.map(Math.log)
      },
      gradient: (f, c) => {
        const pr = probabilities(f, n, k, classes, kind)
        return Float64Array.from({ length: n }, (_, i) => {
          const target = k === 1 ? (y[i] === 1 ? 1 : 0) : y[i] === c ? 1 : 0
          return target - (pr[i * classes + (k === 1 ? 1 : c)] ?? 0)
        })
      },
      hessian: (f, c) => {
        const pr = probabilities(f, n, k, classes, kind)
        return Float64Array.from({ length: n }, (_, i) => {
          const q = pr[i * classes + (k === 1 ? 1 : c)] ?? 0
          return q * (1 - q)
        })
      },
      leaf: (rows, residual) => {
        let num = 0
        let den = 0
        for (const r of rows) {
          const res = residual[r] ?? 0
          num += (w[r] ?? 0) * res
          den += (w[r] ?? 0) * Math.abs(res) * (1 - Math.abs(res))
        }
        if (k > 1) num *= (k - 1) / k
        return Math.abs(den) < 1e-150 ? 0 : num / den
      },
      loss: (f, rows) => {
        const pr = probabilities(f, n, k, classes, kind)
        let s = 0
        for (const r of rows) s -= (w[r] ?? 0) * Math.log(Math.max(pr[r * classes + (y[r] ?? 0)] ?? 0, 1e-300))
        return s / sumW(rows)
      },
    }
  }
  // Regression.
  const alpha = h.alpha
  let gamma = 0
  const diffs = (rows: readonly number[], f: Float64Array): number[] => rows.map((r) => (y[r] ?? 0) - (f[r] ?? 0))
  return {
    k: 1,
    init: () => {
      const all = Array.from(y)
      const wl = Array.from(w)
      const total = wl.reduce((a, b) => a + b, 0)
      if (kind === 'squared_error') return [all.reduce((a, v, i) => a + v * (wl[i] ?? 0), 0) / total]
      if (kind === 'poisson') return [Math.log(all.reduce((a, v, i) => a + v * (wl[i] ?? 0), 0) / total)]
      const level = kind === 'quantile' ? alpha : 0.5
      return [unweighted ? quantileOf(all, level) : weightedPercentile(all, wl, level * 100, false)]
    },
    gradient: (f) => {
      const d = Float64Array.from({ length: n }, (_, i) => (y[i] ?? 0) - (f[i] ?? 0))
      if (kind === 'squared_error') return d
      if (kind === 'absolute_error') return d.map(Math.sign)
      if (kind === 'quantile') return d.map((v) => (v > 0 ? alpha : -(1 - alpha)))
      if (kind === 'poisson') return Float64Array.from({ length: n }, (_, i) => (y[i] ?? 0) - Math.exp(f[i] ?? 0))
      gamma = weightedPercentile(Array.from(d, Math.abs), Array.from(w), alpha * 100, false)
      return d.map((v) => (Math.abs(v) <= gamma ? v : gamma * Math.sign(v)))
    },
    ...(kind === 'squared_error'
      ? { hessian: () => new Float64Array(n).fill(1) }
      : kind === 'poisson'
        ? { hessian: (f: Float64Array) => Float64Array.from(f, (v) => Math.exp(v)) }
        : {}),
    leaf: (rows, residual, f) => {
      const weights = ws(rows)
      if (kind === 'squared_error')
        return (
          rows.reduce((a, r, i) => a + (residual[r] ?? 0) * (weights[i] ?? 0), 0) / weights.reduce((a, b) => a + b, 0)
        )
      if (kind === 'poisson') {
        let num = 0
        let den = 0
        for (const r of rows) {
          num += (w[r] ?? 0) * (residual[r] ?? 0)
          den += (w[r] ?? 0) * Math.exp(f[r] ?? 0)
        }
        return den < 1e-150 ? 0 : num / den
      }
      const d = diffs(rows, f)
      // Leaf values use scikit-learn's weighted percentile (the first value reaching the rank), not the interpolation.
      const at = (level: number): number => weightedPercentile(d, weights, level * 100, false)
      if (kind === 'absolute_error') return at(0.5)
      if (kind === 'quantile') return at(alpha)
      const median = at(0.5)
      const total = weights.reduce((a, b) => a + b, 0)
      return (
        median +
        d.reduce(
          (a, v, i) => a + (weights[i] ?? 0) * Math.sign(v - median) * Math.min(Math.abs(v - median), gamma),
          0,
        ) /
          total
      )
    },
    loss: (f, rows) => {
      let s = 0
      let sw = 0
      for (const r of rows) {
        const d = (y[r] ?? 0) - (f[r] ?? 0)
        const wi = w[r] ?? 0
        sw += wi
        if (kind === 'squared_error') s += wi * d * d
        else if (kind === 'absolute_error') s += wi * Math.abs(d)
        else if (kind === 'quantile') s += wi * (d > 0 ? alpha * d : (alpha - 1) * d)
        else if (kind === 'poisson') s += wi * (Math.exp(f[r] ?? 0) - (y[r] ?? 0) * (f[r] ?? 0))
        else s += wi * (Math.abs(d) <= gamma ? 0.5 * d * d : gamma * (Math.abs(d) - gamma / 2))
      }
      return s / sw
    },
  }
}

/** What a stage's tree is grown from: the output, the rows in the bag, the gradient, the raw predictions, a key. */
export interface StageInput {
  readonly c: number
  readonly bag: readonly number[]
  /** The negative gradient of every row. */
  readonly residual: Float64Array
  /** The raw predictions of all rows and outputs. */
  readonly column: Float64Array
  readonly key: Key
}

/** The tree of a stage with its final leaf values (before the learning rate), and the leaf of every training row. */
export interface StageTree {
  readonly tree: FittedTree
  readonly leaves: Int32Array
  /** Histogram growers: the bins per feature, for the log `boost/bins`. */
  readonly bins?: number
  /** Under monotonic constraints: the cuts refused while growing, and the leaves whose value the constraints moved. */
  readonly refused?: number
  readonly clipped?: number
}

/** Grows one stage's tree. */
export type StageGrower = (input: StageInput) => StageTree

/** What a grower is built from. */
export interface BoostEnv {
  readonly m: MatrixView
  readonly w: Float64Array
  readonly y: ArrayLike<number>
  readonly loss: LossSpec
  readonly h: BoostingSettings
  /** The monotonic constraints, when any feature has one. */
  readonly monotonic?: readonly number[]
  /** The interaction groups in full, when constrained. */
  readonly groups?: readonly (readonly number[])[]
}

/** Builds the grower of a run. */
export type GrowerFactory = (env: BoostEnv) => StageGrower

/** The exact grower: the library's tree grower on the gradient, then the loss's own leaf values (or Newton's). */
const exactGrower: GrowerFactory = ({ m, w, loss, h, monotonic }) => {
  const n = m.n
  const xs = fromStorage(m.data, [n, m.d], 'float64')
  const grow: GrowOptions = {
    criterion: 'friedman_mse',
    splitter: 'best',
    growth: 'depth',
    maxDepth: h.maxDepth,
    minSamplesSplit: h.minSamplesSplit,
    minSamplesLeaf: h.minSamplesLeaf,
    minWeightFractionLeaf: 0,
    maxFeatures: h.maxFeatures,
    ...(h.maxLeafNodes === undefined ? {} : { maxLeafNodes: h.maxLeafNodes }),
    minImpurityDecrease: h.minImpurityDecrease,
    ...(monotonic === undefined ? {} : { monotonic }),
    ...(h.interactions === undefined ? {} : { interactions: h.interactions }),
    record: 0,
  }
  const run = { categorical: h.categorical ?? [] }
  return ({ c, bag, residual, column, key }) => {
    const hess = h.leaves === 'newton' ? (loss.hessian as NonNullable<LossSpec['hessian']>)(column, c) : undefined
    const target = hess === undefined ? residual : residual.map((g, i) => g / Math.max(hess[i] ?? 0, 1e-12))
    const weight = hess === undefined ? w : Float64Array.from(w, (v, i) => v * Math.max(hess[i] ?? 0, 1e-12))
    const sub: TreeData =
      bag.length === n
        ? { x: m, y: target, w: weight, classes: [] }
        : {
            x: takeRows(m, bag),
            y: Float64Array.from(bag, (r) => target[r] ?? 0),
            w: Float64Array.from(bag, (r) => weight[r] ?? 0),
            classes: [],
          }
    const fitted = growTree(sub, grow, { ...run, key })
    const grown = fitted.tree
    const leaves = applyTree(grown, xs)
    const byLeaf = new Map<number, number[]>()
    for (const r of bag) {
      const l = leaves[r] ?? 0
      const list = byLeaf.get(l)
      if (list === undefined) byLeaf.set(l, [r])
      else list.push(r)
    }
    // The leaf value of a set of rows, by the loss's own rule.
    const leafValue = (rows: readonly number[]): number[] => {
      if (h.leaves === 'mean') {
        let g = 0
        let total = 0
        for (const r of rows) {
          g += (w[r] ?? 0) * (residual[r] ?? 0)
          total += w[r] ?? 0
        }
        return [total > 0 ? g / total : 0]
      }
      if (h.leaves === 'newton') {
        let g = 0
        let hh = 0
        for (const r of rows) {
          g += (w[r] ?? 0) * (residual[r] ?? 0)
          hh += (w[r] ?? 0) * (hess?.[r] ?? 0)
        }
        return [g / (hh + h.l2 || 1e-12)]
      }
      return [loss.leaf(rows, residual, column, c)]
    }
    const value = grown.value.map((v, node) => {
      const rows = byLeaf.get(node)
      return rows === undefined ? v : leafValue(rows)
    })
    if (monotonic === undefined) return { tree: { ...grown, value }, leaves }
    // The loss's leaf values are not the values the splits were checked on, so the order is restored on them: every
    // node's value is estimated from the rows under it, and brought within the bounds its ancestors set.
    const rowsUnder: number[][] = grown.value.map((_, node) => [...(byLeaf.get(node) ?? [])])
    for (let node = grown.value.length - 1; node >= 0; node--) {
      const l = grown.left[node] ?? -1
      if (l >= 0) rowsUnder[node] = [...(rowsUnder[l] ?? []), ...(rowsUnder[grown.right[node] ?? -1] ?? [])]
    }
    const estimates = rowsUnder.map((rows) => leafValue(rows)[0] ?? 0)
    const bounded = monotoneValues(grown, estimates, monotonic)
    return {
      tree: { ...grown, value: bounded.map((v) => [v]) },
      leaves,
      refused: fitted.state.nodes.reduce((a, node) => a + (node.refused ?? 0), 0),
      clipped: bounded.filter((v, node) => grown.left[node] === -1 && v !== estimates[node]).length,
    }
  }
}

/** The splits of a stage's trees that are by categories: the feature of each and the codes it sends left. */
function categorySplits(stage: readonly FittedTree[]): CategorySplits {
  const found = stage.flatMap((tree) =>
    tree.categories.flatMap((codes, node) =>
      codes.length === 0 ? [] : [{ feature: tree.feature[node] as number, codes }],
    ),
  )
  const sizes = tensor(
    found.map((split) => split.codes.length),
    { dtype: 'int32' },
  )
  return {
    feature: tensor(
      found.map((split) => split.feature),
      { dtype: 'int32' },
    ),
    offsets: concat([zeros([1], { dtype: 'int32' }), cumsum(sizes)]) as Tensor<'int32'>,
    codes: tensor(found.flatMap((split) => split.codes)),
  }
}

/**
 * Boosting as an algorithm, one stage per step.
 *
 */
export function boostingAlgorithm(
  data: LearnData,
  h: BoostingSettings,
  classifier: boolean,
  name: string,
  makeGrower: GrowerFactory = exactGrower,
): Algorithm<BoostingState, BoostingPath> {
  const m = matrixView(data.x, name, { allowNaN: true })
  const n = m.n
  if (data.y === undefined) throw new OmaiError('value', `${name}: needs targets y`)
  const labels = classifier ? encodeLabels(data.y, name, n) : undefined
  const survival = isSurvivalLoss(h.loss) ? survivalTargets(data.y, name, n) : undefined
  const y =
    survival !== undefined
      ? survival.time
      : labels === undefined
        ? targetVector(data.y, name, n)
        : Float64Array.from(labels.codes)
  const w = sampleWeightsOf(data.weights, n, name)
  const classes = labels?.classes.length ?? 0
  if (classifier && classes < 2) throw new OmaiError('value', `${name}: needs two classes`)
  const loss = lossSpec(h, y, w, classes, survival)
  if (h.leaves === 'newton' && loss.hessian === undefined)
    throw new OmaiError('value', `${name}: Newton leaves need a smooth loss, not ${h.loss}`)
  const k = loss.k
  // The initial prediction sees only the rows a stage may be fitted to: the held-out rows that decide early stopping
  // stay unseen (scikit-learn splits them off before it fits its initial estimator).
  const initOf = (held: Uint8Array): number[] => {
    if (survival !== undefined || !held.includes(1)) return loss.init()
    const rows = toFlat(arange(n)).filter((i) => held[i] !== 1)
    return lossSpec(
      h,
      rows.map((i) => y[i] ?? 0),
      rows.map((i) => w[i] ?? 0),
      classes,
    ).init()
  }
  const categorical = h.categorical ?? []
  for (const j of categorical)
    if (!Number.isInteger(j) || j < 0 || j >= m.d)
      throw new OmaiError('value', `${name}: categorical names feature ${j} of ${m.d}`)
  const monotonic = monotonicOf(h.monotonic, { features: m.d, classes, categorical, who: name })
  const groups = interactionGroups(h.interactions, m.d, name)
  const grower = makeGrower({
    m,
    w,
    y,
    loss,
    h,
    ...(monotonic === undefined ? {} : { monotonic }),
    ...(groups === undefined ? {} : { groups }),
  })
  const early = h.nIterNoChange !== undefined && h.validationFraction > 0
  // The stage's trees go on the tape as tree records, regression trees on the negative gradient.
  const treeNames = { criterion: 'friedman_mse', features: featureNamesOf(data, m.d) }
  return {
    name,
    config: { nEstimators: h.nEstimators, learningRate: h.learningRate, loss: h.loss, leaves: h.leaves },
    init: (key) => {
      const held = new Uint8Array(n)
      if (early)
        for (const r of toFlat(permutation(foldIn(key, 7), n)).slice(0, Math.floor(h.validationFraction * n)))
          held[r] = 1
      const init = initOf(held)
      const f = new Float64Array(n * k)
      for (let i = 0; i < n; i++) for (let c = 0; c < k; c++) f[i * k + c] = init[c] ?? 0
      return {
        init,
        f,
        stages: [],
        trainLoss: [],
        validLoss: [],
        oobLoss: [],
        bestValid: Number.MAX_VALUE,
        sinceBest: 0,
        stopped: false,
        held,
      }
    },
    step: (s, ctx) => {
      const held = s.held
      const eligible = Array.from({ length: n }, (_, i) => i).filter((i) => !held[i])
      const nBag = Math.max(1, Math.floor(h.subsample * eligible.length))
      const bag =
        h.subsample < 1
          ? Array.from(
              toFlat(permutation(foldIn(ctx.key, 0), eligible.length)).slice(0, nBag),
              (j) => eligible[j] ?? 0,
            ).sort((a, b) => a - b)
          : eligible
      const inBag = new Uint8Array(n)
      for (const r of bag) inBag[r] = 1
      const f = Float64Array.from(s.f)
      const stage: FittedTree[] = []
      let firstResidual: Float64Array | undefined
      let leafValues: number[] = []
      let bins: number | undefined
      let refused = 0
      let clipped = 0
      for (let c = 0; c < k; c++) {
        const column = s.f
        const residual = loss.gradient(column, c)
        if (c === 0) firstResidual = residual
        const grown = grower({ c, bag, residual, column, key: foldIn(ctx.key, c + 1) })
        const { tree, leaves, bins: binsUsed } = grown
        if (binsUsed !== undefined) bins = binsUsed
        refused += grown.refused ?? 0
        clipped += grown.clipped ?? 0
        const value = tree.value
        stage.push(tree)
        if (c === 0) leafValues = value.filter((_, node) => tree.left[node] === -1).map((v) => v[0] ?? 0)
        for (let i = 0; i < n; i++)
          f[i * k + c] = (f[i * k + c] ?? 0) + h.learningRate * (value[leaves[i] ?? 0]?.[0] ?? 0)
      }
      const rowsOf = (pred: (i: number) => boolean): number[] => Array.from({ length: n }, (_, i) => i).filter(pred)
      const fitRows = rowsOf((i) => inBag[i] === 1)
      const outRows = rowsOf((i) => !held[i] && !inBag[i])
      const heldRows = rowsOf((i) => held[i] === 1)
      const train = loss.loss(f, fitRows)
      const valid = heldRows.length > 0 ? loss.loss(f, heldRows) : Number.NaN
      const oob = outRows.length > 0 ? loss.loss(f, outRows) : Number.NaN
      const round = s.stages.length + 1
      const improved = early && valid < s.bestValid - h.tol
      const sinceBest = early ? (improved ? 0 : s.sinceBest + 1) : 0
      const stopped = early && sinceBest >= (h.nIterNoChange ?? Number.POSITIVE_INFINITY)
      const write = channelWriter(ctx, BOOSTING_FIT)
      write('boost/round', () => round)
      write('ensemble/weight', () => h.learningRate)
      write('boost/trainLoss', () => train)
      if (Number.isFinite(valid) || Number.isFinite(oob))
        write('boost/validLoss', () => (Number.isFinite(valid) ? valid : oob))
      write('eval/loss', () => (Number.isFinite(valid) ? valid : Number.isFinite(oob) ? oob : train))
      if (firstResidual !== undefined) {
        const residuals = firstResidual
        write('boost/residuals', () => fromStorage(residuals, [n], 'float64'))
      }
      write('boost/leafValues', () => fromStorage(Float64Array.from(leafValues), [leafValues.length], 'float64'))
      if (bins !== undefined) {
        const binsUsed = bins
        write('boost/bins', () => binsUsed)
      }
      write('boost/splitFeatures', () => {
        const features = stage.flatMap((tree) => tree.feature.filter((_, node) => tree.left[node] !== -1))
        return tensor(features, { dtype: 'int32' })
      })
      if (categorical.length > 0) write('boost/categorySplits', () => categorySplits(stage))
      if (monotonic !== undefined) {
        write('boost/refused', () => refused)
        write('boost/clipped', () => clipped)
      }
      write('boost/trees', () => stage.map((tree) => fittedTreeRecord(tree, treeNames)))
      if (stopped) ctx.emit('boost/stopped', { round, validLoss: valid, bestValid: Math.min(s.bestValid, valid) })
      return {
        f,
        stages: [...s.stages, stage],
        trainLoss: [...s.trainLoss, train],
        validLoss: Number.isFinite(valid) ? [...s.validLoss, valid] : s.validLoss,
        oobLoss: Number.isFinite(oob) ? [...s.oobLoss, oob] : s.oobLoss,
        bestValid: improved ? valid : s.bestValid,
        sinceBest,
        stopped,
        held,
        init: s.init,
      }
    },
    // Early stopping is the model's own stop test: it ends converged; running out of rounds ends completed.
    done: (s) =>
      divergedIfNotFinite(s.trainLoss.at(-1) ?? 0) ??
      (s.stopped ? 'converged' : s.stages.length >= h.nEstimators ? 'completed' : undefined),
    reason: (_s, _t, status) => {
      if (status === 'diverged') return 'the training loss is not finite'
      return status === 'converged'
        ? `the held-out loss did not improve in ${h.nIterNoChange} rounds`
        : `all ${h.nEstimators} rounds done`
    },
  }
}

/**
 * The paths of gradient boosting (all the variants): the stage's loss, residuals, leaf values, split features and bins,
 * its splits by categories, what monotonic constraints refused and moved, early stopping (`boost/stopped`) and the
 * derived `model/stagedPrediction`.
 *
 * @example
 * ```ts
 * import type { BoostingPath } from 'omai-engine/ensembles'
 * const path: BoostingPath = 'boost/trainLoss'
 * path // => 'boost/trainLoss'
 * ```
 */
export type BoostingPath =
  | 'boost/round'
  | 'ensemble/weight'
  | 'boost/trainLoss'
  | 'boost/validLoss'
  | 'eval/loss'
  | 'boost/residuals'
  | 'boost/bins'
  | 'boost/leafValues'
  | 'boost/stopped'
  | 'boost/splitFeatures'
  | 'boost/trees'
  | 'boost/categorySplits'
  | 'boost/refused'
  | 'boost/clipped'
  | 'model/stagedPrediction'

/** A gradient-boosting estimator of either task (or of survival), over its own hyperparameters `H`. */
export type GradientBoostingEstimator<H extends object = GradientBoostingHyper> = ObservableEstimator<
  H,
  BoostingState,
  GradientBoostingParams,
  GradientBoostingVerbs,
  BoostingPath,
  EnsembleAnswers,
  BoostingFitChannels,
  BoostingPredictChannels
>

/** A gradient-boosting classifier: its queries answer `proba` as well. */
export type GradientBoostingClassifierEstimator<H extends object = GradientBoostingHyper> = ObservableEstimator<
  H,
  BoostingState,
  GradientBoostingParams,
  GradientBoostingVerbs,
  BoostingPath,
  ClassifierAnswers,
  BoostingFitChannels,
  BoostingPredictChannels
>

/** What a boosting estimator is built from. */
export interface BoostingEstimatorSpec<H extends object> {
  readonly name: string
  readonly classifier: boolean
  /** The hyperparameters, normalised. */
  readonly defaults: H
  /**
   * The one normaliser of the hyperparameters: the factory's options and the result of `with` both go through it, so
   * the two cannot disagree.
   */
  readonly normalise: (hyper: Partial<H>) => H
  /** The settings a run reads, completed from the hyperparameters. */
  readonly settings: (hyper: H) => BoostingSettings
  /** The tree grower of a stage (default the exact one). */
  readonly grower?: GrowerFactory
  /** Whether the targets are survival times and events (`[n, 2]`). */
  readonly survival?: boolean
}

export function boostingEstimator<H extends object>(spec: BoostingEstimatorSpec<H>): GradientBoostingEstimator<H> {
  const { name, classifier, defaults, normalise, settings } = spec
  const makeGrower = spec.grower ?? exactGrower
  const survivalTarget = spec.survival ?? false
  // The exact boosters' knobs a search can turn; the histogram boosters have no subsample and no leaf mode.
  const exact = 'subsample' in defaults
  const classesOf = (data: LearnData): readonly number[] => (classifier ? encodeLabels(data.y ?? [], name).classes : [])
  // What a fit says of its features: how many there are and the codes each categorical one had.
  const featuresOf = (
    data: LearnData,
    h: BoostingSettings,
  ): Pick<GradientBoostingParams, 'nFeatures' | 'categories'> => {
    const m = matrixView(data.x, name, { allowNaN: true })
    const categorical = h.categorical ?? []
    return { nFeatures: m.d, ...(categorical.length === 0 ? {} : { categories: categoryCodes(m, categorical) }) }
  }
  // The targets of a fit: the vector the losses read, and the times and events of a survival loss.
  const targetsOf = (
    data: LearnData,
    h: BoostingSettings,
  ): { readonly y: Float64Array; readonly survival?: SurvivalTargets } => {
    const n = rowsOf(data.x)
    if (survivalTarget || isSurvivalLoss(h.loss)) {
      const survival = survivalTargets(data.y ?? [], name, n)
      return { y: survival.time, survival }
    }
    return {
      y: classifier ? Float64Array.from(encodeLabels(data.y ?? [], name).codes) : targetVector(data.y ?? [], name),
    }
  }
  return observable<
    H,
    BoostingState,
    GradientBoostingParams,
    GradientBoostingVerbs,
    BoostingPath,
    EnsembleAnswers,
    BoostingFitChannels,
    BoostingPredictChannels
  >(
    {
      channels: { fit: BOOSTING_FIT, predict: BOOSTING_PREDICT },
      // A tree record per stage is large: the run's header declares it only when it is switched on.
      onRequest: ['boost/trees'],
      name,
      kind: classifier ? 'classifier' : 'regressor',
      defaults,
      update: (hyper, changes) => normalise({ ...hyper, ...changes }),
      hyperSpace: (hyper) => {
        const h = settings(hyper)
        return dict({
          nEstimators: int(1, Math.max(500, h.nEstimators), { default: h.nEstimators, label: 'stages' }),
          learningRate: real(0.01, Math.max(1, h.learningRate), {
            log: true,
            default: h.learningRate,
            label: 'learning rate',
          }),
          maxDepth: int(1, Math.max(8, h.maxDepth), { default: h.maxDepth, label: 'tree depth' }),
          ...(exact
            ? {
                subsample: real(0.1, 1, {
                  label: 'subsample',
                  description: 'The fraction of rows each tree is fitted on (below 1: stochastic gradient boosting).',
                  default: h.subsample,
                }),
                leaves: choice(['friedman', 'newton', 'mean'] as const, { default: h.leaves, label: 'leaf values' }),
              }
            : {}),
          loss: classifier
            ? choice(['log_loss', 'exponential'] as const, { default: h.loss as ClassificationLoss })
            : survivalTarget
              ? choice(['cox', 'aft_normal', 'aft_logistic', 'aft_extreme'] as const, {
                  default: h.loss as SurvivalLoss,
                })
              : choice(['squared_error', 'absolute_error', 'huber', 'quantile', 'poisson'] as const, {
                  default: h.loss as RegressionLoss,
                }),
        })
      },
      algorithm: (data, hyper) => boostingAlgorithm(data, settings(hyper), classifier, name, makeGrower),
      params: (state, data, hyper) => {
        const h = settings(hyper)
        const { survival } = targetsOf(data, h)
        return {
          init: [...state.init],
          stages: state.stages.map((s) => [...s]),
          learningRate: h.learningRate,
          loss: h.loss,
          classes: [...classesOf(data)],
          ...featuresOf(data, h),
          ...(survival === undefined ? {} : { survival: survivalFit(h, survival, state.f) }),
        }
      },
      chain: (p) => boostingChain(p),
      verbs: (p, _h, chain) => boostingVerbs(p, chain),
      maxSteps: (hyper) => settings(hyper).nEstimators,
      contract: (data, hyper): Contract<BoostingState, BoostingPath> => {
        const h = settings(hyper)
        // The fit channels are declared in `channels`; here are the tag of the loss and what is computed from the state
        // when asked for.
        return defineContract({
          'boost/trainLoss': scalar({
            description: 'the loss on the rows the stage was fitted to',
            direction: 'lower',
            quantity: 'objective',
          }),
          'model/stagedPrediction': derived<BoostingState>({
            description:
              'the model’s raw prediction at this stage on given points (args: x, default the training rows)',
            compute: (state, args) => {
              const a = (args ?? {}) as { readonly x?: number[][] }
              const p: GradientBoostingParams = {
                init: [...state.init],
                stages: state.stages.map((s) => [...s]),
                learningRate: h.learningRate,
                loss: h.loss,
                classes: [...classesOf(data)],
                ...featuresOf(data, h),
              }
              return Array.from(rawOf(p, a.x ?? data.x).f)
            },
          }),
        }) as unknown as Contract<BoostingState, BoostingPath>
      },
      projections: {
        'ensemble/stages': (run, data, hyper, state) => {
          const h = settings(hyper)
          const columns = { method: name, scoreName: 'training loss', higherIsBetter: false }
          if (state === undefined)
            return stagesFromRun(run, {
              ...columns,
              weight: 'ensemble/weight',
              train: 'boost/trainLoss',
              valid: 'boost/validLoss',
              target: 'boost/residuals',
            }) as Exposition | undefined
          if (state.stages.length === 0) return undefined
          const w = sampleWeightsOf(data.weights, rowsOf(data.x), name)
          const { y, survival } = targetsOf(data, h)
          const loss = lossSpec(h, y, w, classesOf(data).length, survival)
          const fitted: GradientBoostingParams = {
            init: [...state.init],
            stages: state.stages.map((s) => [...s]),
            learningRate: h.learningRate,
            loss: h.loss,
            classes: [...classesOf(data)],
            ...featuresOf(data, h),
          }
          // Stage t was fitted to the negative gradient at the raw predictions of the stages before it, which the trees
          // give again, so the state need not keep the residuals of every stage.
          const before = stagedRawOf(fitted, data.x, true).slice(0, -1)
          return stagesOf({
            ...columns,
            weights: state.stages.map(() => h.learningRate),
            train: state.trainLoss,
            valid: state.validLoss.length > 0 ? state.validLoss : state.oobLoss,
            targets: before.map((f) => loss.gradient(f, 0)),
          }) as Exposition | undefined
        },
      },
    },
    defaults,
  )
}
