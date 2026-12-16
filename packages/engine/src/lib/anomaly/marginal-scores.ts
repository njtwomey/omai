/**
 * Outlier scores built from the marginal distributions of the features, with no model of how the features go together:
 * the histogram-based outlier score (HBOS, Goldstein and Dengel 2012), which sums minus the log of each feature's
 * normalised histogram height, and the empirical-cumulative-distribution detectors ECOD (Li et al. 2022) and COPOD
 * (Li et al. 2020), which sum minus the log of each feature's left or right tail probability. Each is an estimator of
 * kind `outlier` with the standard verbs, plus the per-feature terms of the score, so a flagged row can be explained
 * feature by feature.
 */

import { OmaiError } from '../base/index.ts'
import {
  type Chain,
  type DirectValue,
  type LearnData,
  matrixView,
  NO_CHANNELS,
  type NoChannels,
  type ObservableDirectEstimator,
  type OutlierAnswers,
  observableEstimator,
} from '../learn/index.ts'
import { bool, dict, int, real } from '../space/index.ts'
import { type BinRule, histogram, histogramBinEdges, skewness } from '../stats/index.ts'
import {
  add,
  cast,
  div,
  fromStorage,
  greaterEqual,
  item,
  lessEqual,
  log,
  logicalAnd,
  max,
  maximum,
  reshape,
  searchsorted,
  sliceAxis,
  sort,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toArray,
  toFlat,
  unique,
  type Value,
  where,
} from '../tensor/index.ts'
import { traceFit } from '../trace/index.ts'
import { chainVerbs, matrix, outlierAnswers } from './_chains.ts'
import { ECOD_PREDICT, type EcodPredictChannels, HBOS_PREDICT, type HbosPredictChannels } from './channels.ts'
import { contaminationThreshold, type OutlierVerbs } from './combine.ts'

/** The data as a float matrix `[n, d]`, checking the feature count when it is known. */
function matrixOf(x: TensorLike, who: string, features?: number): Tensor {
  const m = matrixView(x, who, features === undefined ? {} : { nFeatures: features })
  return fromStorage(m.data, [m.n, m.d], 'float64')
}

/** Column `j` of a matrix as a vector. */
function columnOf(x: Tensor, j: number): Value {
  return reshape(sliceAxis(x, 1, j, j + 1), [-1])
}

/** The scores as a plain array, for the threshold and the verbs. */
function flat(scores: Value): number[] {
  return Array.from(toFlat(scores as Tensor))
}

// ---------------------------------------------------------------------------------------------------------------
// HBOS

/** The hyperparameters of {@link hbos}. */
export interface HbosHyper {
  /** The bins of each feature's histogram: a count or a rule of `histogramBinEdges` (default `'sqrt'`). */
  readonly bins: number | BinRule
  /** Equal-count bins (heights are densities) instead of equal-width bins (default false). */
  readonly dynamic: boolean
  /** The count given to an empty bin and to anything outside the training range, as a fraction of one observation (default 0.5). */
  readonly floor: number
  /** The fraction of training rows flagged, which sets the threshold (default 0.1). */
  readonly contamination: number
}

/** The fitted parameters of {@link hbos}: per feature the bin edges, the heights and the height outside the range. */
export type HbosParams = {
  readonly edges: number[][]
  readonly heights: number[][]
  readonly outside: number[]
  readonly threshold: number
}

/** The verbs of a fitted HBOS detector: the outlier verbs and the score of each feature. */
export interface HbosVerbs extends OutlierVerbs {
  /** The terms of the score `[m, d]`: minus the log of the height of each value's bin. Rows sum to the score. */
  readonly featureScores: (x: TensorLike) => Tensor
}

type HbosTables = Pick<HbosParams, 'edges' | 'heights' | 'outside'>

function hbosTables(x: Tensor, h: HbosHyper): HbosTables {
  const d = x.shape[1] ?? 0
  const edges: number[][] = []
  const heights: number[][] = []
  const outside: number[] = []
  for (let j = 0; j < d; j++) {
    const col = columnOf(x, j)
    let counts: Value
    let cuts: Value
    if (h.dynamic) {
      const k = typeof h.bins === 'number' ? h.bins : (histogramBinEdges(col, { bins: h.bins }).shape[0] ?? 2) - 1
      const distinct = unique(histogramBinEdges(col, { bins: { quantiles: k } })).values
      const hist = (distinct.shape[0] ?? 0) >= 2 ? histogram(col, { bins: distinct }) : histogram(col, { bins: 1 })
      counts = hist.counts
      cuts = hist.edges
    } else {
      const hist = histogram(col, { bins: h.bins })
      counts = hist.counts
      cuts = hist.edges
    }
    const bins = counts.shape[0] ?? 1
    const lo = item(reshape(sliceAxis(cuts, 0, 0, 1), []))
    const hi = item(reshape(sliceAxis(cuts, 0, bins, bins + 1), []))
    const widths = sub(sliceAxis(cuts, 0, 1, bins + 1), sliceAxis(cuts, 0, 0, bins))
    // Static bins weigh their counts, dynamic bins their densities; half an observation is the floor in the same units.
    const mass = h.dynamic ? div(counts, widths) : counts
    const floorMass = h.dynamic ? h.floor / ((hi - lo) / bins) : h.floor
    const top = item(max(mass))
    edges.push(toArray(cuts) as number[])
    heights.push(toArray(div(maximum(mass, floorMass), top)) as number[])
    outside.push(floorMass / top)
  }
  return { edges, heights, outside }
}

function hbosFeatureScores(tables: HbosTables, x: TensorLike): Tensor {
  const matrix = matrixOf(x, 'hbos', tables.edges.length)
  const columns = tables.edges.map((cuts, j) => {
    const z = columnOf(matrix, j)
    const bins = cuts.length - 1
    const bin = searchsorted(sliceAxis(tensor(cuts), 0, 1, bins), z, 'right')
    const height = take(tensor(tables.heights[j] as number[]), bin)
    const lo = cuts[0] as number
    const hi = cuts[bins] as number
    const inside = logicalAnd(greaterEqual(z, lo), lessEqual(z, hi))
    return sub(0, log(where(inside, height, tables.outside[j] as number)))
  })
  return stack(columns, 1) as Tensor
}

/** `hbos` on the observable base. */
export type HbosModel = ObservableDirectEstimator<
  HbosHyper,
  DirectValue<HbosParams, HbosVerbs>,
  OutlierAnswers,
  NoChannels,
  HbosPredictChannels
>

/** The query chain of HBOS: what each feature adds and the sum of it. */
function hbosChain(p: HbosParams): Chain<OutlierAnswers, HbosPredictChannels> {
  return (x, step) => {
    const terms = step('terms', () => hbosFeatureScores(p, x) as Tensor<'float64'>)
    const scores = step('score', () => flat(sum(terms(), 1)))
    return {
      answers: outlierAnswers(step, scores, p.threshold),
      channels: { 'query/contributions': step('query/contributions', () => terms()) },
    }
  }
}

/**
 * The histogram-based outlier score (HBOS, Goldstein and Dengel 2012): a histogram per feature, its heights divided by the
 * tallest bin, and the score of a row is the sum over features of minus the log of the height of the bin its value falls
 * in, so a value in the tallest bin costs nothing and rare values cost a lot. An empty bin or a value outside the training
 * range takes the height of half an observation (`floor`) in the same units. `dynamic` uses equal-count bins and their
 * densities, which resolves a dense core and a long tail better than equal-width bins. The threshold flags the
 * `contamination` fraction of the training rows.
 *
 * @param hyper - Bins (count or rule, default `'sqrt'`), `dynamic`, `floor` and `contamination`.
 * @returns The estimator; a fitted value has `scoreSamples`, `decisionFunction`, `predict` (-1 outlier, 1 inlier) and
 *   `featureScores`.
 * @throws OmaiError with code `value` for a floor or contamination out of range.
 * @reference Goldstein and Dengel (2012), Histogram-based outlier score (HBOS): a fast unsupervised anomaly detection algorithm.
 * @index estimator Histogram-based outlier score: summed log inverse heights of per-feature histograms.
 * @example
 * ```ts
 * import { hbos } from 'omai-engine/anomaly'
 * import { toArray } from 'omai-engine/tensor'
 * const fitted = hbos({ bins: 3, contamination: 0.2 }).fit({ x: [[0], [1], [1], [2], [3]] })
 * toArray(fitted.featureScores([[0.5], [1.5], [9]])) // => [[0.6931471805599453], [0], [1.3862943611198906]]
 * toArray(fitted.predict([[1.5], [9]])) // => [1, -1]
 * ```
 */
export function hbos(hyper: Partial<HbosHyper> = {}): HbosModel {
  const full: HbosHyper = {
    bins: hyper.bins ?? 'sqrt',
    dynamic: hyper.dynamic ?? false,
    floor: hyper.floor ?? 0.5,
    contamination: hyper.contamination ?? 0.1,
  }
  if (!(full.floor > 0)) throw new OmaiError('value', `hbos: floor must be positive, got ${full.floor}`)
  return observableEstimator<HbosHyper, HbosParams, HbosVerbs, OutlierAnswers, NoChannels, HbosPredictChannels>(
    {
      name: 'hbos',
      kind: 'outlier',
      defaults: full,
      channels: { fit: NO_CHANNELS, predict: HBOS_PREDICT },
      hyperSpace: (h) =>
        dict({
          ...(typeof h.bins === 'number' ? { bins: int(2, 200, { default: h.bins }) } : {}),
          dynamic: bool({ default: h.dynamic }),
          floor: real(0.01, 2, { default: h.floor, log: true }),
          contamination: real(0.01, 0.5, { default: h.contamination }),
        }),
      fit: (data: LearnData, h, options): HbosParams =>
        // A closed form: the tape gets the run of the fit and its end.
        traceFit('hbos', options ?? {}, () => {
          const x = matrixOf(data.x, 'hbos')
          const tables = hbosTables(x, h)
          const training = flat(sum(hbosFeatureScores(tables, x), 1))
          return { ...tables, threshold: contaminationThreshold(training, h.contamination) }
        }),
      chain: hbosChain,
      verbs: (p, _h, query): HbosVerbs => ({
        ...chainVerbs(query, p.threshold, p.edges.length),
        featureScores: (x) => query(x).channels['query/contributions'](),
      }),
    },
    full,
  )
}

// ---------------------------------------------------------------------------------------------------------------
// ECOD and COPOD

/** The hyperparameters of {@link ecod}. */
export interface EcodHyper {
  /** The fraction of training rows flagged, which sets the threshold (default 0.1). */
  readonly contamination: number
}

/** The fitted parameters of {@link ecod}: each feature's sorted training values and whether its skewness is negative. */
export type EcodParams = {
  readonly sorted: number[][]
  readonly negativeSkew: boolean[]
  readonly threshold: number
}

/** The three per-feature terms of the ECOD score, each `[m, d]`. */
export interface TailTerms {
  /** Minus the log of the left-tail probability. */
  readonly left: Tensor
  /** Minus the log of the right-tail probability. */
  readonly right: Tensor
  /** The left term for features with negative skewness and the right term for the others. */
  readonly skewed: Tensor
}

/** The verbs of a fitted ECOD or COPOD detector: the outlier verbs and the per-feature terms. */
export interface EcodVerbs extends OutlierVerbs {
  /**
   * The score of each row. With `inSample`, the rows are training rows, already counted in the training sample: the
   * tail probability is `#{X <= z} / n` (the score pyod reports for the data it was fitted on). The default counts a
   * query as one more observation, so passing the training rows without the option counts each of them twice.
   */
  readonly scoreSamples: (x: TensorLike, options?: { readonly inSample?: boolean }) => Tensor
  /** The per-feature terms `[m, d]` of the left, right and skewness-chosen sums; the score is the largest row sum. */
  readonly dimensionalScores: (x: TensorLike) => TailTerms
}

function tailTerms(p: Pick<EcodParams, 'sorted' | 'negativeSkew'>, x: TensorLike, inSample = false): TailTerms {
  const matrix = matrixOf(x, 'ecod', p.sorted.length)
  const left: Value[] = []
  const right: Value[] = []
  const skewed: Value[] = []
  for (const [j, column] of p.sorted.entries()) {
    const n = column.length
    const sorted = tensor(column)
    const z = columnOf(matrix, j)
    // A query counts as one more observation, so a tail probability is at least 1 / (n + 1). A training row is in the
    // sample already; only a row outside it can have an empty tail, which keeps the floor of one.
    const extra = inSample ? 0 : 1
    const atMost = cast(searchsorted(sorted, z, 'right'), 'float64')
    const below = cast(searchsorted(sorted, z, 'left'), 'float64')
    const l = sub(0, log(div(maximum(add(atMost, extra), 1), n + extra)))
    const r = sub(0, log(div(maximum(add(sub(n, below), extra), 1), n + extra)))
    left.push(l)
    right.push(r)
    skewed.push(p.negativeSkew[j] === true ? l : r)
  }
  return { left: stack(left, 1) as Tensor, right: stack(right, 1) as Tensor, skewed: stack(skewed, 1) as Tensor }
}

/** The score of each row from its tail terms: the largest of the three sums over features. */
function largestSum(t: TailTerms): number[] {
  return flat(maximum(maximum(sum(t.left, 1), sum(t.right, 1)), sum(t.skewed, 1)))
}

function ecodScores(p: Pick<EcodParams, 'sorted' | 'negativeSkew'>, x: TensorLike, inSample = false): number[] {
  return largestSum(tailTerms(p, x, inSample))
}

/** The terms of the side that gives each row its score. */
function winningTerms(t: TailTerms): Tensor<'float64'> {
  const sides = [t.left, t.right, t.skewed]
  const sums = sides.map((side) => flat(sum(side, 1)))
  const values = sides.map((side) => flat(side))
  const [rows = 0, features = 0] = t.left.shape
  const out = new Float64Array(rows * features)
  for (let i = 0; i < rows; i++) {
    let best = 0
    for (let s = 1; s < sides.length; s++) if ((sums[s]?.[i] ?? 0) > (sums[best]?.[i] ?? 0)) best = s
    for (let j = 0; j < features; j++) out[i * features + j] = values[best]?.[i * features + j] ?? 0
  }
  return matrix(out, rows, features)
}

/** The options of a query of `ecod`: whether the rows are training rows. */
type EcodQuery = { readonly inSample?: boolean }

/** `ecod` (and `copod`) on the observable base. */
export type EcodModel = ObservableDirectEstimator<
  EcodHyper,
  DirectValue<EcodParams, EcodVerbs>,
  OutlierAnswers,
  NoChannels,
  EcodPredictChannels,
  NoChannels,
  NoChannels,
  EcodQuery
>

/** The query chain of ECOD: the three tail terms of each value and the terms of the sum that is the score. */
function ecodChain(p: EcodParams): Chain<OutlierAnswers, EcodPredictChannels, EcodQuery> {
  return (x, step, options) => {
    const inSample = options?.inSample ?? false
    const terms = step('terms', () => tailTerms(p, x, inSample))
    const scores = step('score', () => largestSum(terms()))
    // `predict` takes no options: a row's side of the threshold is that of its score as a new row.
    const asNew = step('score/new', () => (inSample ? ecodScores(p, x) : scores()))
    return {
      answers: {
        predicted: outlierAnswers(step, asNew, p.threshold).predicted,
        scores: outlierAnswers(step, scores, p.threshold).scores,
      },
      channels: {
        'query/left': step('query/left', () => terms().left as Tensor<'float64'>),
        'query/right': step('query/right', () => terms().right as Tensor<'float64'>),
        'query/skewed': step('query/skewed', () => terms().skewed as Tensor<'float64'>),
        'query/contributions': step('query/contributions', () => winningTerms(terms())),
      },
    }
  }
}

/**
 * ECOD, the empirical-cumulative-distribution outlier detector (Li et al. 2022; COPOD, Li et al. 2020, is the same
 * score): for each feature the left tail probability `(#{X <= z} + 1) / (n + 1)` and the right tail probability
 * `(#{X >= z} + 1) / (n + 1)` of the training sample, the query counting as one more observation. The score is the largest
 * of three sums over features of minus the log of a tail probability: the left tails, the right tails, and for each
 * feature the tail on the side its skewness points away from (the left tail where the training skewness is negative). A
 * row is an outlier when it is extreme in some tail of many features at once. There is no parameter to tune apart from
 * the threshold, which flags the `contamination` fraction of the training rows by their in-sample scores; score the
 * training rows themselves with `scoreSamples(x, { inSample: true })`.
 *
 * @param hyper - The contamination.
 * @returns The estimator; a fitted value has `scoreSamples`, `decisionFunction`, `predict` (-1 outlier, 1 inlier) and
 *   `dimensionalScores`.
 * @throws OmaiError with code `value` for a contamination outside (0, 0.5].
 * @reference Li et al. (2022), ECOD: unsupervised outlier detection using empirical cumulative distribution functions.
 * @index estimator ECOD: outlier score from per-feature empirical tail probabilities.
 * @example
 * ```ts
 * import { ecod } from 'omai-engine/anomaly'
 * import { toArray } from 'omai-engine/tensor'
 * const fitted = ecod().fit({ x: [[0], [1], [2], [3], [4]] })
 * toArray(fitted.scoreSamples([[2], [10]])).map((v) => Math.round(v * 1e4) / 1e4) // => [0.4055, 1.7918]
 * ```
 */
export function ecod(hyper: Partial<EcodHyper> = {}): EcodModel {
  const full: EcodHyper = { contamination: hyper.contamination ?? 0.1 }
  return observableEstimator<
    EcodHyper,
    EcodParams,
    EcodVerbs,
    OutlierAnswers,
    NoChannels,
    EcodPredictChannels,
    EcodQuery
  >(
    {
      name: 'ecod',
      kind: 'outlier',
      defaults: full,
      channels: { fit: NO_CHANNELS, predict: ECOD_PREDICT },
      hyperSpace: (h) => dict({ contamination: real(0.01, 0.5, { default: h.contamination }) }),
      fit: (data: LearnData, h, options): EcodParams =>
        // A closed form: the tape gets the run of the fit and its end.
        traceFit('ecod', options ?? {}, () => {
          const x = matrixOf(data.x, 'ecod')
          const d = x.shape[1] ?? 0
          const columns = Array.from({ length: d }, (_, j) => columnOf(x, j))
          const sorted = columns.map((c) => toArray(sort(c)) as number[])
          const negativeSkew = columns.map((c) => skewness(c) < 0)
          const shape = { sorted, negativeSkew }
          return { ...shape, threshold: contaminationThreshold(ecodScores(shape, x, true), h.contamination) }
        }),
      chain: ecodChain,
      verbs: (p, _h, query): EcodVerbs => ({
        ...chainVerbs(query, p.threshold, p.sorted.length),
        scoreSamples: (x, options) => query(x, options).answers.scores(),
        dimensionalScores: (x) => {
          const { channels } = query(x)
          return {
            left: channels['query/left'](),
            right: channels['query/right'](),
            skewed: channels['query/skewed'](),
          }
        },
      }),
    },
    full,
  )
}

/**
 * COPOD: the same score as {@link ecod}, under the name of the earlier paper (Li et al. 2020).
 *
 * @index estimator COPOD outlier detection (the ECOD score).
 */
export const copod: typeof ecod = ecod
