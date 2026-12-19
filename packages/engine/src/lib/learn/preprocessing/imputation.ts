/**
 * Missing-value imputation, scikit-learn style: missing-value indicators, the simple imputer (mean, median, most
 * frequent or a constant), k-nearest-neighbour imputation with NaN-aware distances, and iterative imputation by chained
 * equations, which regresses each incomplete feature on the others over several rounds.
 */

import { type Json, OmaiError, range } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import { defineEstimator, NOTHING_TO_OBSERVE } from '../../estimator/bases/defined.ts'
import { NO_CHANNELS, type NoChannels, type TransformerAnswers } from '../../estimator/bases/observable.ts'
import {
  type DirectValue,
  type ObservableDirectEstimator,
  observableEstimator,
} from '../../estimator/bases/observable-direct.ts'
import {
  type Estimator,
  type FitOptions,
  type Holding,
  holding,
  type LearnData,
  requireVerb,
} from '../../estimator/estimator.ts'
import { fitRunOptions } from '../../estimator/explained.ts'
import { innerFitOptions } from '../../estimator/members.ts'
import { checkOptions } from '../../estimator/options.ts'
import { type SteppedEstimator, steppedEstimator, timedSteps } from '../../estimator/stepped.ts'
import {
  columnOf,
  fromView,
  hstackViews,
  type MatrixView,
  matrixView,
  takeColumns,
  takeRows,
  targetVector,
} from '../../estimator/validation.ts'
import { solve } from '../../numerics/linalg/index.ts'
import { foldIn, type Key, permutation, uniform } from '../../random/index.ts'
import { choice, dict, int, type Space } from '../../space/index.ts'
import { quantile } from '../../stats/index.ts'
import {
  abs,
  cast,
  fromStorage,
  full,
  item,
  logicalNot,
  max,
  maximum,
  mean,
  minimum,
  nonzero,
  primalOf,
  reshape,
  scatter,
  sliceAxis,
  stack,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  where,
} from '../../tensor/index.ts'
import { type Algorithm, channels, runAlgorithm } from '../../trace/index.ts'
import { inputNames, present } from '../_shared.ts'
import {
  ITERATIVE_IMPUTER_FIT,
  ITERATIVE_IMPUTER_PREDICT,
  type IterativeImputerFitChannels,
  type IterativeImputerPredictChannels,
  KNN_IMPUTER_PREDICT,
  type KnnImputerPredictChannels,
  MISSING_PREDICT,
  type MissingPredictChannels,
} from './channels.ts'

/** The verbs of a fitted imputer. */
export interface ImputerVerbs {
  readonly transform: (x: TensorLike) => Tensor
  readonly nFeaturesIn: number
  readonly featureNamesOut: (input?: readonly string[]) => string[]
}

function isMissing(v: number, marker: number): boolean {
  return Number.isNaN(marker) ? Number.isNaN(v) : v === marker
}

/**
 * The view with its `rows` of feature `j` replaced by the predictions `values`, kept within `[lo, hi]`. A regressor of a
 * single target may answer `[rows]` or a column `[rows, 1]` (reduced-rank regression does), so the answer is flattened.
 */
function withFeature(
  view: MatrixView,
  rows: readonly number[],
  j: number,
  values: TensorLike,
  lo: number,
  hi: number,
): MatrixView {
  const places = stack([tensor([...rows], { dtype: 'int32' }), full([rows.length], j, { dtype: 'int32' })], 1)
  const clipped = minimum(maximum(reshape(values, [rows.length]), lo), hi)
  return matrixView(primalOf(scatter(fromView(view), places, clipped)) as Tensor, 'iterativeImputer', {
    allowNaN: true,
  })
}

/**
 * An imputer with typed observables: `H` its hyperparameters, `P` its parameters, `Q` what a query reports, `F` what
 * a fit reports and `V` its verbs. Nothing is recorded unless switched on.
 */
export type ImputerEstimator<
  H extends object,
  P extends Json,
  Q,
  F = NoChannels,
  V extends ImputerVerbs = ImputerVerbs,
> = ObservableDirectEstimator<H & Readonly<Record<string, unknown>>, DirectValue<P, V>, TransformerAnswers, F, Q>

/** Hyperparameters of {@link missingIndicator}. */
export interface MissingIndicatorHyper {
  /** Indicate only the features with missing values in fit (default), or all features. */
  readonly features: 'missing-only' | 'all'
  /** The value that marks a missing entry (default NaN). */
  readonly missingValues: number
  /** Raise when transform finds missing values in a feature that had none in fit (default true). */
  readonly errorOnNew: boolean
}

/** Parameters of a fitted missing indicator. */
export type MissingIndicatorParams = { readonly features: number[]; readonly nFeatures: number }

function missingColumns(m: MatrixView, marker: number): number[] {
  const out: number[] = []
  for (let j = 0; j < m.d; j++) {
    for (let i = 0; i < m.n; i++) {
      if (isMissing(m.data[i * m.d + j] ?? 0, marker)) {
        out.push(j)
        break
      }
    }
  }
  return out
}

/** Which entries of the rows are missing `[rows, features]`. */
function missingMask(m: MatrixView, marker: number): Tensor<'bool'> {
  return fromStorage(
    Uint8Array.from(m.data, (v) => (isMissing(v, marker) ? 1 : 0)),
    [m.n, m.d],
    'bool',
  ) as Tensor<'bool'>
}

function indicatorView(m: MatrixView, features: readonly number[], marker: number): MatrixView {
  const out = new Float64Array(m.n * features.length)
  for (let i = 0; i < m.n; i++) {
    features.forEach((j, c) => {
      out[i * features.length + c] = isMissing(m.data[i * m.d + j] ?? 0, marker) ? 1 : 0
    })
  }
  return { n: m.n, d: features.length, data: out }
}

/**
 * Binary indicators of missing entries (sklearn.impute.MissingIndicator), for the features that had missing values in
 * fit (or all).
 *
 * @param hyper - features, missingValues and errorOnNew.
 * @returns The estimator.
 * @throws OmaiError with code `value` in transform for missing values in a new feature when `errorOnNew`.
 * @index estimator Binary indicators of missing entries.
 * @example
 * ```ts
 * import { missingIndicator } from 'omai-engine/learn/preprocessing'
 * import { toArray } from 'omai-engine/tensor'
 * const m = missingIndicator().fit({ x: [[1, NaN], [2, 3]] })
 * toArray(m.transform([[NaN, NaN], [1, 2]])) // => throws value
 * toArray(m.transform([[1, NaN], [1, 2]])) // => [[1], [0]]
 * ```
 */
export function missingIndicator(
  hyper: Partial<MissingIndicatorHyper> = {},
): ImputerEstimator<MissingIndicatorHyper, MissingIndicatorParams, MissingPredictChannels> {
  checkOptions('missing-indicator', hyper, {
    features: ['all', 'missing-only'],
    missingValues: 'number',
    errorOnNew: 'boolean',
  })
  const chosen = {
    features: hyper.features ?? 'missing-only',
    missingValues: hyper.missingValues ?? Number.NaN,
    errorOnNew: hyper.errorOnNew ?? true,
  } as MissingIndicatorHyper & Readonly<Record<string, unknown>>
  return observableEstimator<
    MissingIndicatorHyper & Readonly<Record<string, unknown>>,
    MissingIndicatorParams,
    ImputerVerbs,
    TransformerAnswers,
    NoChannels,
    MissingPredictChannels
  >(
    {
      name: 'missing-indicator',
      kind: 'transformer',
      defaults: chosen,
      channels: { fit: NO_CHANNELS, predict: MISSING_PREDICT },
      fit: (data, h) => {
        const m = matrixView(data.x, 'missingIndicator', { allowNaN: true })
        const features =
          h.features === 'all' ? Array.from({ length: m.d }, (_, j) => j) : missingColumns(m, h.missingValues)
        return { features, nFeatures: m.d }
      },
      chain: (p, h) => (x, step) => {
        const rows = step('rows', () => matrixView(x, 'missingIndicator', { allowNaN: true, nFeatures: p.nFeatures }))
        const transformed = step('transformed', () => {
          const m = rows()
          if (h.errorOnNew && h.features === 'missing-only') {
            const known = new Set(p.features)
            const fresh = missingColumns(m, h.missingValues).filter((j) => !known.has(j))
            if (fresh.length > 0) {
              throw new OmaiError(
                'value',
                `missingIndicator: features ${fresh.join(', ')} have missing values only in transform`,
              )
            }
          }
          return fromView(indicatorView(m, p.features, h.missingValues))
        })
        return {
          answers: { transformed },
          channels: { 'query/missing': step('query/missing', () => missingMask(rows(), h.missingValues)) },
        }
      },
      verbs: (p, _h, chain) => ({
        nFeaturesIn: p.nFeatures,
        transform: (x) => chain(x).answers.transformed(),
        featureNamesOut: (input) => {
          const names = inputNames(p.nFeatures, input, 'missingIndicator')
          return p.features.map((j) => `missingindicator_${names[j]}`)
        },
      }),
    },
    chosen,
  )
}

/** Hyperparameters of {@link simpleImputer}. */
export interface SimpleImputerHyper {
  readonly strategy: 'mean' | 'median' | 'most_frequent' | 'constant'
  /** The value for `'constant'` (default 0). */
  readonly fillValue: number
  /** The value that marks a missing entry (default NaN). */
  readonly missingValues: number
  /** Append missing indicators of the features with missing values in fit (default false). */
  readonly addIndicator: boolean
  /** Keep features with no observed values (filled with 0, or `fillValue`) instead of dropping them (default false). */
  readonly keepEmptyFeatures: boolean
}

/** Parameters of a fitted simple imputer. */
export type SimpleImputerParams = {
  /** The fill value of each feature (null for an empty feature that is dropped). */
  readonly statistics: (number | null)[]
  /** Features with missing values in fit (indicated when `addIndicator`). */
  readonly indicated: number[]
}

function statistic(values: Float64Array, strategy: SimpleImputerHyper['strategy'], fill: number): number {
  if (strategy === 'constant') return fill
  if (values.length === 0) return Number.NaN
  if (strategy === 'mean') return values.reduce((a, b) => a + b, 0) / values.length
  if (strategy === 'median') return quantile(values, 0.5)
  const counts = new Map<number, number>()
  for (const v of values) counts.set(v, (counts.get(v) ?? 0) + 1)
  let best = Number.NaN
  let bestCount = 0
  for (const [v, c] of counts) if (c > bestCount || (c === bestCount && v < best)) [best, bestCount] = [v, c]
  return best
}

/**
 * Fill missing values with a per-feature statistic (sklearn.impute.SimpleImputer): the mean, median, most frequent
 * value (smallest on ties) or a constant. Features never observed in fit are dropped (or kept and filled with 0);
 * `addIndicator` appends indicators, and with them `inverseTransform` restores the missing entries.
 *
 * @param hyper - strategy (default `'mean'`), fillValue, missingValues, addIndicator and keepEmptyFeatures.
 * @returns The estimator.
 * @concept imputation
 * @index estimator Fill missing values by mean, median or most frequent.
 * @example
 * ```ts
 * import { simpleImputer } from 'omai-engine/learn/preprocessing'
 * import { toArray } from 'omai-engine/tensor'
 * const s = simpleImputer().fit({ x: [[1, 2], [NaN, 4], [3, NaN]] })
 * toArray(s.transform([[NaN, NaN]])) // => [[2, 3]]
 * toArray(simpleImputer({ strategy: 'most_frequent' }).fit({ x: [[1], [2], [2]] }).transform([[NaN]])) // => [[2]]
 * ```
 */
export function simpleImputer(
  hyper: Partial<SimpleImputerHyper> = {},
): ImputerEstimator<
  SimpleImputerHyper,
  SimpleImputerParams,
  MissingPredictChannels,
  NoChannels,
  ImputerVerbs & { readonly inverseTransform: (x: TensorLike) => Tensor }
> {
  checkOptions('simple-imputer', hyper, {
    strategy: ['mean', 'median', 'constant', 'most_frequent'],
    fillValue: 'number',
    missingValues: 'number',
    addIndicator: 'boolean',
    keepEmptyFeatures: 'boolean',
  })
  const chosen = {
    strategy: hyper.strategy ?? 'mean',
    fillValue: hyper.fillValue ?? 0,
    missingValues: hyper.missingValues ?? Number.NaN,
    addIndicator: hyper.addIndicator ?? false,
    keepEmptyFeatures: hyper.keepEmptyFeatures ?? false,
  } as SimpleImputerHyper & Readonly<Record<string, unknown>>
  return observableEstimator<
    SimpleImputerHyper & Readonly<Record<string, unknown>>,
    SimpleImputerParams,
    ImputerVerbs & { readonly inverseTransform: (x: TensorLike) => Tensor },
    TransformerAnswers,
    NoChannels,
    MissingPredictChannels
  >(
    {
      name: 'simple-imputer',
      kind: 'transformer',
      defaults: chosen,
      channels: { fit: NO_CHANNELS, predict: MISSING_PREDICT },
      hyperSpace: (): Space => dict({ strategy: choice(['mean', 'median', 'most_frequent']) }),
      fit: (data, h) => {
        const m = matrixView(data.x, 'simpleImputer', { allowNaN: true })
        const statistics: (number | null)[] = []
        for (let j = 0; j < m.d; j++) {
          const col = columnOf(m, j)
          const observed = Number.isNaN(h.missingValues) ? present(col) : col.filter((v) => v !== h.missingValues)
          const s = statistic(observed, h.strategy, h.fillValue)
          statistics.push(Number.isNaN(s) ? (h.keepEmptyFeatures ? 0 : null) : s)
        }
        return { statistics, indicated: h.addIndicator ? missingColumns(m, h.missingValues) : [] }
      },
      chain: (p, h) => {
        const d = p.statistics.length
        const kept = p.statistics.flatMap((s, j) => (s === null ? [] : [j]))
        return (x, step) => {
          const rows = step('rows', () => matrixView(x, 'simpleImputer', { allowNaN: true, nFeatures: d }))
          const transformed = step('transformed', () => {
            const m = rows()
            const filled = new Float64Array(m.data.length)
            for (let i = 0; i < m.data.length; i++) {
              const v = m.data[i] ?? 0
              filled[i] = isMissing(v, h.missingValues) ? (p.statistics[i % d] ?? Number.NaN) : v
            }
            const out = takeColumns({ n: m.n, d, data: filled }, kept)
            return fromView(h.addIndicator ? hstackViews([out, indicatorView(m, p.indicated, h.missingValues)]) : out)
          })
          return {
            answers: { transformed },
            channels: { 'query/missing': step('query/missing', () => missingMask(rows(), h.missingValues)) },
          }
        }
      },
      verbs: (p, h, chain) => {
        const d = p.statistics.length
        const kept = p.statistics.flatMap((s, j) => (s === null ? [] : [j]))
        return {
          nFeaturesIn: d,
          transform: (x) => chain(x).answers.transformed(),
          inverseTransform: (x) => {
            if (!h.addIndicator) throw new OmaiError('value', 'simpleImputer: inverseTransform needs addIndicator')
            const width = kept.length + p.indicated.length
            const m = matrixView(x, 'simpleImputer', { nFeatures: width })
            const out = new Float64Array(m.n * d).fill(Number.NaN)
            for (let i = 0; i < m.n; i++) {
              kept.forEach((j, c) => {
                out[i * d + j] = m.data[i * width + c] ?? 0
              })
              p.indicated.forEach((j, c) => {
                if ((m.data[i * width + kept.length + c] ?? 0) === 1) out[i * d + j] = h.missingValues
              })
            }
            return fromStorage(out, [m.n, d], 'float64')
          },
          featureNamesOut: (input) => {
            const names = inputNames(d, input, 'simpleImputer')
            return [
              ...kept.map((j) => names[j] ?? ''),
              ...(h.addIndicator ? p.indicated.map((j) => `missingindicator_${names[j]}`) : []),
            ]
          },
        }
      },
    },
    chosen,
  )
}

/** Hyperparameters of {@link knnImputer}. */
export interface KnnImputerHyper {
  /** Neighbours averaged (default 5). */
  readonly nNeighbors: number
  /** Equal weights or inverse-distance weights. */
  readonly weights: 'uniform' | 'distance'
  readonly missingValues: number
  readonly addIndicator: boolean
  readonly keepEmptyFeatures: boolean
}

/** Parameters of a fitted k-NN imputer: the training rows (missing values as null). */
export type KnnImputerParams = { readonly rows: (number | null)[][]; readonly indicated: number[] }

/** sklearn's nan_euclidean distance: sqrt(d / present * sum over coordinates present in both). */
function nanEuclidean(a: ArrayLike<number>, b: ArrayLike<number>, d: number): number {
  let s = 0
  let k = 0
  for (let j = 0; j < d; j++) {
    const u = a[j] ?? Number.NaN
    const v = b[j] ?? Number.NaN
    if (Number.isNaN(u) || Number.isNaN(v)) continue
    s += (u - v) ** 2
    k++
  }
  return k === 0 ? Number.NaN : Math.sqrt((d / k) * s)
}

/**
 * Fill each missing entry from the k nearest training rows that observe that feature (sklearn.impute.KNNImputer):
 * distances are NaN-Euclidean over the coordinates both rows observe, rescaled by the fraction observed; the value is
 * the (inverse-distance weighted) mean of the donors; with no usable distance, the feature's mean.
 *
 * @param hyper - nNeighbors (default 5), weights, missingValues, addIndicator and keepEmptyFeatures.
 * @returns The estimator.
 * @index estimator Impute missing values from the nearest rows.
 * @example
 * ```ts
 * import { knnImputer } from 'omai-engine/learn/preprocessing'
 * import { toArray } from 'omai-engine/tensor'
 * const k = knnImputer({ nNeighbors: 2 }).fit({ x: [[0, 0], [1, 10], [2, 20], [9, 90]] })
 * toArray(k.transform([[1.4, NaN]])) // => [[1.4, 15]]
 * ```
 */
export function knnImputer(
  hyper: Partial<KnnImputerHyper> = {},
): ImputerEstimator<KnnImputerHyper, KnnImputerParams, KnnImputerPredictChannels> {
  checkOptions('knn-imputer', hyper, {
    nNeighbors: 'number',
    weights: ['uniform', 'distance'],
    missingValues: 'number',
    addIndicator: 'boolean',
    keepEmptyFeatures: 'boolean',
  })
  const chosen = {
    nNeighbors: hyper.nNeighbors ?? 5,
    weights: hyper.weights ?? 'uniform',
    missingValues: hyper.missingValues ?? Number.NaN,
    addIndicator: hyper.addIndicator ?? false,
    keepEmptyFeatures: hyper.keepEmptyFeatures ?? false,
  } as KnnImputerHyper & Readonly<Record<string, unknown>>
  return observableEstimator<
    KnnImputerHyper & Readonly<Record<string, unknown>>,
    KnnImputerParams,
    ImputerVerbs,
    TransformerAnswers,
    NoChannels,
    KnnImputerPredictChannels
  >(
    {
      name: 'knn-imputer',
      kind: 'transformer',
      defaults: chosen,
      channels: { fit: NO_CHANNELS, predict: KNN_IMPUTER_PREDICT },
      hyperSpace: (): Space => dict({ nNeighbors: int(1, 30), weights: choice(['uniform', 'distance']) }),
      fit: (data, h) => {
        const m = matrixView(data.x, 'knnImputer', { allowNaN: true })
        const rows = Array.from({ length: m.n }, (_, i) =>
          Array.from(m.data.subarray(i * m.d, (i + 1) * m.d), (v) => (isMissing(v, h.missingValues) ? null : v)),
        )
        return { rows, indicated: h.addIndicator ? missingColumns(m, h.missingValues) : [] }
      },
      chain: (p, h) => {
        const d = p.rows[0]?.length ?? 0
        const fit = p.rows.map((r) => Float64Array.from(r, (v) => (v === null ? Number.NaN : v)))
        const valid = Array.from({ length: d }, (_, j) => fit.some((r) => !Number.isNaN(r[j] ?? Number.NaN)))
        const means = Array.from({ length: d }, (_, j) => {
          const v = present(Float64Array.from(fit, (r) => r[j] ?? Number.NaN))
          return v.length === 0 ? 0 : v.reduce((a, b) => a + b, 0) / v.length
        })
        const kept = keptColumns(p.rows, h.keepEmptyFeatures)
        const slots = Math.min(h.nNeighbors, fit.length)
        const impute = (m: MatrixView): { readonly transformed: Tensor; readonly neighbours: Int32Array } => {
          const neighbours = new Int32Array(m.n * d * slots).fill(-1)
          const raw = Float64Array.from(m.data, (v) => (isMissing(v, h.missingValues) ? Number.NaN : v))
          const out = Float64Array.from(raw)
          for (let i = 0; i < m.n; i++) {
            const row = raw.subarray(i * d, (i + 1) * d)
            if (!row.some(Number.isNaN)) continue
            const dist = fit.map((f) => nanEuclidean(row, f, d))
            for (let j = 0; j < d; j++) {
              if (!Number.isNaN(row[j] ?? 0)) continue
              if (!valid[j]) {
                out[i * d + j] = 0
                continue
              }
              const donors = fit.flatMap((f, t) => (Number.isNaN(f[j] ?? Number.NaN) ? [] : [t]))
              if (donors.every((t) => Number.isNaN(dist[t] ?? Number.NaN))) {
                out[i * d + j] = means[j] ?? 0
                continue
              }
              const k = Math.min(h.nNeighbors, donors.length)
              const nearest = donors
                .map((t) => ({ t, dd: dist[t] ?? Number.NaN }))
                .sort((a, b) => (Number.isNaN(a.dd) ? 1 : Number.isNaN(b.dd) ? -1 : a.dd - b.dd || a.t - b.t))
                .slice(0, k)
              nearest.forEach((e, r) => {
                if (!Number.isNaN(e.dd)) neighbours[(i * d + j) * slots + r] = e.t
              })
              const anyZero = nearest.some((e) => e.dd === 0)
              let sw = 0
              let s = 0
              for (const e of nearest) {
                const w = Number.isNaN(e.dd)
                  ? 0
                  : h.weights === 'uniform'
                    ? 1
                    : anyZero
                      ? e.dd === 0
                        ? 1
                        : 0
                      : 1 / e.dd
                sw += w
                s += w * (fit[e.t]?.[j] ?? 0)
              }
              out[i * d + j] = s / sw
            }
          }
          const imputed = takeColumns({ n: m.n, d, data: out }, kept)
          const transformed = fromView(
            h.addIndicator ? hstackViews([imputed, indicatorView(m, p.indicated, h.missingValues)]) : imputed,
          )
          return { transformed, neighbours }
        }
        return (x, step) => {
          const rows = step('rows', () => matrixView(x, 'knnImputer', { allowNaN: true, nFeatures: d }))
          const imputed = step('imputed', () => impute(rows()))
          return {
            answers: { transformed: step('transformed', () => imputed().transformed) },
            channels: {
              'query/missing': step('query/missing', () => missingMask(rows(), h.missingValues)),
              'query/neighbours': step(
                'query/neighbours',
                () => fromStorage(imputed().neighbours, [rows().n, d, slots], 'int32') as Tensor<'int32'>,
              ),
            },
          }
        }
      },
      verbs: (p, h, chain) => {
        const d = p.rows[0]?.length ?? 0
        const kept = keptColumns(p.rows, h.keepEmptyFeatures)
        return {
          nFeaturesIn: d,
          transform: (x) => chain(x).answers.transformed(),
          featureNamesOut: (input) => {
            const names = inputNames(d, input, 'knnImputer')
            return [
              ...kept.map((j) => names[j] ?? ''),
              ...(h.addIndicator ? p.indicated.map((j) => `missingindicator_${names[j]}`) : []),
            ]
          },
        }
      },
    },
    chosen,
  )
}

/** The columns a nearest-neighbour imputer returns: those with a value in some fitted row, or all of them. */
function keptColumns(rows: readonly (readonly (number | null)[])[], keepEmpty: boolean): number[] {
  return Array.from({ length: rows[0]?.length ?? 0 }, (_, j) => j).filter(
    (j) => keepEmpty || rows.some((r) => !Number.isNaN(r[j] ?? Number.NaN)),
  )
}

// The regressor iterativeImputer uses by default: ridge regression with intercept, in closed form.
function ridgeImputationModel(alpha = 1): Estimator {
  return defineEstimator(
    {
      name: 'imputation-ridge',
      kind: 'regressor',
      channels: NOTHING_TO_OBSERVE,
      fit: (data) => {
        const m = matrixView(data.x, 'imputationRidge')
        const y = targetVector(data.y ?? [], 'imputationRidge', m.n)
        const xm = Array.from({ length: m.d }, (_, j) => columnOf(m, j).reduce((a, b) => a + b, 0) / m.n)
        const ym = y.reduce((a, b) => a + b, 0) / m.n
        const g = new Float64Array(m.d * m.d)
        const b = new Float64Array(m.d)
        for (let i = 0; i < m.n; i++) {
          for (let j = 0; j < m.d; j++) {
            const xj = (m.data[i * m.d + j] ?? 0) - (xm[j] ?? 0)
            b[j] = (b[j] ?? 0) + xj * ((y[i] ?? 0) - ym)
            for (let k = 0; k < m.d; k++)
              g[j * m.d + k] = (g[j * m.d + k] ?? 0) + xj * ((m.data[i * m.d + k] ?? 0) - (xm[k] ?? 0))
          }
        }
        for (let j = 0; j < m.d; j++) g[j * m.d + j] = (g[j * m.d + j] ?? 0) + alpha
        const coef = toFlat(solve(fromStorage(g, [m.d, m.d], 'float64'), fromStorage(b, [m.d], 'float64')))
        return { coef, intercept: ym - coef.reduce((s, c, j) => s + c * (xm[j] ?? 0), 0) }
      },
      methods: (p: { readonly coef: number[]; readonly intercept: number }) => ({
        predict: (x: TensorLike): Tensor => {
          const m = matrixView(x, 'imputationRidge')
          return fromStorage(
            Float64Array.from({ length: m.n }, (_, i) =>
              p.coef.reduce((s, c, j) => s + c * (m.data[i * m.d + j] ?? 0), p.intercept),
            ),
            [m.n],
            'float64',
          )
        },
      }),
    },
    { alpha },
  )
}

// Chained equations set up over the data: the first fill, the rounds and what they make. The fit runs the rounds and a
// session steps them.
function imputerLoop(
  data: LearnData,
  h: IterativeImputerHyper,
  options: FitOptions,
): {
  readonly algorithm: Algorithm<ImputerState>
  /** Whether there is anything for a round to do. */
  readonly rounds: boolean
  readonly key: Key
  params(state: ImputerState): IterativeImputerParams
} {
  const raw = matrixView(data.x, 'iterativeImputer', { allowNaN: true })
  const initialEst = simpleImputer({ strategy: h.initialStrategy, missingValues: h.missingValues })
  const initial = initialEst.fit({ x: fromView(raw) })
  const kept = initial.params.statistics.flatMap((s, j) => (s === null ? [] : [j]))
  const indicated = h.addIndicator ? missingColumns(raw, h.missingValues) : []
  const x = takeColumns(raw, kept)
  const mask = missingMask(x, h.missingValues)
  const filled = matrixView(initial.transform(fromView(raw)), 'iterativeImputer')
  const key = resolveKey(options, 'iterativeImputer')
  const d = x.d
  const missingCount = item(sum(cast(mask, 'float64')))
  // The share of the rows missing each feature.
  const frac = toFlat(mean(cast(mask, 'float64'), 0))
  const order = (round: number): number[] => {
    const idx = range(d).filter((j) => !h.skipComplete || (frac[j] ?? 0) > 0)
    const nSkip = d - idx.length
    const asc = range(d)
      .sort((a, b) => (frac[a] ?? 0) - (frac[b] ?? 0) || a - b)
      .slice(nSkip)
    if (h.imputationOrder === 'roman') return idx
    if (h.imputationOrder === 'arabic') return idx.reverse()
    if (h.imputationOrder === 'ascending') return asc
    if (h.imputationOrder === 'descending') return asc.reverse()
    return toFlat(permutation(foldIn(key, round), idx.length)).map((r) => idx[r] ?? 0)
  }
  // The largest value that is not missing.
  const observedMax = x.data.length === 0 ? 0 : item(max(where(mask, 0, abs(fromView(x)))))
  const tol = h.tol * observedMax
  const weights = h.nNearestFeatures === undefined || h.nNearestFeatures >= d - 1 ? undefined : absCorrelations(filled)
  const anyMissing = missingCount > 0
  const imputeRound = (
    current: MatrixView,
    round: number,
    parent: FitOptions['parent'],
  ): { readonly filled: MatrixView; readonly steps: readonly ImputationStep[] } => {
    let cur = current
    const steps: ImputationStep[] = []
    for (const j of order(round)) {
      const others = range(d).filter((k) => k !== j)
      const predictors =
        weights === undefined || h.nNearestFeatures === undefined
          ? others
          : drawPredictors(weights, j, h.nNearestFeatures, foldIn(foldIn(key, 1000 + round), j))
      const gaps = reshape(sliceAxis(mask, 1, j, j + 1), [x.n])
      const missingRows = toFlat(nonzero(gaps)[0] as Tensor)
      const observedRows = toFlat(nonzero(logicalNot(gaps))[0] as Tensor)
      const xp = takeColumns(cur, predictors)
      const target = takeColumns(takeRows(cur, observedRows), [j])
      const fitted = h.estimator.fit(
        { x: fromView(takeRows(xp, observedRows)), y: toFlat(fromView(target)) },
        innerFitOptions(options, foldIn(foldIn(key, round), j), parent),
      )
      steps.push({ feature: j, predictors, params: fitted.params })
      if (missingRows.length === 0) continue
      const pred = requireVerb(fitted, 'predict', 'iterativeImputer')(fromView(takeRows(xp, missingRows)))
      cur = withFeature(cur, missingRows, j, pred, h.minValue, h.maxValue)
    }
    return { filled: cur, steps }
  }
  const rounds = anyMissing && d > 1 && h.maxIterations > 0 && missingCount < x.n * d
  // Each round regresses every feature on the others; stop when the largest row sum of changes is below tol.
  const algorithm: Algorithm<ImputerState> = {
    name: 'iterative-imputer',
    config: { features: d, maxIterations: h.maxIterations, order: h.imputationOrder },
    schema: channels({
      metrics: {
        change: {
          description: 'the largest row sum of absolute changes in the round',
          direction: 'lower',
          quantity: 'change',
        },
      },
    }),
    init: () => ({ filled, round: 0, change: Number.POSITIVE_INFINITY, steps: [] }),
    step: (st, ctx) => {
      const next = imputeRound(st.filled, st.round + 1, ctx.run)
      let change = 0
      for (let i = 0; i < x.n; i++) {
        let rowSum = 0
        for (let j = 0; j < d; j++)
          rowSum += Math.abs((next.filled.data[i * d + j] ?? 0) - (st.filled.data[i * d + j] ?? 0))
        change = Math.max(change, rowSum)
      }
      return { filled: next.filled, round: st.round + 1, change, steps: [...st.steps, ...next.steps] }
    },
    done: (st) => (!rounds ? 'completed' : st.change < tol ? 'converged' : undefined),
    reason: (_st, _t, status) =>
      !rounds
        ? 'no feature has a value to impute from the others'
        : status === 'converged'
          ? 'the imputed values stopped changing'
          : undefined,
    observe: (st) => ({ metrics: Number.isFinite(st.change) ? { change: st.change } : {} }),
  }
  return {
    algorithm,
    rounds,
    key,
    params: (st) => ({
      initial: initial.params,
      steps: [...st.steps],
      nIter: st.round,
      kept,
      indicated,
      nFeatures: raw.d,
    }),
  }
}

/** The fill after a round, the rounds done, the change of the last one and every regressor fitted. */
type ImputerState = {
  readonly filled: MatrixView
  readonly round: number
  readonly change: number
  readonly steps: readonly ImputationStep[]
}

/** Hyperparameters of {@link iterativeImputer}. */
export interface IterativeImputerHyper {
  /** The regressor fitted per feature (default ridge regression, alpha 1). */
  readonly estimator: Estimator
  /** Rounds over the features (default 10). */
  readonly maxIterations: number
  /** Stop when the largest row sum of absolute changes falls below tol times the largest observed magnitude. */
  readonly tol: number
  readonly initialStrategy: 'mean' | 'median' | 'most_frequent' | 'constant'
  /** The order features are imputed in each round. */
  readonly imputationOrder: 'ascending' | 'descending' | 'roman' | 'arabic' | 'random'
  /** Skip features with no missing values in fit (default false: they are still modelled). */
  readonly skipComplete: boolean
  /** Use only this many other features as predictors, drawn by absolute correlation (default all). */
  readonly nNearestFeatures?: number
  /** Clip imputed values to these bounds. */
  readonly minValue: number
  readonly maxValue: number
  readonly missingValues: number
  readonly addIndicator: boolean
}

/** One step of a fitted iterative imputation: a feature, its predictors and the fitted regressor's parameters. */
export type ImputationStep = { readonly feature: number; readonly predictors: number[]; readonly params: Json }

/** Parameters of a fitted iterative imputer. */
export type IterativeImputerParams = {
  readonly initial: SimpleImputerParams
  readonly steps: ImputationStep[]
  readonly nIter: number
  readonly kept: number[]
  readonly indicated: number[]
  readonly nFeatures: number
}

/**
 * Multivariate imputation by chained equations (sklearn.impute.IterativeImputer): start from a simple imputation, then
 * for a number of rounds regress each feature with missing values on the others (fitted on the rows where it is
 * observed) and replace its missing entries by the predictions, until the imputations stop changing. `transform`
 * replays the fitted sequence of regressors on new data.
 *
 * @param hyper - estimator, maxIterations (default 10), tol (default 1e-3), initialStrategy, imputationOrder and limits.
 * @returns The estimator.
 * @index estimator Impute missing values by chained equations.
 * @example
 * ```ts
 * import { iterativeImputer } from 'omai-engine/learn/preprocessing'
 * import { toArray } from 'omai-engine/tensor'
 * const x = [[1, 2], [2, 4], [3, 6], [4, 8], [5, NaN]]
 * const f = iterativeImputer().fit({ x })
 * // The ridge regressor shrinks the slope a little: the fill is near, but below, 12.
 * const filled = toArray(f.transform([[6, NaN]]))[0][1]
 * filled > 10 && filled < 12 // => true
 * ```
 */
export function iterativeImputer<E extends Estimator = Estimator>(
  hyper: Partial<IterativeImputerHyper> & { readonly estimator?: E } = {},
): Holding<
  SteppedEstimator<
    IterativeImputerHyper & Readonly<Record<string, unknown>>,
    IterativeImputerParams,
    ImputerVerbs,
    TransformerAnswers,
    IterativeImputerFitChannels,
    IterativeImputerPredictChannels
  >,
  E
> {
  checkOptions('iterative-imputer', hyper, {
    estimator: 'any',
    maxIterations: 'number',
    tol: 'number',
    initialStrategy: ['mean', 'median', 'constant', 'most_frequent'],
    imputationOrder: ['random', 'ascending', 'descending', 'roman', 'arabic'],
    skipComplete: 'boolean',
    nNearestFeatures: 'number',
    minValue: 'number',
    maxValue: 'number',
    missingValues: 'number',
    addIndicator: 'boolean',
  })
  const chosen = {
    estimator: hyper.estimator ?? ridgeImputationModel(),
    maxIterations: hyper.maxIterations ?? 10,
    tol: hyper.tol ?? 1e-3,
    initialStrategy: hyper.initialStrategy ?? 'mean',
    imputationOrder: hyper.imputationOrder ?? 'ascending',
    skipComplete: hyper.skipComplete ?? false,
    ...(hyper.nNearestFeatures === undefined ? {} : { nNearestFeatures: hyper.nNearestFeatures }),
    minValue: hyper.minValue ?? Number.NEGATIVE_INFINITY,
    maxValue: hyper.maxValue ?? Number.POSITIVE_INFINITY,
    missingValues: hyper.missingValues ?? Number.NaN,
    addIndicator: hyper.addIndicator ?? false,
  } as IterativeImputerHyper & Readonly<Record<string, unknown>>
  return holding(
    steppedEstimator<
      IterativeImputerHyper & Readonly<Record<string, unknown>>,
      IterativeImputerParams,
      ImputerVerbs,
      TransformerAnswers,
      IterativeImputerFitChannels,
      IterativeImputerPredictChannels,
      ImputerState
    >(
      {
        name: 'iterative-imputer',
        kind: 'transformer',
        defaults: chosen,
        channels: { fit: ITERATIVE_IMPUTER_FIT, predict: ITERATIVE_IMPUTER_PREDICT },
        hyperSpace: (): Space =>
          dict({ maxIterations: int(1, 50), imputationOrder: choice(['ascending', 'descending', 'roman', 'arabic']) }),
        fit: (data, h, options, report) => {
          const loop = imputerLoop(data, h, options)
          const algorithm = timedSteps(
            {
              ...loop.algorithm,
              step: (st, ctx) => {
                const next = loop.algorithm.step(st, ctx)
                if (Number.isFinite(next.change)) report.at(next.round)('change', () => next.change)
                return next
              },
            },
            report.span,
          )
          if (!loop.rounds) return loop.params(algorithm.init(loop.key))
          const { state } = runAlgorithm(algorithm, {
            ...fitRunOptions(options, 'iterativeImputer'),
            maxSteps: h.maxIterations,
          })
          return loop.params(state)
        },
        chain: (p, h) => {
          const initial = simpleImputer({ strategy: h.initialStrategy, missingValues: h.missingValues }).revive(
            p.initial,
          )
          const models = p.steps.map((s) => ({ ...s, fitted: h.estimator.revive(s.params) }))
          const rounds = (raw: MatrixView, start: MatrixView): Tensor => {
            const masked = takeColumns(raw, p.kept)
            let filled = start
            const d = filled.d
            for (const s of models) {
              const rows: number[] = []
              for (let i = 0; i < filled.n; i++)
                if (isMissing(masked.data[i * d + s.feature] ?? 0, h.missingValues)) rows.push(i)
              if (rows.length === 0) continue
              const pred = requireVerb(
                s.fitted,
                'predict',
                'iterativeImputer',
              )(fromView(takeRows(takeColumns(filled, s.predictors), rows)))
              filled = withFeature(filled, rows, s.feature, pred, h.minValue, h.maxValue)
            }
            return fromView(
              h.addIndicator ? hstackViews([filled, indicatorView(raw, p.indicated, h.missingValues)]) : filled,
            )
          }
          return (x, step) => {
            const rows = step('rows', () =>
              matrixView(x, 'iterativeImputer', { allowNaN: true, nFeatures: p.nFeatures }),
            )
            const start = step('start', () => matrixView(initial.transform(fromView(rows())), 'iterativeImputer'))
            return {
              answers: { transformed: step('transformed', () => rounds(rows(), start())) },
              channels: {
                'query/missing': step('query/missing', () => missingMask(rows(), h.missingValues)),
                'query/initial': step('query/initial', () => fromView(start()) as Tensor<'float64'>),
              },
            }
          }
        },
        verbs: (p, _h, chain) => ({
          nFeaturesIn: p.nFeatures,
          transform: (x) => chain(x).answers.transformed(),
          featureNamesOut: (input) => {
            const names = inputNames(p.nFeatures, input, 'iterativeImputer')
            return [...p.kept.map((j) => names[j] ?? ''), ...p.indicated.map((j) => `missingindicator_${names[j]}`)]
          },
        }),
      },
      {
        quantities: { change: 'change' },
        open: (data, h, options) => {
          const loop = imputerLoop(data, h, options)
          return {
            algorithm: loop.algorithm,
            params: loop.params,
            observe: (st) => ({ change: Number.isFinite(st.change) ? st.change : undefined }),
            key: loop.key,
            maxSteps: h.maxIterations,
          }
        },
      },
      chosen,
    ),
    'estimator',
    hyper.estimator,
  )
}

// sklearn's _get_abs_corr_mat: |corrcoef| of the columns, NaN and small values raised to 1e-6, zero diagonal, columns
// normalised to sum to one (column j is the draw distribution of feature j's predictors).
function absCorrelations(m: MatrixView): number[][] {
  const cols = Array.from({ length: m.d }, (_, j) => columnOf(m, j))
  const centred = cols.map((c) => {
    const mu = c.reduce((a, b) => a + b, 0) / c.length
    return c.map((v) => v - mu)
  })
  const corr = centred.map((a, i) =>
    centred.map((b, j) => {
      if (i === j) return 0
      let ab = 0
      let aa = 0
      let bb = 0
      for (let t = 0; t < a.length; t++) {
        ab += (a[t] ?? 0) * (b[t] ?? 0)
        aa += (a[t] ?? 0) ** 2
        bb += (b[t] ?? 0) ** 2
      }
      const r = Math.abs(ab / Math.sqrt(aa * bb))
      return Number.isNaN(r) ? 1e-6 : Math.max(r, 1e-6)
    }),
  )
  return corr.map((_, j) => {
    const total = corr.reduce((s, row) => s + (row[j] ?? 0), 0)
    return corr.map((row) => (row[j] ?? 0) / total)
  })
}

// Draw k predictors of feature j without replacement, each draw proportional to the remaining weights.
function drawPredictors(weights: readonly (readonly number[])[], j: number, k: number, key: Key): number[] {
  const w = [...(weights[j] ?? [])]
  const u = toFlat(uniform(key, [k]))
  const out: number[] = []
  for (let r = 0; r < k; r++) {
    const total = w.reduce((a, b) => a + b, 0)
    let target = (u[r] ?? 0) * total
    let pick = w.findIndex((v) => v > 0)
    for (let c = 0; c < w.length; c++) {
      if ((w[c] ?? 0) <= 0) continue
      pick = c
      target -= w[c] ?? 0
      if (target < 0) break
    }
    out.push(pick)
    w[pick] = 0
  }
  return out
}
