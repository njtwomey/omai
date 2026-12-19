/**
 * Encoders that replace a category by a number learned from the target: the weight of evidence (the log odds a category
 * adds, for two classes), the leave-one-out mean (the mean target of the category's other rows) and the quantile of the
 * target over the category. A training row encoded from its own target leaks it into the features, so `fitTransform`
 * (what a pipeline uses) encodes the training rows without it: out of fold, or leaving the row out. New rows are encoded
 * from all the training rows.
 */

import { OmaiError, quantileOf } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import { NO_CHANNELS, type NoChannels, type TransformerAnswers } from '../../estimator/bases/observable.ts'
import { observableEstimator } from '../../estimator/bases/observable-direct.ts'
import { checkOptions } from '../../estimator/options.ts'
import { encodeLabels, fromView, matrixView, targetVector } from '../../estimator/validation.ts'
import { dict, real, type Space } from '../../space/index.ts'
import {
  add,
  argsort,
  bincount,
  cast,
  clip,
  cumsum,
  div,
  equal,
  floor,
  fromVector,
  full,
  greater,
  greaterEqual,
  item,
  log,
  maximum,
  minimum,
  mul,
  reshape,
  scatter,
  stack,
  sub,
  sum,
  type Tensor,
  take,
  tensor,
  toArray,
  toFlat,
  unstack,
  where,
  zeros,
} from '../../tensor/index.ts'
import { inputNames } from '../_shared.ts'
import { kFold, type Splitter, splitIndices, stratifiedKFold } from '../model-selection/splitters.ts'
import { categoryCodeTensor } from './_categories.ts'
import { CATEGORY_CODE_PREDICT, type CategoryCodePredictChannels } from './channels.ts'
import { type EncoderEstimator, type EncoderVerbs, type FeatureCategories, fitCategories } from './encoders.ts'

/** How the training rows are encoded by `fitTransform`. */
export interface EncodingSchemeHyper {
  /**
   * `'out-of-fold'` (default): each fold's rows from the statistics of the others, so no row sees its own target.
   * `'greedy'`: from all the rows, the row's own target included.
   */
  readonly scheme: 'out-of-fold' | 'greedy'
  /** The folds of the default splitter (default 5). */
  readonly nSplits: number
  /** The splitter (default shuffled folds, stratified for class targets). */
  readonly cv?: Splitter
}

/** Hyperparameters of {@link weightOfEvidenceEncoder}. */
export interface WeightOfEvidenceHyper extends EncodingSchemeHyper {
  /** Rows of each class added to every category before the odds are taken (default 1). */
  readonly smooth: number
}

/** Hyperparameters of {@link leaveOneOutEncoder}. */
export interface LeaveOneOutHyper {
  /** Rows at the overall mean added to every category (default 0: the plain mean of the other rows). */
  readonly smooth: number
}

/** Hyperparameters of {@link quantileEncoder}. */
export interface QuantileEncoderHyper extends EncodingSchemeHyper {
  /** The level of the quantile (default 0.5, the median). */
  readonly quantile: number
  /** Rows at the overall quantile added to every category (default 1). */
  readonly smooth: number
}

/** Parameters of a fitted encoder of this file. */
export type CategoryStatisticParams = {
  /** The categories of each feature. */
  readonly features: FeatureCategories[]
  /** `encodings[feature][category]`: the number a new row's category is replaced by. */
  readonly encodings: number[][]
  /** The number for a category not seen in fit. */
  readonly fallback: number
  /** `counts[feature][category]`: the training rows of each category. */
  readonly counts: number[][]
  /** What `fitTransform` returns for the training rows `[rows][features]`. */
  readonly trainEncoded: number[][]
}

/** Parameters of a fitted weight-of-evidence encoder. */
export type WeightOfEvidenceParams = CategoryStatisticParams & {
  /** The two classes; the evidence is for the second. */
  readonly classes: number[]
  /** `positives[feature][category]`: the rows of the second class in each category. */
  readonly positives: number[][]
  /** The log odds of the second class over all rows: a category's log odds are its evidence plus this. */
  readonly priorLogOdds: number
  /** Each feature's information value, `sum (share of positives - share of negatives) * evidence` over categories. */
  readonly informationValue: number[]
}

/** A number per row or per category. */
type Vector = Tensor<'float64'>

/** The category codes of a feature's rows, or row numbers. */
type Column = Tensor<'int32'>

/**
 * The statistic of a set of rows (all of them without `rows`), which then gives each feature's: a number per category,
 * and the number for a category the rows do not have.
 */
type Statistic = (
  rows: Column | undefined,
) => (codes: Column, categories: number) => { values: Vector; fallback: number }

/** The categories of each feature and each row's code among them. */
type Categorised = { features: FeatureCategories[]; codes: Column[]; n: number }

/** The categories of each feature and each row's code among them. */
function categorised(x: unknown, name: string): Categorised {
  const m = matrixView(x as Tensor, name, { allowNaN: true })
  const features = fitCategories(fromView(m))
  return { features, codes: unstack(categoryCodeTensor(features, m), 1) as Column[], n: m.n }
}

/** The entries of a vector at some rows, or all of them. */
const at = <T extends Tensor>(values: T, rows: Column | undefined): T =>
  rows === undefined ? values : (take(values, rows) as T)

/** The rows in each of `size` categories. */
const countsOf = (codes: Column, size: number): Vector => cast(bincount(codes, size), 'float64') as Vector

/**
 * The training rows encoded out of fold, or (`greedy`) by the statistics of all the rows `[rows, features]`. A category
 * the other folds do not have gets the statistic's fallback.
 */
function trainingEncoding(
  statistic: Statistic,
  found: Categorised,
  encodings: readonly Vector[],
  h: EncodingSchemeHyper,
  folds: () => readonly { readonly train: ArrayLike<number>; readonly test: ArrayLike<number> }[],
): Tensor<'float64'> {
  if (h.scheme === 'greedy')
    return stack(
      found.codes.map((codes, j) => take(encodings[j] as Vector, codes)),
      1,
    ) as Vector
  const columns: Vector[] = found.codes.map(() => zeros([found.n]) as Vector)
  for (const fold of folds()) {
    const train = cast(fromVector(fold.train), 'int32') as Column
    const test = cast(fromVector(fold.test), 'int32') as Column
    const statisticOf = statistic(train)
    found.codes.forEach((codes, j) => {
      const size = found.features[j]?.categories.length ?? 0
      const { values, fallback } = statisticOf(codes, size)
      const seen = greater(countsOf(take(codes, train), size), 0)
      const coded = take(codes, test)
      const encoded = where(take(seen, coded), take(values, coded), fallback)
      columns[j] = scatter(columns[j] as Vector, reshape(test, [-1, 1]), encoded) as Vector
    })
  }
  return stack(columns, 1) as Vector
}

/** The estimator of an encoder that holds one number per category, given how it is fitted. */
function statisticEncoder<H extends object, P extends CategoryStatisticParams>(
  name: string,
  label: string,
  chosen: H,
  hyperSpace: (h: H) => Space,
  fit: (x: unknown, y: Float64Array, h: H, options: Parameters<typeof resolveKey>[0]) => P,
): EncoderEstimator<H, P, CategoryCodePredictChannels> {
  type Hyper = H & Readonly<Record<string, unknown>>
  return observableEstimator<Hyper, P, EncoderVerbs, TransformerAnswers, NoChannels, CategoryCodePredictChannels>(
    {
      name,
      kind: 'transformer',
      defaults: chosen as Hyper,
      channels: { fit: NO_CHANNELS, predict: CATEGORY_CODE_PREDICT },
      hyperSpace,
      fit: (data, h, options) => {
        const n = matrixView(data.x, label, { allowNaN: true }).n
        return fit(data.x, targetVector(data.y ?? [], label, n), h, options)
      },
      chain: (p) => {
        return (x, step) => {
          const rows = step('rows', () => matrixView(x, label, { allowNaN: true, nFeatures: p.features.length }))
          const codes = step('codes', () => categoryCodeTensor(p.features, rows()))
          const transformed = step('transformed', () => {
            const columns = unstack(codes(), 1) as Column[]
            return stack(
              columns.map((column, j) =>
                where(greaterEqual(column, 0), take(fromVector(p.encodings[j] ?? []), maximum(column, 0)), p.fallback),
              ),
              1,
            ) as Tensor
          })
          return {
            answers: { transformed },
            channels: { 'query/codes': step('query/codes', () => codes()) },
          }
        }
      },
      verbs: (p, _h, chain) => ({
        nFeaturesIn: p.features.length,
        transform: (x) => chain(x).answers.transformed(),
        inverseTransform: () => {
          throw new OmaiError('not-implemented', `${label}: encodings by the target are not invertible`)
        },
        featureNamesOut: (input) => inputNames(p.features.length, input, label),
      }),
      fitTransform: (fitted) => tensor(fitted.params.trainEncoded),
    },
    chosen as Hyper,
  ) as EncoderEstimator<H, P, CategoryCodePredictChannels>
}

/**
 * The `level` quantile of the values of each of `size` groups (linear interpolation between order statistics, as
 * numpy), and the size of each group: one sort of the rows by group and rank of value, then the two order statistics
 * each quantile reads. A group without rows has a quantile of no meaning. `ranks` are distinct numbers below `span`
 * that order the values.
 */
function groupQuantiles(
  codes: Column,
  values: Vector,
  ranks: Vector,
  span: number,
  size: number,
  level: number,
): { counts: Vector; quantiles: Vector } {
  const rows = values.shape[0] ?? 0
  const counts = countsOf(codes, size)
  const order = argsort(add(mul(cast(codes, 'float64'), span), ranks)) as Column
  const sorted = take(values, order) as Vector
  const first = sub(cumsum(counts), counts)
  const last = maximum(sub(counts, 1), 0)
  const position = mul(last, level)
  const low = floor(position)
  const high = minimum(add(low, 1), last)
  const valueAt = (offset: Vector): Vector =>
    take(sorted, cast(clip(add(first, offset), 0, rows - 1), 'int32')) as Vector
  const a = valueAt(low as Vector)
  const b = valueAt(high as Vector)
  const t = sub(position, low)
  return { counts, quantiles: where(equal(t, 0), a, add(a, mul(t, sub(b, a)))) as Vector }
}

/**
 * Replace each category by its weight of evidence for the second of two classes: the log of the category's share of
 * the second class's rows over its share of the first's (with `smooth` rows of each class added to every category),
 * which is what the category adds to the overall log odds. An unseen category gets 0, no evidence; a missing value is a
 * category of its own. The parameters keep each category's counts and each feature's information value.
 * `fitTransform` encodes the training rows out of fold.
 *
 * @param hyper - `smooth` (default 1), the training `scheme` (`'out-of-fold'`), `nSplits` (5) or a splitter `cv`.
 * @returns The estimator.
 * @throws OmaiError with code `value` when the target does not have two classes.
 * @concept categorical-encoding
 * @index estimator Encode categories by their weight of evidence.
 * @example
 * ```ts
 * import { weightOfEvidenceEncoder } from 'omai-engine/learn/preprocessing'
 * import { toFlat } from 'omai-engine/tensor'
 * // Category 0: one row of class 1 and three of class 0; category 1 the other way round.
 * const x = [[0], [0], [0], [0], [1], [1], [1], [1]]
 * const y = [1, 0, 0, 0, 1, 1, 1, 0]
 * const e = weightOfEvidenceEncoder({ smooth: 0, scheme: 'greedy' }).fit({ x, y })
 * toFlat(e.transform([[0], [1], [9]])).map((v) => Number(v.toFixed(3))) // => [-1.099, 1.099, 0]
 * Number(e.params.informationValue[0]?.toFixed(3)) // => 1.099
 * ```
 */
export function weightOfEvidenceEncoder(
  hyper: Partial<WeightOfEvidenceHyper> = {},
): EncoderEstimator<WeightOfEvidenceHyper, WeightOfEvidenceParams, CategoryCodePredictChannels> {
  checkOptions('weight-of-evidence-encoder', hyper, {
    smooth: 'number',
    scheme: ['out-of-fold', 'greedy'],
    nSplits: 'number',
    cv: 'any',
  })
  const chosen: WeightOfEvidenceHyper = {
    smooth: hyper.smooth ?? 1,
    scheme: hyper.scheme ?? 'out-of-fold',
    nSplits: hyper.nSplits ?? 5,
    ...(hyper.cv === undefined ? {} : { cv: hyper.cv }),
  }
  const label = 'weightOfEvidenceEncoder'
  return statisticEncoder<WeightOfEvidenceHyper, WeightOfEvidenceParams>(
    'weight-of-evidence-encoder',
    label,
    chosen,
    (h) => dict({ smooth: real(0, 100, { default: h.smooth }) }),
    (x, y, h, options) => {
      const found = categorised(x, label)
      const labels = encodeLabels(y, label)
      if (labels.classes.length !== 2)
        throw new OmaiError('value', `${label}: needs a target of two classes, not ${labels.classes.length}`)
      const second = fromVector(labels.codes)
      const s = h.smooth
      const sizeOf = (j: number): number => found.features[j]?.categories.length ?? 0
      // The shares of the two classes' rows in each category, over the given rows (the second class's rows weigh 1).
      const shares = (codes: Column, rows: Column | undefined, size: number) => {
        const here = at(codes, rows)
        const rowsIn = countsOf(here, size)
        const positive = bincount(here, size, at(second, rows)) as Vector
        const negative = sub(rowsIn, positive)
        return {
          present: greater(rowsIn, 0),
          positive: div(add(positive, s), add(sum(positive), 2 * s)) as Vector,
          negative: div(add(negative, s), add(sum(negative), 2 * s)) as Vector,
        }
      }
      const evidenceOf = (share: ReturnType<typeof shares>): Vector =>
        where(share.present, log(div(share.positive, share.negative)), 0) as Vector
      const evidence: Statistic = (rows) => (codes, size) => ({
        values: evidenceOf(shares(codes, rows, size)),
        fallback: 0,
      })
      const evidenceOfAll = evidence(undefined)
      const encodings = found.codes.map((codes, j) => evidenceOfAll(codes, sizeOf(j)).values)
      const informationValue = found.codes.map((codes, j) => {
        const share = shares(codes, undefined, sizeOf(j))
        const parts = mul(sub(share.positive, share.negative), encodings[j] as Vector)
        return item(sum(where(share.present, parts, 0)))
      })
      const total = item(sum(second))
      return {
        features: found.features,
        encodings: encodings.map((values) => toFlat(values)),
        fallback: 0,
        counts: found.codes.map((codes, j) => toFlat(countsOf(codes, sizeOf(j)))),
        classes: [...labels.classes],
        positives: found.codes.map((codes, j) => toFlat(bincount(codes, sizeOf(j), second))),
        priorLogOdds: Math.log(total / (found.n - total)),
        informationValue,
        trainEncoded: toArray(
          trainingEncoding(evidence, found, encodings, h, () =>
            splitIndices(
              h.cv ?? stratifiedKFold(h.nSplits, { shuffle: true }),
              { n: found.n, y: labels.codes },
              resolveKey(options, label),
            ),
          ),
        ) as number[][],
      }
    },
  )
}

/**
 * Replace each category by the mean target of its rows. `fitTransform` gives each training row the mean of its
 * category's other rows (leaving it out), and a category with one row the mean of all other rows, so a row's own target
 * is never among what encodes it; new rows get the category's full mean, an unseen category the overall mean. The target is numbers (0 and 1 for
 * two classes, whose mean is the rate of the second). A missing value is a category of its own.
 *
 * @param hyper - `smooth`, rows at the overall mean added to every category (default 0).
 * @returns The estimator.
 * @concept categorical-encoding
 * @index estimator Encode categories by leave-one-out target means.
 * @example
 * ```ts
 * import { leaveOneOutEncoder } from 'omai-engine/learn/preprocessing'
 * import { toFlat } from 'omai-engine/tensor'
 * const data = { x: [[0], [0], [0], [1]], y: [1, 2, 6, 7] }
 * toFlat(leaveOneOutEncoder().fitTransform?.(data).transformed ?? []) // => [4, 3.5, 1.5, 3]
 * toFlat(leaveOneOutEncoder().fit(data).transform([[0], [1], [5]])) // => [3, 7, 4]
 * ```
 */
export function leaveOneOutEncoder(
  hyper: Partial<LeaveOneOutHyper> = {},
): EncoderEstimator<LeaveOneOutHyper, CategoryStatisticParams, CategoryCodePredictChannels> {
  checkOptions('leave-one-out-encoder', hyper, { smooth: 'number' })
  const label = 'leaveOneOutEncoder'
  return statisticEncoder<LeaveOneOutHyper, CategoryStatisticParams>(
    'leave-one-out-encoder',
    label,
    { smooth: hyper.smooth ?? 0 },
    (h) => dict({ smooth: real(0, 100, { default: h.smooth }) }),
    (x, y, h) => {
      const found = categorised(x, label)
      const s = h.smooth
      const target = fromVector(y)
      const total = item(sum(target))
      const mean = total / found.n
      // The mean of the other rows: what stands in for a category's missing rows without the row's own target.
      const rest = found.n > 1 ? div(sub(total, target), found.n - 1) : (full([found.n], mean) as Vector)
      const sizeOf = (j: number): number => found.features[j]?.categories.length ?? 0
      const counts = found.codes.map((codes, j) => countsOf(codes, sizeOf(j)))
      const sums = found.codes.map((codes, j) => bincount(codes, sizeOf(j), target) as Vector)
      const trainEncoded = found.codes.map((codes, j) => {
        const others = add(sub(take(counts[j] as Vector, codes), 1), s)
        const sumWithout = add(sub(take(sums[j] as Vector, codes), target), mul(rest, s))
        return where(equal(others, 0), rest, div(sumWithout, others)) as Vector
      })
      return {
        features: found.features,
        encodings: sums.map((sumOf, j) => toFlat(div(add(sumOf, s * mean), add(counts[j] as Vector, s)))),
        fallback: mean,
        counts: counts.map((count) => toFlat(count)),
        trainEncoded: toArray(stack(trainEncoded, 1)) as number[][],
      }
    },
  )
}

/**
 * Replace each category by a quantile of the target over its rows (the median by default), shrunk towards the quantile
 * over all rows by `smooth` rows' worth: `(n q_category + smooth q) / (n + smooth)`. It holds up where a mean is
 * pulled by a long tail. An unseen category gets the overall quantile; a missing value is a category of its own.
 * `fitTransform` encodes the training rows out of fold.
 *
 * @param hyper - `quantile` (default 0.5), `smooth` (1), the training `scheme`, `nSplits` (5) or a splitter `cv`.
 * @returns The estimator.
 * @concept categorical-encoding
 * @index estimator Encode categories by target quantiles.
 * @example
 * ```ts
 * import { quantileEncoder } from 'omai-engine/learn/preprocessing'
 * import { toFlat } from 'omai-engine/tensor'
 * const data = { x: [[0], [0], [0], [1], [1]], y: [1, 2, 90, 4, 6] }
 * const e = quantileEncoder({ smooth: 0, scheme: 'greedy' }).fit(data)
 * toFlat(e.transform([[0], [1], [7]])) // => [2, 5, 4]
 * ```
 */
export function quantileEncoder(
  hyper: Partial<QuantileEncoderHyper> = {},
): EncoderEstimator<QuantileEncoderHyper, CategoryStatisticParams, CategoryCodePredictChannels> {
  checkOptions('quantile-encoder', hyper, {
    quantile: 'number',
    smooth: 'number',
    scheme: ['out-of-fold', 'greedy'],
    nSplits: 'number',
    cv: 'any',
  })
  const chosen: QuantileEncoderHyper = {
    quantile: hyper.quantile ?? 0.5,
    smooth: hyper.smooth ?? 1,
    scheme: hyper.scheme ?? 'out-of-fold',
    nSplits: hyper.nSplits ?? 5,
    ...(hyper.cv === undefined ? {} : { cv: hyper.cv }),
  }
  const label = 'quantileEncoder'
  return statisticEncoder<QuantileEncoderHyper, CategoryStatisticParams>(
    'quantile-encoder',
    label,
    chosen,
    (h) => dict({ quantile: real(0, 1, { default: h.quantile }), smooth: real(0, 100, { default: h.smooth }) }),
    (x, y, h, options) => {
      if (!(h.quantile >= 0 && h.quantile <= 1))
        throw new OmaiError('value', `${label}: quantile must be within [0, 1], not ${h.quantile}`)
      const found = categorised(x, label)
      const s = h.smooth
      const target = fromVector(y)
      // The ranks of the targets are all different: the same order of the rows by target, whichever rows are taken.
      const rank = cast(argsort(argsort(target)), 'float64') as Vector
      const statistic: Statistic = (rows) => {
        const ranks = at(rank, rows)
        const values = at(target, rows)
        const overall = quantileOf(toFlat(values), h.quantile)
        return (codes, size) => {
          const group = groupQuantiles(at(codes, rows), values, ranks, found.n, size, h.quantile)
          const shrunk = div(add(mul(group.counts, group.quantiles), s * overall), add(group.counts, s))
          return { values: where(equal(group.counts, 0), overall, shrunk) as Vector, fallback: overall }
        }
      }
      const statisticOfAll = statistic(undefined)
      const fitted = found.codes.map((codes, j) => statisticOfAll(codes, found.features[j]?.categories.length ?? 0))
      const encodings = fitted.map(({ values }) => values)
      return {
        features: found.features,
        encodings: encodings.map((values) => toFlat(values)),
        fallback: fitted[0]?.fallback ?? 0,
        counts: found.codes.map((codes, j) => toFlat(countsOf(codes, found.features[j]?.categories.length ?? 0))),
        trainEncoded: toArray(
          trainingEncoding(statistic, found, encodings, h, () =>
            splitIndices(h.cv ?? kFold(h.nSplits, { shuffle: true }), { n: found.n }, resolveKey(options, label)),
          ),
        ) as number[][],
      }
    },
  )
}
