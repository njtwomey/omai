/**
 * Encoders that replace a category by a number learned from the target: the weight of evidence (the log odds a category
 * adds, for two classes), the leave-one-out mean (the mean target of the category's other rows) and the quantile of the
 * target over the category. A training row encoded from its own target leaks it into the features, so `fitTransform`
 * (what a pipeline uses) encodes the training rows without it: out of fold, or leaving the row out. New rows are encoded
 * from all the training rows.
 */

import { OmaiError, quantileOf } from '../../base/index.ts'
import { dict, real, type Space } from '../../space/index.ts'
import { fromStorage, type Tensor } from '../../tensor/index.ts'
import { inputNames, keyFor } from '../_shared.ts'
import { NO_CHANNELS, type NoChannels, type TransformerAnswers } from '../bases/observable.ts'
import { observableEstimator } from '../bases/observable-direct.ts'
import { kFold, type Splitter, splitIndices, stratifiedKFold } from '../model-selection/splitters.ts'
import { columnOf, encodeLabels, fromView, matrixView, targetVector } from '../validation.ts'
import { categoryCodes, categoryIndex, codesTensor } from './_categories.ts'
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

/** One feature's statistic over some rows: a number per category, and the number for a category with no rows. */
type Statistic = (codes: Int32Array, rows: readonly number[], categories: number) => [number[], number]

/** The categories of each feature and each row's code among them. */
function categorised(x: unknown, name: string): { features: FeatureCategories[]; codes: Int32Array[]; n: number } {
  const m = matrixView(x as Tensor, name, { allowNaN: true })
  const features = fitCategories(fromView(m))
  const codes = features.map((f, j) => Int32Array.from(columnOf(m, j), (v) => categoryIndex(f, v)))
  return { features, codes, n: m.n }
}

/** The training rows encoded out of fold, or (`greedy`) by the statistics of all the rows. */
function trainingEncoding(
  statistic: Statistic,
  found: { features: readonly FeatureCategories[]; codes: readonly Int32Array[]; n: number },
  encodings: readonly (readonly number[])[],
  h: EncodingSchemeHyper,
  folds: () => readonly { readonly train: ArrayLike<number>; readonly test: ArrayLike<number> }[],
): number[][] {
  const d = found.features.length
  const out = Array.from({ length: found.n }, () => Array.from({ length: d }, () => 0))
  if (h.scheme === 'greedy') {
    for (let j = 0; j < d; j++)
      for (let i = 0; i < found.n; i++) (out[i] as number[])[j] = encodings[j]?.[found.codes[j]?.[i] ?? 0] ?? 0
    return out
  }
  for (const fold of folds()) {
    const train = Array.from(fold.train)
    for (let j = 0; j < d; j++) {
      const codes = found.codes[j] as Int32Array
      const [values, fallback] = statistic(codes, train, found.features[j]?.categories.length ?? 0)
      const seen = new Set(train.map((i) => codes[i]))
      for (const i of Array.from(fold.test)) {
        const c = codes[i] as number
        ;(out[i] as number[])[j] = seen.has(c) ? (values[c] as number) : fallback
      }
    }
  }
  return out
}

/** The rows in each category of each feature, of the rows that pass `counted`. */
function countsBy(
  found: { features: readonly FeatureCategories[]; codes: readonly Int32Array[] },
  counted: (row: number) => boolean = () => true,
): number[][] {
  return found.features.map((f, j) => {
    const out = f.categories.map(() => 0)
    const codes = found.codes[j] as Int32Array
    for (let i = 0; i < codes.length; i++) if (counted(i)) out[codes[i] as number] = (out[codes[i] as number] ?? 0) + 1
    return out
  })
}

/** The estimator of an encoder that holds one number per category, given how it is fitted. */
function statisticEncoder<H extends object, P extends CategoryStatisticParams>(
  name: string,
  label: string,
  chosen: H,
  hyperSpace: (h: H) => Space,
  fit: (x: unknown, y: Float64Array, h: H, options: Parameters<typeof keyFor>[0]) => P,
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
        const d = p.features.length
        return (x, step) => {
          const rows = step('rows', () => matrixView(x, label, { allowNaN: true, nFeatures: d }))
          const codes = step('codes', () => categoryCodes(p.features, rows()))
          const transformed = step('transformed', () => {
            const n = rows().n
            const out = Float64Array.from(codes(), (c, at) => (c >= 0 ? (p.encodings[at % d]?.[c] ?? 0) : p.fallback))
            return fromStorage(out, [n, d], 'float64') as Tensor
          })
          return {
            answers: { transformed },
            channels: { 'query/codes': step('query/codes', () => codesTensor(codes(), rows().n, d)) },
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
      fitTransform: (fitted) => {
        const rows = fitted.params.trainEncoded
        return fromStorage(Float64Array.from(rows.flat()), [rows.length, rows[0]?.length ?? 0], 'float64')
      },
    },
    chosen as Hyper,
  ) as EncoderEstimator<H, P, CategoryCodePredictChannels>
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
      const second = labels.codes
      const s = h.smooth
      // The shares of the two classes' rows in each category, over the given rows.
      const shares = (codes: Int32Array, rows: readonly number[], size: number) => {
        const positive = Array.from({ length: size }, () => 0)
        const negative = Array.from({ length: size }, () => 0)
        for (const i of rows) {
          const into = second[i] === 1 ? positive : negative
          into[codes[i] as number] = (into[codes[i] as number] ?? 0) + 1
        }
        const allPositive = positive.reduce((a, b) => a + b, 0)
        const allNegative = negative.reduce((a, b) => a + b, 0)
        return positive.map((p, c) => {
          const q = negative[c] as number
          return p + q === 0 ? undefined : [(p + s) / (allPositive + 2 * s), (q + s) / (allNegative + 2 * s)]
        })
      }
      const evidence: Statistic = (codes, rows, size) => [
        shares(codes, rows, size).map((share) =>
          share === undefined ? 0 : Math.log((share[0] as number) / (share[1] as number)),
        ),
        0,
      ]
      const all = Array.from({ length: found.n }, (_, i) => i)
      const encodings = found.features.map(
        (f, j) => evidence(found.codes[j] as Int32Array, all, f.categories.length)[0],
      )
      const informationValue = found.features.map((f, j) =>
        shares(found.codes[j] as Int32Array, all, f.categories.length).reduce((a, share, c) => {
          if (share === undefined) return a
          return a + ((share[0] as number) - (share[1] as number)) * (encodings[j]?.[c] as number)
        }, 0),
      )
      const positives = countsBy(found, (i) => second[i] === 1)
      const total = second.reduce((a: number, b: number) => a + b, 0)
      return {
        features: found.features,
        encodings,
        fallback: 0,
        counts: countsBy(found),
        classes: [...labels.classes],
        positives,
        priorLogOdds: Math.log(total / (found.n - total)),
        informationValue,
        trainEncoded: trainingEncoding(evidence, found, encodings, h, () =>
          splitIndices(
            h.cv ?? stratifiedKFold(h.nSplits, { shuffle: true }),
            { n: found.n, y: second },
            keyFor(options, label),
          ),
        ),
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
  const label = 'leaveOneOutEncoder'
  return statisticEncoder<LeaveOneOutHyper, CategoryStatisticParams>(
    'leave-one-out-encoder',
    label,
    { smooth: hyper.smooth ?? 0 },
    (h) => dict({ smooth: real(0, 100, { default: h.smooth }) }),
    (x, y, h) => {
      const found = categorised(x, label)
      const s = h.smooth
      const total = y.reduce((a, v) => a + v, 0)
      const mean = total / found.n
      const counts = countsBy(found)
      const sums = found.features.map((f, j) => {
        const out = f.categories.map(() => 0)
        const codes = found.codes[j] as Int32Array
        for (let i = 0; i < found.n; i++) out[codes[i] as number] = (out[codes[i] as number] ?? 0) + (y[i] ?? 0)
        return out
      })
      const trainEncoded = Array.from({ length: found.n }, (_, i) => {
        // The mean of the other rows: what stands in for a category's missing rows without the row's own target.
        const own = y[i] as number
        const rest = found.n > 1 ? (total - own) / (found.n - 1) : mean
        return found.features.map((_f, j) => {
          const c = found.codes[j]?.[i] as number
          const others = (counts[j]?.[c] as number) - 1 + s
          return others === 0 ? rest : ((sums[j]?.[c] as number) - own + s * rest) / others
        })
      })
      return {
        features: found.features,
        encodings: sums.map((of, j) => of.map((sum, c) => (sum + s * mean) / ((counts[j]?.[c] as number) + s))),
        fallback: mean,
        counts,
        trainEncoded,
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
      const statistic: Statistic = (codes, rows, size) => {
        const groups: number[][] = Array.from({ length: size }, () => [])
        for (const i of rows) groups[codes[i] as number]?.push(y[i] as number)
        const overall = quantileOf(
          rows.map((i) => y[i] as number),
          h.quantile,
        )
        const values = groups.map((group) =>
          group.length === 0
            ? overall
            : (group.length * quantileOf(group, h.quantile) + s * overall) / (group.length + s),
        )
        return [values, overall]
      }
      const all = Array.from({ length: found.n }, (_, i) => i)
      const fitted = found.features.map((f, j) => statistic(found.codes[j] as Int32Array, all, f.categories.length))
      const encodings = fitted.map(([values]) => values)
      return {
        features: found.features,
        encodings,
        fallback: fitted[0]?.[1] ?? 0,
        counts: countsBy(found),
        trainEncoded: trainingEncoding(statistic, found, encodings, h, () =>
          splitIndices(h.cv ?? kFold(h.nSplits, { shuffle: true }), { n: found.n }, keyFor(options, label)),
        ),
      }
    },
  )
}
