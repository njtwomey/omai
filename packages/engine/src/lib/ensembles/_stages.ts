// Scores and records shared by the ensembles: the score of a running sum of member outputs, class alignment of a
// member's probabilities, and the `ensemble/stages` record, made from the state of a fit or from a tape.
import { argmaxOf } from '../base/index.ts'
import { type Fitted, requireVerb } from '../estimator/estimator.ts'
import { type EnsembleStages, ensembleStages } from '../exposition/index.ts'
import { accuracyScore, r2Score } from '../metrics/index.ts'
import { type TensorLike, toFlat } from '../tensor/index.ts'
import { metricSeries, type Run, tensorSeries } from '../trace/index.ts'

/** Accuracy of the argmax of summed class scores (k > 0), or R^2 of sum / total for values (k = 0), over some rows. */
export function scoreOfSum(
  sum: ArrayLike<number>,
  total: number | ArrayLike<number>,
  y: ArrayLike<number>,
  k: number,
  rows?: readonly number[],
): number {
  const all = rows ?? Array.from({ length: y.length }, (_, i) => i)
  if (all.length < 2) return Number.NaN
  const truth = all.map((i) => y[i] ?? 0)
  if (k > 0) {
    const pred = all.map((i) => argmaxOf(Array.from({ length: k }, (_, c) => sum[i * k + c] ?? 0)))
    return accuracyScore(truth, pred).estimate.value
  }
  const t = (i: number): number => (typeof total === 'number' ? total : (total[i] ?? 1))
  return r2Score(
    truth,
    all.map((i) => (sum[i] ?? 0) / t(i)),
  ).estimate.value
}

/** A member's class probabilities `[m * k]` aligned to `classes` (one-hot of its predictions when it has none). */
export function memberProba(f: Fitted, x: TensorLike, classes: readonly number[]): Float64Array {
  const k = classes.length
  if (f.predictProba !== undefined && f.classes !== undefined) {
    const p = toFlat(f.predictProba(x))
    const own = f.classes
    const m = p.length / own.length
    const out = new Float64Array(m * k)
    for (let i = 0; i < m; i++)
      for (const [c, label] of own.entries()) out[i * k + classes.indexOf(label)] = p[i * own.length + c] ?? 0
    return out
  }
  const pred = toFlat(requireVerb(f, 'predict', 'ensemble')(x))
  const out = new Float64Array(pred.length * k)
  pred.forEach((v, i) => {
    out[i * k + classes.indexOf(v)] = 1
  })
  return out
}

/** What the `ensemble/stages` projection reads from a tape. */
export interface StagesSource {
  readonly method: string
  readonly scoreName: string
  readonly higherIsBetter: boolean
  /** The metric paths: member weights, the training score, the validation or out-of-bag score. */
  readonly weight?: string
  readonly train: string
  readonly valid?: string
  /** Tensor paths: the rows each member saw (counts per row), and what it was fitted to (weights or residuals). */
  readonly bootstrap?: string
  readonly target?: string
}

/** What the stages of a fit are made of. A column that does not have one entry per stage is left out. */
export interface StageColumns {
  readonly method: string
  readonly scoreName: string
  readonly higherIsBetter: boolean
  /** The training score after each stage. */
  readonly train: readonly number[]
  /** Member weights (all one when not given). */
  readonly weights?: readonly number[]
  /** The validation or out-of-bag score after each stage. */
  readonly valid?: readonly number[]
  /** How often each member saw each row. */
  readonly bags?: readonly ArrayLike<number>[]
  /** What each member was fitted to (weights or residuals). */
  readonly targets?: readonly ArrayLike<number>[]
}

/**
 * The `ensembleStages` record of some columns, or `undefined` when there is no stage or a training score is not a
 * number (a score of fewer than two rows, see {@link scoreOfSum}). A validation column with such a score is left out.
 */
export function stagesOf(columns: StageColumns): EnsembleStages | undefined {
  const { train, weights = [], bags = [], targets = [] } = columns
  const n = train.length
  if (n === 0 || !train.every(Number.isFinite)) return undefined
  const valid = (columns.valid ?? []).every(Number.isFinite) ? (columns.valid ?? []) : []
  return ensembleStages({
    method: columns.method,
    weights: weights.length === n ? [...weights] : train.map(() => 1),
    trainScores: [...train],
    scoreName: columns.scoreName,
    higherIsBetter: columns.higherIsBetter,
    ...(valid.length === n ? { validationScores: [...valid] } : {}),
    ...(bags.length === n
      ? { bootstraps: bags.map((counts) => Array.from(counts).flatMap((c, i) => (c > 0 ? [i] : []))) }
      : {}),
    ...(targets.length === n ? { targets: targets.map((t) => Array.from(t)) } : {}),
  })
}

/**
 * The `ensembleStages` record of a live tape from the channels switched on, or `undefined` when it holds no training
 * score.
 */
export function stagesFromRun(run: Run, source: StagesSource): EnsembleStages | undefined {
  const series = (path: string | undefined): number[] => (path === undefined ? [] : metricSeries(run, path).values)
  const tensors = (path: string | undefined): (readonly number[])[] =>
    path === undefined ? [] : tensorSeries(run, path).flatMap((e) => (e.values === undefined ? [] : [e.values]))
  return stagesOf({
    method: source.method,
    scoreName: source.scoreName,
    higherIsBetter: source.higherIsBetter,
    train: series(source.train),
    weights: series(source.weight),
    valid: series(source.valid),
    bags: tensors(source.bootstrap),
    targets: tensors(source.target),
  })
}
