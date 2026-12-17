/**
 * Labels that look wrong. A model that never saw a row (one fold of a cross-validation) predicts it; where it is sure of
 * a class other than the one given, the label is suspect. Noise in the labels and classes that overlap cannot be told
 * apart from the data alone, so the warning is raised only when the confident disagreements are most of all the
 * disagreements, as they are when the classes are separable and some labels are not. For a numeric target, the rows
 * whose out-of-fold error is far outside the spread of the others.
 */

import { OmaiError } from '../base/index.ts'
import { type Estimator, requireVerb, takeData } from '../learn/index.ts'
import { kFold, splitIndices, stratifiedKFold } from '../learn/model-selection/index.ts'
import { cdist } from '../numerics/geometry/index.ts'
import { ndtri } from '../numerics/special/index.ts'
import type { Key } from '../random/index.ts'
import { argsort, item, type Tensor, toFlat } from '../tensor/index.ts'
import { type DataFinding, finding, percent } from './_finding.ts'
import { medianMad } from './_frame.ts'

/** One fold of the rows that have a target: the rows to fit on and the rows to predict. */
export interface LabelFold {
  readonly train: readonly number[]
  readonly test: readonly number[]
}

/** The folds over the rows that have a target, stratified by class when it is one. */
export function labelFolds(
  rows: readonly number[],
  y: ArrayLike<number>,
  task: string,
  folds: number,
  key: Key,
): LabelFold[] {
  const k = Math.min(folds, rows.length)
  if (k < 2) return []
  const splitter = task === 'classification' ? stratifiedKFold(k, { shuffle: true }) : kFold(k, { shuffle: true })
  const input = { n: rows.length, y: rows.map((i) => y[i] as number) }
  return splitIndices(splitter, input, key).map((f) => ({
    train: Array.from(f.train, (j) => rows[j] as number),
    test: Array.from(f.test, (j) => rows[j] as number),
  }))
}

/**
 * Fit on one fold and predict its held-out rows: a probability per class in the order of the codes (`classes` wide), or
 * the number predicted (`classes` 0).
 */
export function predictFold(
  model: Estimator,
  X: Tensor,
  y: Tensor,
  fold: LabelFold,
  classes: number,
  key: Key,
): number[][] {
  const train = takeData({ x: X, y }, fold.train)
  const test = takeData({ x: X }, fold.test)
  if (new Set(toFlat(train.y as Tensor)).size < 2 && classes > 0)
    return fold.test.map(() => Array.from({ length: classes }, (_, c) => (c === toFlat(train.y as Tensor)[0] ? 1 : 0)))
  const fitted = model.fit(train, { key, explain: false })
  if (classes === 0) return toFlat(requireVerb(fitted, 'predict', 'dataCheck')(test.x)).map((v) => [v])
  const proba = toFlat(requireVerb(fitted, 'predictProba', 'dataCheck')(test.x))
  const own = fitted.classes
  if (own === undefined) throw new OmaiError('value', 'dataCheck: the model for labels must be a classifier')
  return fold.test.map((_, i) => {
    const row = Array.from({ length: classes }, () => 0)
    for (const [c, label] of own.entries()) row[Number(label)] = proba[i * own.length + c] as number
    return row
  })
}

/** The fewest confident disagreements a warning needs. */
const FEWEST = 3

/** The findings from the out-of-fold probabilities, the suspicion of each row (`1 - p(its label)`) and the suspects. */
export function labelFindings(
  predicted: ReadonlyMap<number, readonly number[]>,
  y: ArrayLike<number>,
  n: number,
  confidence: number,
  share: number,
  target: string,
): { findings: DataFinding[]; suspicion: number[]; suspects: number[] } {
  const suspicion = Array.from({ length: n }, () => Number.NaN)
  const sure: { row: number; p: number }[] = []
  let disagree = 0
  // A model leans to the larger class. Each probability is set against its class's share, so that a rare class is
  // contradicted only when the neighbourhood is unusual for it.
  const prior: number[] = []
  for (const row of predicted.keys()) prior[y[row] as number] = (prior[y[row] as number] ?? 0) + 1 / predicted.size
  for (const [row, raw] of predicted) {
    const given = y[row] as number
    const weighted = raw.map((v, c) => ((prior[c] ?? 0) > 0 ? v / (prior[c] as number) : 0))
    const total = weighted.reduce((a, v) => a + v, 0)
    const p = weighted.map((v) => v / total)
    suspicion[row] = 1 - (p[given] as number)
    let best = given
    for (let c = 0; c < p.length; c++) if ((p[c] as number) > (p[best] as number)) best = c
    if (best === given) continue
    disagree += 1
    if ((p[best] as number) >= confidence) sure.push({ row, p: p[best] as number })
  }
  sure.sort((a, b) => b.p - a.p || a.row - b.row)
  const suspects = sure.map((s) => s.row)
  if (suspects.length === 0) return { findings: [], suspicion, suspects }
  const clear = suspects.length >= FEWEST && suspects.length >= share * disagree
  const rate = suspects.length / predicted.size
  return {
    findings: [
      finding(
        'labels',
        'label-errors',
        clear ? 'warning' : 'info',
        clear
          ? `${suspects.length} rows (${percent(rate)}) have a ${target} that a model which never saw them confidently contradicts`
          : `${suspects.length} rows are confidently predicted as another ${target}, among ${disagree} disagreements: the classes overlap, so these may well be right`,
        { column: target, rows: suspects, value: rate },
      ),
    ],
    suspicion,
    suspects,
  }
}

/** How many neighbours a row's error is set against. */
const AROUND = 10

/** The rows of `X` nearest each of the rows given, itself apart. */
function neighbours(X: Tensor, rows: readonly number[]): number[][] {
  const own = takeData({ x: X }, rows).x as Tensor
  const distances = cdist(own, own, 'sqeuclidean') as Tensor
  const order = toFlat(argsort(distances, 1))
  const n = rows.length
  return rows.map((_, i) =>
    order
      .slice(i * n, i * n + AROUND + 1)
      .filter((j) => j !== i)
      .slice(0, AROUND),
  )
}

/**
 * The findings for a numeric target: rows whose out-of-fold error stands out from the errors of the rows around them.
 * Around a row the model may be biased (at the edge of the data) or the target noisier, so each error is compared with
 * the median of its neighbours' errors, in units of their spread (or of the spread of all errors, if that is larger).
 */
export function targetFindings(
  predicted: ReadonlyMap<number, readonly number[]>,
  y: ArrayLike<number>,
  X: Tensor,
  alpha: number,
  target: string,
): { findings: DataFinding[]; suspicion: number[]; suspects: number[] } {
  const suspicion = Array.from({ length: y.length }, () => Number.NaN)
  const rows = [...predicted.keys()]
  const errors = rows.map((row) => (y[row] as number) - (predicted.get(row)?.[0] as number))
  const overall = medianMad(errors)
  if (overall.mad === 0 || rows.length < 20) return { findings: [], suspicion, suspects: [] }
  // The errors of a fitted model have heavier tails than a normal's: a margin on the normal threshold.
  const threshold = -(item(ndtri(alpha / (2 * rows.length))) as number) * 1.15
  for (const [i, around] of neighbours(X, rows).entries()) {
    const local = medianMad(around.map((j) => errors[j] as number))
    suspicion[rows[i] as number] = Math.abs((errors[i] as number) - local.median) / Math.max(local.mad, overall.mad)
  }
  const suspects = rows
    .filter((row) => (suspicion[row] as number) > threshold)
    .sort((a, b) => (suspicion[b] as number) - (suspicion[a] as number))
  return {
    findings:
      suspects.length === 0
        ? []
        : [
            finding(
              'labels',
              'target-errors',
              'warning',
              `${suspects.length} rows have a ${target} far from what a model which never saw them predicts, and unlike the rows around them`,
              { column: target, rows: suspects, value: suspects.length / rows.length },
            ),
          ],
    suspicion,
    suspects,
  }
}
