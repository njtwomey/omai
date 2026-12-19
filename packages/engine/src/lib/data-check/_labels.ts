/**
 * Labels that look wrong. A model that never saw a row (one fold of a cross-validation) predicts it; where it is sure of
 * a class other than the one given, the label is suspect. Noise in the labels and classes that overlap cannot be told
 * apart from the data alone, so the warning is raised only when the confident disagreements are most of all the
 * disagreements, as they are when the classes are separable and some labels are not. For a numeric target, the rows
 * whose out-of-fold error is far outside the spread of the others.
 */

import { OmaiError } from '../base/index.ts'
import { type Estimator, requireVerb, takeData } from '../estimator/index.ts'
import { kFold, splitIndices, stratifiedKFold } from '../learn/model-selection/index.ts'
import { cdist } from '../numerics/geometry/index.ts'
import { ndtri } from '../numerics/special/index.ts'
import type { Key } from '../random/index.ts'
import {
  arange,
  argsort,
  cast,
  equal,
  full,
  item,
  matmul,
  primalOf,
  reshape,
  scatter,
  type Tensor,
  take,
  tensor,
  tile,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import { type DataFinding, finding, percent } from './_finding.ts'
import { medianMad } from './_frame.ts'

const concrete = (x: Value): Tensor => primalOf(x) as Tensor

/** One fold of the rows that have a target: the rows to fit on and the rows to predict. */
export interface LabelFold {
  readonly train: readonly number[]
  readonly test: readonly number[]
}

/** The folds over the rows that have a target, stratified by class when it is one. */
export function labelFolds(
  rows: Tensor | readonly number[],
  y: Tensor,
  task: string,
  folds: number,
  key: Key,
): LabelFold[] {
  const index = 'shape' in rows ? toFlat(rows) : rows
  const k = Math.min(folds, index.length)
  if (k < 2) return []
  const splitter = task === 'classification' ? stratifiedKFold(k, { shuffle: true }) : kFold(k, { shuffle: true })
  const input = { n: index.length, y: toFlat(take(y, tensor([...index], { dtype: 'int32' }))) }
  return splitIndices(splitter, input, key).map((f) => ({
    train: Array.from(f.train, (j) => index[j] as number),
    test: Array.from(f.test, (j) => index[j] as number),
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
): Tensor {
  const train = takeData({ x: X, y }, fold.train)
  const test = takeData({ x: X }, fold.test)
  const rows = fold.test.length
  const seen = toFlat(train.y as Tensor)
  // Only one class to learn from: every row is that class, for certain.
  if (new Set(seen).size < 2 && classes > 0)
    return concrete(tile(reshape(cast(equal(arange(classes), seen[0] as number), 'float64'), [1, classes]), [rows, 1]))
  const fitted = model.fit(train, { key, explain: false })
  if (classes === 0) return concrete(reshape(requireVerb(fitted, 'predict', 'dataCheck')(test.x), [rows, 1]))
  const proba = concrete(requireVerb(fitted, 'predictProba', 'dataCheck')(test.x))
  const own = fitted.classes
  if (own === undefined) throw new OmaiError('value', 'dataCheck: the model for labels must be a classifier')
  // The model's columns follow its own classes, which may be fewer than the codes: put each in the place of its code.
  const place = cast(
    equal(reshape(tensor(own.map(Number)), [own.length, 1]), reshape(arange(classes), [1, classes])),
    'float64',
  )
  return concrete(matmul(proba, place))
}

/** A vector of `n` with NaN everywhere but the places given. */
function nanExcept(n: number, at: ReadonlyMap<number, number>): Tensor<'float64'> {
  const base = full([n], Number.NaN)
  if (at.size === 0) return base
  const marks = tensor([...at.values()])
  return concrete(
    scatter(
      base,
      tensor(
        [...at.keys()].map((row) => [row]),
        { dtype: 'int32' },
      ),
      marks,
    ),
  ) as Tensor<'float64'>
}

/** The fewest confident disagreements a warning needs. */
const FEWEST = 3

/** The findings from the out-of-fold probabilities, the suspicion of each row (`1 - p(its label)`) and the suspects. */
export function labelFindings(
  predicted: ReadonlyMap<number, readonly number[]>,
  labels: Tensor,
  confidence: number,
  share: number,
  target: string,
): { findings: DataFinding[]; suspicion: Tensor<'float64'>; suspects: number[] } {
  const y = toFlat(labels)
  const marked = new Map<number, number>()
  const suspicion = (): Tensor<'float64'> => nanExcept(y.length, marked)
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
    marked.set(row, 1 - (p[given] as number))
    let best = given
    for (let c = 0; c < p.length; c++) if ((p[c] as number) > (p[best] as number)) best = c
    if (best === given) continue
    disagree += 1
    if ((p[best] as number) >= confidence) sure.push({ row, p: p[best] as number })
  }
  sure.sort((a, b) => b.p - a.p || a.row - b.row)
  const suspects = sure.map((s) => s.row)
  if (suspects.length === 0) return { findings: [], suspicion: suspicion(), suspects }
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
    suspicion: suspicion(),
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
  targets: Tensor,
  X: Tensor,
  alpha: number,
  target: string,
): { findings: DataFinding[]; suspicion: Tensor<'float64'>; suspects: number[] } {
  const y = toFlat(targets)
  const marked = new Map<number, number>()
  const suspicion = (): Tensor<'float64'> => nanExcept(y.length, marked)
  const rows = [...predicted.keys()]
  const errors = rows.map((row) => (y[row] as number) - (predicted.get(row)?.[0] as number))
  const overall = medianMad(errors)
  if (overall.mad === 0 || rows.length < 20) return { findings: [], suspicion: suspicion(), suspects: [] }
  // The errors of a fitted model have heavier tails than a normal's: a margin on the normal threshold.
  const threshold = -(item(ndtri(alpha / (2 * rows.length))) as number) * 1.15
  for (const [i, around] of neighbours(X, rows).entries()) {
    const local = medianMad(around.map((j) => errors[j] as number))
    marked.set(rows[i] as number, Math.abs((errors[i] as number) - local.median) / Math.max(local.mad, overall.mad))
  }
  const suspects = rows
    .filter((row) => (marked.get(row) as number) > threshold)
    .sort((a, b) => (marked.get(b) as number) - (marked.get(a) as number))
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
    suspicion: suspicion(),
    suspects,
  }
}
