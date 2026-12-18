/**
 * Outliers, one column at a time and then across columns. A column is scored by its distance from the median in median
 * absolute deviations, on whichever of the value, its square or cube root or its logarithm is most symmetric, so that a
 * skewed column's long tail is not called faulty. Rows that are ordinary in every column but not together are found on
 * the columns' normal scores, by the Mahalanobis distance under a minimum covariance determinant fit, which outliers
 * cannot pull towards themselves. Both thresholds are set for clean normal data to raise a finding about `alpha` of the
 * time.
 */

import { quantilesOf } from '../base/index.ts'
import { minCovDet } from '../covariance/index.ts'
import { gammainccinv, gammaincinv, ndtri } from '../numerics/special/index.ts'
import type { Key } from '../random/index.ts'
import { rankdata } from '../stats/index.ts'
import {
  full,
  isnan,
  item,
  logicalAnd,
  logicalNot,
  maximum,
  nonzero,
  ones,
  primalOf,
  scatter,
  stack,
  type Tensor,
  tensor,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { type DataFinding, finding, percent } from './_finding.ts'
import { cellsOf, distinctOf, type Frame, type FrameColumn, medianMad } from './_frame.ts'

const concrete = (x: Value): Tensor => primalOf(x) as Tensor

/** The columns outliers are looked for in: numbers with enough distinct values to have a spread. */
export function outlierColumns(frame: Frame, skip: ReadonlySet<string>): FrameColumn[] {
  return frame.columns.filter(
    (c) => c.type === 'numeric' && c.name !== frame.target && !skip.has(c.name) && distinctOf(c) > 10,
  )
}

/** Skewness from the octiles and from the 5% points, the mean of their sizes: a twentieth of outliers cannot move it. */
function quantileSkew(values: readonly number[]): number {
  const [far = 0, low = 0, mid = 0, high = 0, top = 0] = quantilesOf(values, [0.05, 0.125, 0.5, 0.875, 0.95])
  const of = (a: number, b: number): number => (b > a ? Math.abs(b - mid - (mid - a)) / (b - a) : 0)
  return (of(low, high) + of(far, top)) / 2
}

/** The values of a column on the scale on which it is most symmetric. */
export function symmetric(values: readonly number[]): { values: number[]; scale: 'value' | 'sqrt' | 'cbrt' | 'log' } {
  const present = Array.from(values).filter((v) => !Number.isNaN(v))
  const low = present.reduce((m, v) => Math.min(m, v), Number.POSITIVE_INFINITY)
  const maps: { scale: 'value' | 'sqrt' | 'cbrt' | 'log'; f: (v: number) => number }[] = [
    { scale: 'value', f: (v) => v },
    ...(low >= 0 ? [{ scale: 'sqrt' as const, f: Math.sqrt }] : []),
    { scale: 'cbrt', f: Math.cbrt },
    ...(low > 0 ? [{ scale: 'log' as const, f: Math.log }] : []),
  ]
  const skews = maps.map((m) => quantileSkew(present.map(m.f)))
  const least = Math.min(...skews)
  // A transform has to earn its place: on a symmetric column the value itself is kept.
  const best = maps[least < (skews[0] as number) - 0.05 ? skews.indexOf(least) : 0] as (typeof maps)[number]
  return { values: Array.from(values, (v) => (Number.isNaN(v) ? v : best.f(v))), scale: best.scale }
}

/** Normal scores (Blom): the values with the same ranks drawn from a standard normal. */
function normalScores(values: readonly number[]): number[] {
  const ranks = toFlat(rankdata(tensor(Array.from(values))))
  return toFlat(ndtri(tensor(ranks.map((r) => (r - 0.375) / (values.length + 0.25)))) as Tensor)
}

/** Whether one value fills so much of a column that a fit of its spread could settle on that value alone. */
function tied(values: readonly number[]): boolean {
  const counts = new Map<number, number>()
  for (const v of values) counts.set(v, (counts.get(v) ?? 0) + 1)
  return Math.max(...counts.values()) > values.length / 5
}

/** The robust z of each entry against its own class, when the target is one and every class has enough rows. */
function withinClasses(frame: Frame, values: readonly number[]): ((i: number) => number) | undefined {
  const y = frame.columns.find((c) => c.name === frame.target)
  if (frame.task !== 'classification' || y === undefined) return undefined
  const present = values
    .map((_, i) => i)
    .filter((i) => !Number.isNaN(values[i] as number) && !Number.isNaN(cellsOf(y)[i] as number))
  const centre = new Map<number, number>()
  for (const code of new Set(present.map((i) => cellsOf(y)[i] as number)))
    centre.set(code, medianMad(present.filter((i) => cellsOf(y)[i] === code).map((i) => values[i] as number)).median)
  const apart = (i: number): number => (values[i] as number) - (centre.get(cellsOf(y)[i] as number) ?? 0)
  const { mad } = medianMad(present.map(apart))
  if (mad === 0) return undefined
  return (i) => (Number.isNaN(cellsOf(y)[i] as number) ? Number.POSITIVE_INFINITY : Math.abs(apart(i)) / mad)
}

/** The findings of each column, with the robust `z` of the largest entry of each row. */
export function columnOutliers(
  frame: Frame,
  skip: ReadonlySet<string>,
  alpha: number,
): { findings: DataFinding[]; score: Tensor<'float64'>; flagged: Set<number> } {
  const columns = outlierColumns(frame, skip)
  const findings: DataFinding[] = []
  let score: Tensor<'float64'> = zeros([frame.n])
  const flagged = new Set<number>()
  if (columns.length === 0) return { findings, score, flagged }
  const threshold = -(item(ndtri(alpha / (2 * frame.n * columns.length))) as number)
  for (const c of columns) {
    const own = cellsOf(c)
    const { values, scale } = symmetric(own)
    const on = medianMad(values)
    const raw = medianMad(c.values)
    if (on.mad === 0 || raw.mad === 0) continue
    // Counts with one value on many rows have a spread the median deviation understates.
    const limit = tied(own) ? 1.5 * threshold : threshold
    const within = withinClasses(frame, values)
    // Far out however it is looked at: a transform can stretch a tail that is not there, skew can make one, and a
    // class that sits apart from the others is not an outlier. A row with no value here scores nothing.
    const z = values.map((v, i) =>
      Number.isNaN(v)
        ? 0
        : Math.min(
            Math.abs(v - on.median) / on.mad,
            Math.abs((own[i] as number) - raw.median) / raw.mad,
            within === undefined ? Number.POSITIVE_INFINITY : within(i),
          ),
    )
    score = concrete(maximum(score, tensor(z))) as Tensor<'float64'>
    const rows = z.map((value, row) => ({ row, z: value })).filter((r) => r.z > limit)
    if (rows.length === 0) continue
    rows.sort((a, b) => b.z - a.z || a.row - b.row)
    for (const r of rows) flagged.add(r.row)
    const also = scale === 'value' ? '' : `, on their own scale and on the ${scale} scale`
    findings.push(
      finding(
        'outliers',
        'outlier-values',
        'warning',
        `${c.name} has ${rows.length} value(s) more than ${limit.toFixed(1)} median deviations from its median${also}`,
        { column: c.name, rows: rows.map((r) => r.row), value: (rows[0] as { z: number }).z },
      ),
    )
  }
  return { findings, score, flagged }
}

/** The share of rows the fit keeps: a quarter may be faulty, and the estimate is far steadier than on half. */
const SUPPORT = 0.75

/**
 * Squared robust Mahalanobis distances of the rows whose columns are given. Each column is put on normal scores first,
 * so that only the way the columns go together can set a row apart.
 */
function robustDistances(columns: readonly (readonly number[])[], key: Key): number[] {
  const x = stack(
    columns.map((v) => tensor(normalScores(v))),
    1,
  ) as Tensor
  const fitted = toFlat(minCovDet({ supportFraction: SUPPORT }).fit({ x }, { key, explain: false }).mahalanobis(x))
  // Rescaled to the median of a chi-squared: a fit on a trimmed sample makes the distances too large on few rows.
  const [middle = 1] = quantilesOf(fitted, [0.5])
  const scale = (2 * (item(gammaincinv(columns.length / 2, 0.5)) as number)) / middle
  return fitted.map((v) => v * scale)
}

/** Rows far from the rest in the columns taken together, among those no single column had flagged. */
export function rowOutliers(
  frame: Frame,
  skip: ReadonlySet<string>,
  flagged: ReadonlySet<number>,
  alpha: number,
  key: Key,
): { findings: DataFinding[]; distance: Tensor<'float64'> } {
  const columns = outlierColumns(frame, skip).filter((c) => !tied(cellsOf(c)))
  const distance = full([frame.n], Number.NaN)
  const d = columns.length
  // The rows with a value in every one of the columns.
  const complete = columns.reduce<Tensor>(
    (all, c) => concrete(logicalAnd(all, logicalNot(isnan(c.values)))),
    ones([frame.n], { dtype: 'bool' }),
  )
  const rows = toFlat(nonzero(complete)[0] as Tensor)
  // A minimum covariance determinant fit needs several rows for every column.
  if (d < 2 || rows.length < 10 * d) return { findings: [], distance }
  const y = frame.columns.find((c) => c.name === frame.target)
  const scored = columns.map((c) => {
    const values = symmetric(cellsOf(c)).values
    return rows.map((i) => values[i] as number)
  })
  const views = [scored]
  if (frame.task === 'classification' && y !== undefined) {
    // And again with each class's median taken away: classes far apart would else stretch the fit between them.
    const codes = rows.map((i) => cellsOf(y)[i] as number)
    views.push(
      scored.map((column) => {
        const centre = new Map<number, number>()
        for (const code of new Set(codes))
          centre.set(code, medianMad(column.filter((_, at) => Object.is(codes[at], code))).median)
        return column.map((v, at) => v - (centre.get(codes[at] as number) as number))
      }),
    )
  }
  // A row is apart only if it is apart in every view: the smaller distance counts.
  const squared = views.map((view) => robustDistances(view, key))
  const limit = 2 * (item(gammainccinv(d / 2, alpha / rows.length)) as number)
  const apart = rows.map((_, at) => Math.sqrt(Math.max(0, Math.min(...squared.map((view) => view[at] as number)))))
  const reach = new Map(rows.map((row, at) => [row, apart[at] as number]))
  const far = rows
    .filter((i) => !flagged.has(i) && (reach.get(i) as number) ** 2 > limit)
    .sort((a, b) => (reach.get(b) as number) - (reach.get(a) as number))
  return {
    findings:
      far.length === 0
        ? []
        : [
            finding(
              'outliers',
              'outlier-rows',
              'warning',
              `${far.length} rows (${percent(far.length / frame.n)}) are unusual in their columns taken together, though no single value is`,
              { rows: far, value: reach.get(far[0] as number) as number },
            ),
          ],
    distance: concrete(
      scatter(
        distance,
        tensor(
          rows.map((row) => [row]),
          { dtype: 'int32' },
        ),
        tensor(apart),
      ),
    ) as Tensor<'float64'>,
  }
}
