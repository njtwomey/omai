/**
 * Leaks: a column that gives the answer away. Each column is scored alone, leaving one row out: how well its value
 * predicts the target. One column that does almost perfectly while the rest do not is usually something recorded after
 * the answer was known. A target encoding fitted before the split is found by its signature: each value of the column
 * is exactly the mean target of the rows that carry it. With a test split, groups and times that straddle the two.
 */

import { meanOf } from '../base/index.ts'
import { type DataFinding, finding, percent } from './_finding.ts'
import { cellsOf, columnOf, distinctOf, type Frame, type FrameColumn } from './_frame.ts'

const NEIGHBOURS = 5
const FEW = 20

/** The score a column must reach alone to be suspected: balanced accuracy, or R squared. */
export const LEAK_THRESHOLD: Readonly<Record<'classification' | 'regression', number>> = {
  classification: 0.99,
  regression: 0.95,
}

/**
 * Whether the rows are enough for the score to mean what it says. For classes the smallest one decides: no error with at
 * least thirty rows of it, or an upper 99% bound on the error rate that stays under 2%. For numbers, fifty rows.
 */
function proven(score: number, frame: Frame): boolean {
  if (frame.task !== 'classification') return frame.n >= 50
  const target = columnOf(frame, frame.target as string) as FrameColumn
  const counts = new Map<number, number>()
  for (const v of cellsOf(target)) if (!Number.isNaN(v)) counts.set(v, (counts.get(v) ?? 0) + 1)
  const fewest = Math.min(...counts.values())
  const error = 1 - score
  if (error <= 1e-9) return fewest >= 30
  return error + 2.6 * Math.sqrt((error * (1 - error)) / (fewest * counts.size)) <= 0.02
}

/** The columns that can be scored: not the target, text, nor those left out. */
export function scorable(frame: Frame, excluded: ReadonlySet<string>): string[] {
  if (frame.target === null) return []
  return frame.columns
    .filter((c) => c.type !== 'text' && c.name !== frame.target && !excluded.has(c.name))
    .map((c) => c.name)
}

/** For each row, what the other rows with the same or the nearest values of the column say about its target. */
function leaveOneOut(c: FrameColumn, rows: readonly number[], y: (i: number) => number): number[][] {
  const out: number[][] = rows.map(() => [])
  const grouped = c.type === 'categorical' || distinctOf(c) <= FEW
  const gaps: number[] = []
  const present: number[] = []
  for (const [at, i] of rows.entries()) (Number.isNaN(cellsOf(c)[i] as number) ? gaps : present).push(at)
  const share = (members: readonly number[]): void => {
    for (const at of members) out[at] = members.filter((o) => o !== at).map((o) => y(rows[o] as number))
  }
  if (grouped) {
    const groups = new Map<number, number[]>()
    for (const at of present) {
      const v = cellsOf(c)[rows[at] as number] as number
      const members = groups.get(v)
      if (members === undefined) groups.set(v, [at])
      else members.push(at)
    }
    for (const members of groups.values()) share(members)
  } else {
    const value = (at: number): number => cellsOf(c)[rows[at] as number] as number
    const order = [...present].sort((a, b) => value(a) - value(b))
    for (const [p, at] of order.entries()) {
      let low = p - 1
      let high = p + 1
      const near: number[] = []
      while (near.length < NEIGHBOURS && (low >= 0 || high < order.length)) {
        const below = low >= 0 ? value(at) - value(order[low] as number) : Number.POSITIVE_INFINITY
        const above = high < order.length ? value(order[high] as number) - value(at) : Number.POSITIVE_INFINITY
        const next = below <= above ? (order[low--] as number) : (order[high++] as number)
        near.push(y(rows[next] as number))
      }
      out[at] = near
    }
  }
  // Missing values are a group of their own: a gap can give the answer away too.
  share(gaps)
  return out
}

/**
 * How well one column predicts the target, leaving each row out: balanced accuracy for classes, R squared for numbers.
 */
export function oneColumnScore(frame: Frame, name: string): number {
  const c = columnOf(frame, name) as FrameColumn
  const target = columnOf(frame, frame.target as string) as FrameColumn
  const rows: number[] = []
  for (let i = 0; i < frame.n; i++) if (!Number.isNaN(cellsOf(target)[i] as number)) rows.push(i)
  const y = (i: number): number => cellsOf(target)[i] as number
  const said = leaveOneOut(c, rows, y)
  const all = rows.map(y)
  if (frame.task === 'classification') {
    const totals = new Map<number, number>()
    for (const v of all) totals.set(v, (totals.get(v) ?? 0) + 1)
    let common = all[0] as number
    for (const [v, m] of totals) if (m > (totals.get(common) as number)) common = v
    const right = new Map<number, number>()
    for (const [at, i] of rows.entries()) {
      const votes = new Map<number, number>()
      for (const v of said[at] as number[]) votes.set(v, (votes.get(v) ?? 0) + 1)
      let guess = common
      let most = 0
      for (const [v, m] of votes)
        if (m > most) {
          guess = v
          most = m
        }
      if (guess === y(i)) right.set(y(i), (right.get(y(i)) ?? 0) + 1)
    }
    return meanOf([...totals].map(([v, m]) => (right.get(v) ?? 0) / m))
  }
  const mean = meanOf(all)
  let residual = 0
  let total = 0
  for (const [at, i] of rows.entries()) {
    const others = said[at] as number[]
    residual += (y(i) - (others.length === 0 ? mean : meanOf(others))) ** 2
    total += (y(i) - mean) ** 2
  }
  return total > 0 ? 1 - residual / total : 0
}

/** Whether every value of the column is the mean target of the rows that carry it: a target encoding of these rows. */
export function isTargetEncoding(frame: Frame, name: string): boolean {
  const c = columnOf(frame, name) as FrameColumn
  const target = columnOf(frame, frame.target as string) as FrameColumn
  if (c.type !== 'numeric') return false
  const sums = new Map<number, { sum: number; count: number }>()
  let same = true
  for (let i = 0; i < frame.n; i++) {
    const v = cellsOf(c)[i] as number
    const y = cellsOf(target)[i] as number
    if (Number.isNaN(v) || Number.isNaN(y)) return false
    if (v !== y) same = false
    const at = sums.get(v)
    if (at === undefined) sums.set(v, { sum: y, count: 1 })
    else {
      at.sum += y
      at.count += 1
    }
  }
  // A copy of the target is found by its score; a column with a value per row says nothing about groups.
  if (same || sums.size < 2 || sums.size > frame.n / 3) return false
  return [...sums].every(([v, { sum, count }]) => Math.abs(v - sum / count) <= 1e-7 * (1 + Math.abs(v)))
}

/** The findings of the columns' scores, and the columns a later model must not be given. */
export function leakFindings(
  frame: Frame,
  scores: readonly { column: string; score: number }[],
): { findings: DataFinding[]; excluded: string[] } {
  if (frame.task === 'none') return { findings: [], excluded: [] }
  const threshold = LEAK_THRESHOLD[frame.task]
  const findings: DataFinding[] = []
  const excluded: string[] = []
  const high = scores.filter((s) => s.score >= threshold)
  const rest = scores.filter((s) => s.score < threshold)
  const best = rest.reduce((m, s) => Math.max(m, s.score), Number.NEGATIVE_INFINITY)
  // Alone among weaker columns it is suspect; where every column does as well, the classes are just easy.
  const alone = rest.length > 0 && best < threshold - 0.05
  const measure = frame.task === 'classification' ? 'balanced accuracy' : 'R squared'
  for (const { column, score } of high) {
    const suspect = alone && proven(score, frame)
    if (suspect) excluded.push(column)
    findings.push(
      finding(
        'leaks',
        'predicts-target',
        suspect ? 'warning' : 'info',
        suspect
          ? `${column} alone predicts ${frame.target} almost perfectly (${measure} ${score.toFixed(3)}); check it is known before the target`
          : `${column} alone predicts ${frame.target} (${measure} ${score.toFixed(3)}), ${alone ? 'on too few rows to call it a leak' : 'as other columns do'}`,
        { column, value: score },
      ),
    )
  }
  for (const { column } of scores) {
    if (!isTargetEncoding(frame, column)) continue
    excluded.push(column)
    findings.push(
      finding(
        'leaks',
        'target-encoding',
        'problem',
        `each value of ${column} is the mean of ${frame.target} over the rows that carry it: an encoding fitted on the rows it is used on`,
        { column, value: 1 },
      ),
    )
  }
  return { findings, excluded: [...new Set(excluded)] }
}

/** Groups that sit in both splits, and test rows from before the end of the training period. */
export function splitLeaks(train: Frame, test: Frame, group?: string, time?: string): DataFinding[] {
  const findings: DataFinding[] = []
  const value = (c: FrameColumn, i: number): string | null => {
    if (c.type === 'text') return c.text[i] ?? null
    const v = cellsOf(c)[i] as number
    if (Number.isNaN(v)) return null
    return c.type === 'categorical' ? (c.levels[v] as string) : String(v)
  }
  if (group !== undefined) {
    const a = columnOf(train, group)
    const b = columnOf(test, group)
    if (a !== undefined && b !== undefined) {
      const known = new Set<string | null>()
      for (let i = 0; i < train.n; i++) known.add(value(a, i))
      known.delete(null)
      const rows: number[] = []
      for (let i = 0; i < test.n; i++) if (known.has(value(b, i))) rows.push(i)
      if (rows.length > 0)
        findings.push(
          finding(
            'leaks',
            'group-overlap',
            'problem',
            `${rows.length} test rows (${percent(rows.length / test.n)}) share a ${group} with training rows; split by ${group}`,
            { column: group, rows, value: rows.length / test.n },
          ),
        )
    }
  }
  if (time !== undefined) {
    const a = columnOf(train, time)
    const b = columnOf(test, time)
    if (a !== undefined && b !== undefined && a.type === 'numeric' && b.type === 'numeric') {
      const last = cellsOf(a).reduce((m, v) => (Number.isNaN(v) ? m : Math.max(m, v)), Number.NEGATIVE_INFINITY)
      const rows: number[] = []
      for (let i = 0; i < test.n; i++) if ((cellsOf(b)[i] as number) < last) rows.push(i)
      if (rows.length > 0)
        findings.push(
          finding(
            'leaks',
            'time-overlap',
            'warning',
            `${rows.length} test rows are earlier than the latest training row by ${time}: the model sees the future`,
            { column: time, rows, value: rows.length / test.n },
          ),
        )
    }
  }
  return findings
}
