/**
 * Columns that carry nothing (constant, or a row identifier), and missing values: how many, and whether the gaps go
 * with the value of another column, which a fill-in by the column's mean would get wrong.
 */

import { chi2Contingency, holm, mannWhitneyU } from '../stats/tests/index.ts'
import { toFlat } from '../tensor/index.ts'
import { type DataFinding, finding, percent } from './_finding.ts'
import { cellsOf, distinctOf, type Frame, type FrameColumn } from './_frame.ts'

/** Constant and identifier columns. Both are left out of the features of the later checks. */
export function checkColumns(frame: Frame, given: readonly string[]): { findings: DataFinding[]; excluded: string[] } {
  const findings: DataFinding[] = []
  const excluded: string[] = []
  for (const c of frame.columns) {
    // A group or time column is what it is named as.
    if (c.type === 'text' || c.name === frame.target || given.includes(c.name)) continue
    const distinct = distinctOf(c)
    if (distinct <= 1) {
      excluded.push(c.name)
      findings.push(
        finding('columns', 'constant-column', 'warning', `${c.name} has one value only and tells a model nothing`, {
          column: c.name,
          value: distinct,
        }),
      )
    } else if (frame.n >= 20 && isIdentifier(c, frame.n, distinct)) {
      excluded.push(c.name)
      findings.push(
        finding(
          'columns',
          'identifier-column',
          'warning',
          `${c.name} looks like a row identifier: every value is different; drop it before fitting`,
          { column: c.name, value: distinct },
        ),
      )
    }
  }
  return { findings, excluded }
}

/** A category with a level of its own on every row, or whole numbers that count the rows. */
function isIdentifier(c: FrameColumn, n: number, distinct: number): boolean {
  if (distinct !== n) return false
  if (c.type === 'categorical') return true
  let low = Number.POSITIVE_INFINITY
  let high = Number.NEGATIVE_INFINITY
  for (const v of cellsOf(c)) {
    if (!Number.isInteger(v)) return false
    low = Math.min(low, v)
    high = Math.max(high, v)
  }
  return high - low === n - 1
}

/**
 * Missing values by column, and for each column with gaps a test against every other column of whether the rows with a
 * gap differ there (Mann-Whitney for numbers, chi-squared for categories), Holm-corrected over all the tests.
 */
export function checkMissing(
  frame: Frame,
  excluded: readonly string[],
  alpha: number,
): { findings: DataFinding[]; fraction: number[] } {
  const findings: DataFinding[] = []
  const gaps = frame.columns.map((c) => {
    const rows: number[] = []
    for (let i = 0; i < frame.n; i++)
      if (c.type === 'text' ? c.text[i] === null : Number.isNaN(cellsOf(c)[i] as number)) rows.push(i)
    return rows
  })
  const fraction = gaps.map((rows) => rows.length / frame.n)
  const tests: { column: string; other: string; p: number }[] = []
  for (const [j, c] of frame.columns.entries()) {
    const rows = gaps[j] as number[]
    if (rows.length === 0) continue
    const share = fraction[j] as number
    findings.push(
      finding(
        'missing',
        'missing-values',
        share >= 0.05 ? 'warning' : 'info',
        `${c.name} is missing in ${rows.length} of ${frame.n} rows (${percent(share)})`,
        { column: c.name, rows, value: share },
      ),
    )
    if (rows.length < 5 || frame.n - rows.length < 5) continue
    const gap = new Set(rows)
    for (const other of frame.columns) {
      if (other.name === c.name || other.type === 'text' || excluded.includes(other.name)) continue
      const p = associationP(other, gap)
      if (p !== undefined) tests.push({ column: c.name, other: other.name, p })
    }
  }
  if (tests.length > 0) {
    const adjusted = toFlat(holm(tests.map((t) => t.p)))
    const best = new Map<string, { other: string; p: number }>()
    for (const [i, t] of tests.entries()) {
      const p = adjusted[i] as number
      if (p < alpha && p < (best.get(t.column)?.p ?? Number.POSITIVE_INFINITY))
        best.set(t.column, { other: t.other, p })
    }
    for (const [column, { other, p }] of best) {
      const onTarget = other === frame.target ? ' (the target: the gaps themselves predict it)' : ''
      findings.push(
        finding(
          'missing',
          'missing-depends',
          'warning',
          `the gaps in ${column} are not random: rows with a gap differ in ${other}${onTarget}`,
          { column, value: fraction[frame.columns.findIndex((c) => c.name === column)] as number, pValue: p },
        ),
      )
    }
  }
  return { findings, fraction }
}

/** Do the rows with a gap differ from the others in this column? The p-value, or nothing when it cannot be asked. */
function associationP(other: FrameColumn, gap: ReadonlySet<number>): number | undefined {
  const inside: number[] = []
  const outside: number[] = []
  for (let i = 0; i < (other.values.shape[0] ?? 0); i++) {
    const v = cellsOf(other)[i] as number
    if (!Number.isNaN(v)) (gap.has(i) ? inside : outside).push(v)
  }
  if (inside.length < 2 || outside.length < 2) return undefined
  if (other.type === 'numeric') {
    const p = mannWhitneyU(inside, outside).pValue
    return Number.isFinite(p) ? p : undefined
  }
  const counts = levelCounts(inside, outside)
  if (counts[0]?.length === 1) return undefined
  const p = chi2Contingency(counts).pValue
  return Number.isFinite(p) ? p : undefined
}

/** The `2 x L` table of the counts of the levels present in either of two samples of level codes. */
export function levelCounts(first: readonly number[], second: readonly number[]): number[][] {
  const levels = [...new Set([...first, ...second])].sort((a, b) => a - b)
  const count = (sample: readonly number[]): number[] => {
    const at = new Map<number, number>(levels.map((v) => [v, 0]))
    for (const v of sample) at.set(v, (at.get(v) as number) + 1)
    return levels.map((v) => at.get(v) as number)
  }
  return [count(first), count(second)]
}
