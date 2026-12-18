/** Classes with far more rows than others, or with too few to learn from or to measure. */

import { type DataFinding, finding } from './_finding.ts'
import { cellsOf, columnOf, type Frame } from './_frame.ts'

const FEW = 10

/** The class counts of the target: an imbalance above `limit` to one, and classes with fewer than ten rows. */
export function imbalanceFindings(frame: Frame, limit: number): DataFinding[] {
  const y = frame.task === 'classification' ? columnOf(frame, frame.target as string) : undefined
  if (y === undefined) return []
  const rows = y.levels.map(() => [] as number[])
  for (let i = 0; i < frame.n; i++) rows[cellsOf(y)[i] as number]?.push(i)
  const present = rows.map((r, c) => ({ name: y.levels[c] as string, rows: r })).filter((c) => c.rows.length > 0)
  if (present.length === 1)
    return [
      finding('imbalance', 'small-class', 'problem', `${y.name} has one class only: there is nothing to learn`, {
        column: y.name,
        value: 1,
      }),
    ]
  const sizes = present.map((c) => c.rows.length)
  const ratio = Math.max(...sizes) / Math.min(...sizes)
  const counted = present.map((c) => `${c.name}: ${c.rows.length}`).join(', ')
  const findings: DataFinding[] = []
  if (ratio >= limit)
    findings.push(
      finding(
        'imbalance',
        'class-imbalance',
        'warning',
        `the classes are imbalanced ${ratio.toFixed(1)} to 1 (${counted}); accuracy will hide the small one`,
        { column: y.name, value: ratio },
      ),
    )
  for (const c of present)
    if (c.rows.length < FEW)
      findings.push(
        finding(
          'imbalance',
          'small-class',
          'warning',
          `class ${c.name} of ${y.name} has only ${c.rows.length} rows: too few to fit or to measure`,
          { column: y.name, rows: c.rows, value: c.rows.length },
        ),
      )
  return findings
}
