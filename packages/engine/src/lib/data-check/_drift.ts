/**
 * A second split against the first. Column by column, a two-sample test of the values (Kolmogorov-Smirnov for numbers,
 * chi-squared for categories) and of the share of gaps, corrected for how many were asked; levels and columns one split
 * has and the other lacks. Then what column by column cannot see: whether a model can tell the two splits apart from
 * all the columns together, and whether a model fitted on the first split does worse on the second than on rows of the
 * first it never saw.
 */

import { meanOf, quantilesOf } from '../base/index.ts'
import { populationStabilityIndex } from '../learn/drift.ts'
import { chi2Contingency, holm, ks2samp, mannWhitneyU } from '../stats/tests/index.ts'
import { toFlat } from '../tensor/index.ts'
import { type DataFinding, finding, percent } from './_finding.ts'
import { cellsOf, columnOf, type Frame, type FrameColumn } from './_frame.ts'
import { levelCounts } from './_missing.ts'

/** The test of one column between two splits. */
export interface ColumnTest {
  readonly column: string
  readonly what: 'values' | 'gaps'
  /** The distance between the splits: Kolmogorov-Smirnov D, total variation, or the change in the share of gaps. */
  readonly statistic: number
  readonly pValue: number
}

/** The smallest distance worth acting on: a large sample makes tiny differences significant. */
const EFFECT = 0.1

const present = (c: FrameColumn): number[] => cellsOf(c).filter((v) => !Number.isNaN(v))

/** The tests of one column: its values, and its share of gaps when either split has any. */
export function columnTests(train: Frame, test: Frame, name: string): ColumnTest[] {
  const a = columnOf(train, name) as FrameColumn
  const b = columnOf(test, name) as FrameColumn
  const x = present(a)
  const y = present(b)
  const tests: ColumnTest[] = []
  if (x.length >= 2 && y.length >= 2) {
    if (a.type === 'numeric') {
      const r = ks2samp(x, y)
      tests.push({ column: name, what: 'values', statistic: r.statistic, pValue: r.pValue })
    } else {
      const [p = [], q = []] = levelCounts(x, y)
      const statistic = p.reduce((s, v, i) => s + Math.abs(v / x.length - (q[i] as number) / y.length), 0) / 2
      if (p.length > 1) tests.push({ column: name, what: 'values', statistic, pValue: chi2Contingency([p, q]).pValue })
    }
  }
  const gapsA = train.n - x.length
  const gapsB = test.n - y.length
  if (gapsA + gapsB > 0 && x.length + y.length > 0) {
    const table = [
      [gapsA, x.length],
      [gapsB, y.length],
    ]
    const statistic = Math.abs(gapsA / train.n - gapsB / test.n)
    tests.push({ column: name, what: 'gaps', statistic, pValue: chi2Contingency(table).pValue })
  }
  return tests
}

/** What the column tests found, the p-values Holm-corrected over all of them. */
export function columnFindings(train: Frame, test: Frame, tests: readonly ColumnTest[], alpha: number): DataFinding[] {
  const findings: DataFinding[] = []
  if (tests.length === 0) return findings
  const adjusted = toFlat(holm(tests.map((t) => (Number.isFinite(t.pValue) ? t.pValue : 1))))
  for (const [i, t] of tests.entries()) {
    const p = adjusted[i] as number
    if (p >= alpha) continue
    const target = t.column === train.target
    const severity = t.statistic >= EFFECT ? 'warning' : 'info'
    const rest = { column: t.column, value: t.statistic, pValue: p }
    if (t.what === 'gaps') {
      findings.push(
        finding(
          'drift',
          'missing-drift',
          severity,
          `the share of gaps in ${t.column} differs between the splits`,
          rest,
        ),
      )
      continue
    }
    const a = columnOf(train, t.column) as FrameColumn
    const psi =
      a.type === 'numeric'
        ? `, PSI ${populationStabilityIndex(present(a), present(columnOf(test, t.column) as FrameColumn)).psi.toFixed(2)}`
        : ''
    findings.push(
      finding(
        'drift',
        target ? 'target-drift' : 'column-drift',
        severity,
        `${target ? 'the target' : t.column} is distributed differently in the two splits (distance ${t.statistic.toFixed(2)}${psi})`,
        rest,
      ),
    )
  }
  return findings
}

/** Columns and levels that one split has and the other does not. */
export function schemaFindings(train: Frame, test: Frame): DataFinding[] {
  const findings: DataFinding[] = []
  const say = (column: string, message: string): void => {
    findings.push(finding('drift', 'schema-drift', 'problem', message, { column }))
  }
  for (const a of train.columns) {
    const b = columnOf(test, a.name)
    if (b === undefined) {
      if (a.name !== train.target) say(a.name, `the test split has no column ${a.name}`)
    } else if (a.type !== b.type) say(a.name, `${a.name} is ${a.type} in training and ${b.type} in the test split`)
    else if (a.type === 'categorical' && a.name !== train.target) {
      const rows: number[] = []
      for (let i = 0; i < test.n; i++) if ((cellsOf(b)[i] as number) >= a.levels.length) rows.push(i)
      if (rows.length > 0) {
        const levels = b.levels.slice(a.levels.length).slice(0, 5).join(', ')
        findings.push(
          finding(
            'drift',
            'unseen-level',
            'warning',
            `${rows.length} test rows have a level of ${a.name} that training never saw (${levels})`,
            { column: a.name, rows, value: rows.length / test.n },
          ),
        )
      }
    }
  }
  for (const b of test.columns)
    if (columnOf(train, b.name) === undefined) say(b.name, `the training split has no column ${b.name}`)
  return findings
}

/** How well the splits can be told apart, from the out-of-fold probability each row is given of being a test row. */
export function jointFindings(ofTrain: readonly number[], ofTest: readonly number[], alpha: number): DataFinding[] {
  const u = mannWhitneyU(ofTest, ofTrain, { alternative: 'greater' })
  const auc = u.statistic / (ofTrain.length * ofTest.length)
  if (!(u.pValue < alpha) || auc < 0.6) return []
  return [
    finding(
      'drift',
      'joint-drift',
      'warning',
      `a model can tell the splits apart from the columns together (AUC ${auc.toFixed(2)}, 0.5 is chance)`,
      { value: auc, pValue: u.pValue },
    ),
  ]
}

/** Whether the losses on the second split are larger than those on unseen rows of the first. */
export function relationFindings(
  inside: readonly number[],
  outside: readonly number[],
  task: string,
  alpha: number,
): DataFinding[] {
  if (inside.length < 2 || outside.length < 2) return []
  const test = mannWhitneyU(outside, inside, { alternative: 'greater' })
  const [a = 0] = task === 'classification' ? [meanOf(inside)] : quantilesOf(inside, [0.5])
  const [b = 0] = task === 'classification' ? [meanOf(outside)] : quantilesOf(outside, [0.5])
  const material = task === 'classification' ? b - a >= 0.05 : b >= 1.25 * a
  if (!(test.pValue < alpha) || !material) return []
  const told =
    task === 'classification'
      ? `puts ${percent(b)} of its probability on the wrong classes, against ${percent(a)}`
      : `has a median error of ${b.toPrecision(3)}, against ${a.toPrecision(3)}`
  return [
    finding(
      'drift',
      'relation-drift',
      'warning',
      `a model fitted on the training split ${told} on unseen training rows: the relation to the target, or where the rows lie, has moved`,
      { value: b - a, pValue: test.pValue },
    ),
  ]
}
