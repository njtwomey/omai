/** The shape of one finding, which every check returns. */

/** The checks of a data report, in the order they run. */
export type DataCheckName =
  | 'columns'
  | 'missing'
  | 'duplicates'
  | 'leaks'
  | 'labels'
  | 'outliers'
  | 'imbalance'
  | 'drift'

/** What was found. */
export type FindingKind =
  | 'constant-column'
  | 'identifier-column'
  | 'missing-values'
  | 'missing-depends'
  | 'duplicate-rows'
  | 'near-duplicate-rows'
  | 'repeated-rows'
  | 'predicts-target'
  | 'target-encoding'
  | 'split-overlap'
  | 'group-overlap'
  | 'time-overlap'
  | 'label-errors'
  | 'target-errors'
  | 'outlier-values'
  | 'outlier-rows'
  | 'class-imbalance'
  | 'small-class'
  | 'column-drift'
  | 'target-drift'
  | 'missing-drift'
  | 'unseen-level'
  | 'schema-drift'
  | 'joint-drift'
  | 'relation-drift'

/** How much a finding matters: `info` is a fact to know, `warning` to look at, `problem` to fix before training. */
export type Severity = 'info' | 'warning' | 'problem'

/** One finding of a data report. */
export interface DataFinding {
  readonly check: DataCheckName
  readonly kind: FindingKind
  readonly severity: Severity
  /** The column concerned, or `null` when the finding is about rows or the whole table. */
  readonly column: string | null
  /** The rows concerned (of the test split for a finding about it), most suspect first; empty when not about rows. */
  readonly rows: readonly number[]
  /** The headline number: a share of rows, a score, a distance (the message says which). */
  readonly value: number
  /** The p-value of the test behind it, or `null` when it is not a test. */
  readonly pValue: number | null
  readonly message: string
}

/** A finding with the fields that are usually empty filled in. */
export function finding(
  check: DataCheckName,
  kind: FindingKind,
  severity: Severity,
  message: string,
  rest: { column?: string; rows?: readonly number[]; value?: number; pValue?: number } = {},
): DataFinding {
  return {
    check,
    kind,
    severity,
    column: rest.column ?? null,
    rows: rest.rows ?? [],
    value: rest.value ?? 0,
    pValue: rest.pValue ?? null,
    message,
  }
}

/** A share as a percentage for a message. */
export const percent = (share: number): string => `${(100 * share).toFixed(share < 0.01 ? 2 : 1)}%`
