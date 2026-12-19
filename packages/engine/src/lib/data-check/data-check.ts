/**
 * A report on a dataset before anything is trained on it: columns that carry nothing, gaps, copies, leaks, labels that
 * look wrong, outliers, imbalance, and, given a test split, where the two differ. It runs as an algorithm, one check (or
 * one column, or one fold) per step, so it can be stepped, stopped and watched: every step says what it looked at and
 * what it found. The pieces are the library's own: two-sample and contingency tests, cross-validated nearest
 * neighbours, a minimum covariance determinant fit and the population stability index.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import type { Estimator } from '../estimator/index.ts'
import { kNeighboursClassifier, kNeighboursRegressor } from '../learn/neighbours.ts'
import { foldIn, type Key } from '../random/index.ts'
import { dict } from '../space/index.ts'
import {
  arange,
  concat,
  isnan,
  less,
  logicalAnd,
  logicalNot,
  nonzero,
  ones,
  reshape,
  scatter,
  sliceAxis,
  type Tensor,
  tensor,
  toFlat,
  unstack,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Config,
  type CountSteps,
  channelSources,
  channels,
  channelWriter,
  defineMethod,
  type Method,
  type ObservableMethod,
  observableMethod,
  onceChannel,
  onlyWhen,
  type RealSteps,
  runAlgorithm,
  type Stepped,
  stepChannel,
  stepChannels,
  valueTypes,
  withContract,
} from '../trace/index.ts'
import { designOf, featureColumns } from './_design.ts'
import {
  type ColumnTest,
  columnFindings,
  columnTests,
  jointFindings,
  relationFindings,
  schemaFindings,
} from './_drift.ts'
import { exactDuplicates, nearDuplicates, splitOverlap } from './_duplicates.ts'
import type { DataCheckName, DataFinding } from './_finding.ts'
import { alignTo, type CheckTask, cellsOf, columnOf, type DataCheckInput, type Frame, frameOf } from './_frame.ts'
import { imbalanceFindings } from './_imbalance.ts'
import { type LabelFold, labelFindings, labelFolds, predictFold, targetFindings } from './_labels.ts'
import { leakFindings, oneColumnScore, scorable, splitLeaks } from './_leaks.ts'
import { checkColumns, checkMissing } from './_missing.ts'
import { columnOutliers, rowOutliers } from './_outliers.ts'

export type { ColumnTest } from './_drift.ts'
export type { DataCheckName, DataFinding, FindingKind, Severity } from './_finding.ts'
export type { CheckTask, DataCheckInput } from './_frame.ts'

/** What to check and how strictly. */
export interface DataCheckOptions {
  /** The column to predict; default the table's own target. */
  readonly target?: string
  /** Read the target as classes or as numbers; default from the column. */
  readonly task?: 'classification' | 'regression'
  /** A second split to compare with: the test or live data, with the same columns. */
  readonly test?: DataCheckInput
  /** A column naming the group of a row (a patient, a user): not a feature, and not to be in both splits. */
  readonly group?: string
  /** A numeric column of times: not a feature, and test rows should not be earlier than training rows. */
  readonly time?: string
  /** The checks to run; default all that the data allows. */
  readonly checks?: readonly DataCheckName[]
  /** The chance that a test calls clean data faulty (default 0.01). */
  readonly alpha?: number
  /** The model behind the label check and the drift comparison; default nearest neighbours, a tenth of the rows up to 20. */
  readonly model?: Estimator
  /** The folds of cross-validation (default 5). */
  readonly folds?: number
  /** How sure the model must be of another class to make a label suspect (default 0.75). */
  readonly labelConfidence?: number
  /** The share of all disagreements the confident ones must make before the labels are warned of (default 0.65). */
  readonly labelShare?: number
  /** The ratio of the largest class to the smallest that counts as imbalance (default 4). */
  readonly maxImbalance?: number
  /** The key the folds and the robust fit draw from (default `key(0)`). */
  readonly key?: Key
}

/** The report: what was read and everything found. */
export interface DataReport {
  readonly rows: number
  readonly columns: readonly string[]
  readonly target: string | null
  readonly task: CheckTask
  readonly findings: readonly DataFinding[]
  /** True when nothing is worse than a fact to know. */
  readonly ok: boolean
}

/** Where a check run stands: the steps taken and what they found. Plain data. */
export interface DataCheckState {
  readonly at: number
  readonly findings: readonly DataFinding[]
  /** Columns no model is given: constants, identifiers and leaks. */
  readonly left: readonly string[]
  /** Rows with an outlying value in some column. */
  readonly flagged: readonly number[]
  readonly scores: readonly { readonly column: string; readonly score: number }[]
  /** The out-of-fold prediction of each row: a probability per class, or the number. */
  readonly predicted: readonly (readonly [number, readonly number[]])[]
  readonly tests: readonly ColumnTest[]
}

/** What a check run can report. */
export interface DataCheckChannels {
  readonly 'check/name': Stepped<readonly string[]>
  readonly 'check/findings': CountSteps
  readonly finding: Stepped<readonly (readonly DataFinding[])[]>
  readonly 'missing/fraction': Tensor<'float64'>
  readonly 'leak/column': Stepped<readonly string[]>
  readonly 'leak/score': RealSteps
  readonly 'labels/fold': CountSteps
  readonly 'labels/suspicion': Tensor<'float64'>
  readonly 'outliers/score': Tensor<'float64'>
  readonly 'outliers/distance': Tensor<'float64'>
  readonly 'drift/column': Stepped<readonly string[]>
  readonly 'drift/statistic': RealSteps
  readonly 'drift/pValue': RealSteps
}

/** The paths a check run logs. */
export type DataCheckPath = keyof DataCheckChannels

const COLUMNS = 'a target and the leak check'
const LABELS = 'a target and the label check'
const SPLIT = 'a test split'

/** The channels of a data check. */
export const dataCheckChannels: ChannelTable<DataCheckChannels> = {
  'check/name': stepChannel('the check the step ran', valueTypes.text()),
  'check/findings': stepChannels.integer('the findings so far'),
  finding: onlyWhen(
    'a step that finds something',
    stepChannel(
      'the findings the step made',
      valueTypes.list(
        valueTypes.record({
          check: valueTypes.text('which check'),
          kind: valueTypes.text('what was found'),
          severity: valueTypes.text('info, warning or problem'),
          column: valueTypes.nullable(valueTypes.text(), 'the column concerned'),
          rows: valueTypes.list(valueTypes.integer(), 'the rows concerned'),
          value: valueTypes.real('the headline number'),
          pValue: valueTypes.nullable(valueTypes.real(), 'the p-value of the test'),
          message: valueTypes.text('in words'),
        }),
      ),
    ),
  ),
  'missing/fraction': onlyWhen(
    'the missing-value check',
    onceChannel('the share of rows missing in each column', valueTypes.float64(['columns'])),
  ),
  'leak/column': onlyWhen(COLUMNS, stepChannel('the column scored alone', valueTypes.text())),
  'leak/score': onlyWhen(
    COLUMNS,
    stepChannels.real('how well it alone predicts the target, leaving each row out', 'lower'),
  ),
  'labels/fold': onlyWhen(LABELS, stepChannels.integer('the fold just predicted')),
  'labels/suspicion': onlyWhen(
    LABELS,
    onceChannel(
      'how much the out-of-fold model doubts each label (NaN where there is none)',
      valueTypes.float64(['rows']),
    ),
  ),
  'outliers/score': onlyWhen(
    'the outlier check',
    onceChannel('the largest robust z of each row over its columns', valueTypes.float64(['rows'])),
  ),
  'outliers/distance': onlyWhen(
    'the outlier check',
    onceChannel('the robust Mahalanobis distance of each row (NaN where not computed)', valueTypes.float64(['rows'])),
  ),
  'drift/column': onlyWhen(SPLIT, stepChannel('the column compared', valueTypes.text())),
  'drift/statistic': onlyWhen(SPLIT, stepChannels.real('the distance between the splits in that column', 'lower')),
  'drift/pValue': onlyWhen(SPLIT, stepChannels.real('the p-value of its test, before correction', 'higher')),
}

type Write = ReturnType<typeof channelWriter<DataCheckChannels>>

interface Job {
  readonly name: string
  readonly run: (state: DataCheckState, write: Write) => Partial<DataCheckState>
}

const ALL: readonly DataCheckName[] = [
  'columns',
  'missing',
  'duplicates',
  'leaks',
  'labels',
  'outliers',
  'imbalance',
  'drift',
]

/** The steps of a check run over this data. */
function jobsOf(data: DataCheckInput, options: DataCheckOptions): { train: Frame; jobs: Job[] } {
  const train = frameOf(data, options.target, options.task)
  const test =
    options.test === undefined
      ? undefined
      : alignTo(train, frameOf(options.test, columnName(options.test, train.target), undefined))
  const wanted = new Set(options.checks ?? ALL)
  for (const name of wanted)
    if (!ALL.includes(name)) throw new OmaiError('value', `dataCheck: no check ${name} (there are ${ALL.join(', ')})`)
  const group = options.group
  const time = options.time
  for (const name of [group, time])
    if (name !== undefined && columnOf(train, name) === undefined)
      throw new OmaiError('value', `dataCheck: no column ${name}`)
  const alpha = options.alpha ?? 0.01
  const root = resolveKey(options, 'dataCheck')
  const given = [group, time].filter((v) => v !== undefined)
  const skipped = (state: DataCheckState): Set<string> => new Set([...state.left, ...given])
  const supervised = train.task !== 'none'
  const y: Tensor = supervised ? (columnOf(train, train.target as string)?.values ?? zeros([0])) : zeros([0])
  // The rows that have a target.
  const withTarget = toFlat(nonzero(logicalNot(isnan(y)))[0] as Tensor)
  const classes = train.task === 'classification' ? (columnOf(train, train.target as string)?.levels.length ?? 0) : 0
  const k = Math.max(1, Math.min(20, Math.max(3, Math.floor(train.n / 10)), Math.floor(train.n / 2)))
  const model =
    options.model ?? (classes > 0 ? kNeighboursClassifier({ nNeighbors: k }) : kNeighboursRegressor({ nNeighbors: k }))
  const jobs: Job[] = []

  if (wanted.has('columns'))
    jobs.push({
      name: 'columns',
      run: (state) => {
        const found = checkColumns(train, given)
        return { findings: [...state.findings, ...found.findings], left: [...state.left, ...found.excluded] }
      },
    })
  if (wanted.has('missing'))
    jobs.push({
      name: 'missing',
      run: (state, write) => {
        const found = checkMissing(train, state.left, alpha)
        write('missing/fraction', () => tensor(found.fraction))
        return { findings: [...state.findings, ...found.findings] }
      },
    })
  if (wanted.has('duplicates'))
    jobs.push({
      name: 'duplicates',
      run: (state) => {
        const skip = skipped(state)
        return {
          findings: [
            ...state.findings,
            ...exactDuplicates(train, skip, alpha),
            ...nearDuplicates(train, skip, alpha),
            ...(test === undefined ? [] : splitOverlap(train, test, skip, alpha)),
          ],
        }
      },
    })
  if (wanted.has('leaks') && supervised) {
    // Columns already left out (identifiers, constants) are passed over when their step comes.
    for (const column of scorable(train, new Set(given)))
      jobs.push({
        name: `leaks: ${column}`,
        run: (state, write) => {
          if (state.left.includes(column)) return {}
          const score = oneColumnScore(train, column)
          write('leak/column', () => column)
          write('leak/score', () => score)
          return { scores: [...state.scores, { column, score }] }
        },
      })
    jobs.push({
      name: 'leaks',
      run: (state) => {
        const found = leakFindings(train, state.scores)
        const splits = test === undefined ? [] : splitLeaks(train, test, group, time)
        return {
          findings: [...state.findings, ...found.findings, ...splits],
          left: [...state.left, ...found.excluded],
        }
      },
    })
  }

  const relation = wanted.has('drift') && test !== undefined && supervised && columnOf(test, train.target as string)
  if (supervised && (wanted.has('labels') || relation)) {
    const folds: LabelFold[] = labelFolds(withTarget, y, train.task, options.folds ?? 5, foldIn(root, 1))
    for (const [f, fold] of folds.entries())
      jobs.push({
        name: `labels: fold ${f + 1} of ${folds.length}`,
        run: (state, write) => {
          const skip = skipped(state)
          if (featureColumns(train, skip).length === 0) return {}
          const X = designOf(train, train, skip)
          const out = predictFold(model, X, y, fold, classes, foldIn(root, 2 + f))
          write('labels/fold', () => f)
          const chances = unstack(out, 0).map((chance) => toFlat(chance))
          return {
            predicted: [...state.predicted, ...fold.test.map((row, i) => [row, chances[i] as number[]] as const)],
          }
        },
      })
  }
  if (wanted.has('labels') && supervised)
    jobs.push({
      name: 'labels',
      run: (state, write) => {
        if (state.predicted.length === 0) return {}
        const predicted = new Map(state.predicted)
        const target = train.target as string
        const found =
          classes > 0
            ? labelFindings(predicted, y, options.labelConfidence ?? 0.75, options.labelShare ?? 0.65, target)
            : targetFindings(predicted, y, designOf(train, train, skipped(state)), alpha, target)
        write('labels/suspicion', () => found.suspicion)
        return { findings: [...state.findings, ...found.findings] }
      },
    })
  if (wanted.has('outliers'))
    jobs.push({
      name: 'outliers: columns',
      run: (state, write) => {
        const found = columnOutliers(train, skipped(state), alpha)
        write('outliers/score', () => found.score)
        return { findings: [...state.findings, ...found.findings], flagged: [...found.flagged] }
      },
    })
  if (wanted.has('outliers'))
    jobs.push({
      name: 'outliers: rows',
      run: (state, write) => {
        const found = rowOutliers(train, skipped(state), new Set(state.flagged), alpha, foldIn(root, 100))
        write('outliers/distance', () => found.distance)
        return { findings: [...state.findings, ...found.findings] }
      },
    })
  if (wanted.has('imbalance') && train.task === 'classification')
    jobs.push({
      name: 'imbalance',
      run: (state) => ({
        findings: [...state.findings, ...imbalanceFindings(train, options.maxImbalance ?? 4)],
      }),
    })

  if (wanted.has('drift') && test !== undefined) addDrift(jobs, train, test, { alpha, root, given, model, classes, k })
  return { train, jobs }
}

/** The name of the target in a second split, if it has it. */
function columnName(data: DataCheckInput, target: string | null): string | undefined {
  if (target === null) return undefined
  if (data.kind !== 'table') return undefined
  return target in data.columns ? target : undefined
}

interface DriftSettings {
  readonly alpha: number
  readonly root: Key
  readonly given: readonly string[]
  readonly model: Estimator
  readonly classes: number
  readonly k: number
}

function addDrift(jobs: Job[], train: Frame, test: Frame, settings: DriftSettings): void {
  const { alpha, root, given, model, classes, k } = settings
  // Identifiers differ between any two splits, and groups and times are meant to.
  const identifiers = (state: DataCheckState): Set<string> =>
    new Set([...given, ...state.findings.filter((f) => f.kind === 'identifier-column').map((f) => f.column as string)])
  for (const c of train.columns) {
    const other = columnOf(test, c.name)
    if (c.type === 'text' || other === undefined || other.type !== c.type) continue
    jobs.push({
      name: `drift: ${c.name}`,
      run: (state, write) => {
        if (identifiers(state).has(c.name)) return {}
        const tests = columnTests(train, test, c.name)
        const values = tests.find((t) => t.what === 'values')
        if (values !== undefined) {
          write('drift/column', () => c.name)
          write('drift/statistic', () => values.statistic)
          write('drift/pValue', () => values.pValue)
        }
        return { tests: [...state.tests, ...tests] }
      },
    })
  }
  jobs.push({
    name: 'drift: columns',
    run: (state) => ({
      findings: [...state.findings, ...columnFindings(train, test, state.tests, alpha), ...schemaFindings(train, test)],
    }),
  })
  jobs.push({
    name: 'drift: together',
    run: (state) => {
      const skip = new Set([...identifiers(state), ...state.left.filter((name) => !columnConstant(state, name))])
      const shared = new Set([
        ...skip,
        ...train.columns.filter((c) => columnOf(test, c.name)?.type !== c.type).map((c) => c.name),
      ])
      if (featureColumns(train, shared).length === 0 || Math.min(train.n, test.n) < 10) return {}
      const X = concat([designOf(train, train, shared), designOf(train, test, shared)], 0) as Tensor
      // Which split each row came from, and how likely a model out of fold thinks it came from the test split.
      const side = concat([zeros([train.n]), ones([test.n])], 0) as Tensor
      const all = arange(train.n + test.n)
      const teller = kNeighboursClassifier({ nNeighbors: Math.max(5, k) })
      let chance: Tensor = zeros([train.n + test.n])
      for (const [f, fold] of labelFolds(all, side, 'classification', 5, foldIn(root, 200)).entries()) {
        const out = predictFold(teller, X, side, fold, 2, foldIn(root, 201 + f))
        const rows = tensor(
          fold.test.map((row) => [row]),
          { dtype: 'int32' },
        )
        chance = scatter(chance, rows, reshape(sliceAxis(out, 1, 1, 2), [fold.test.length])) as Tensor
      }
      const probabilities = toFlat(chance)
      return {
        findings: [
          ...state.findings,
          ...jointFindings(probabilities.slice(0, train.n), probabilities.slice(train.n), alpha),
        ],
      }
    },
  })
  const theirs = train.target === null ? undefined : columnOf(test, train.target)
  if (train.task === 'none' || theirs === undefined) return
  jobs.push({
    name: 'drift: relation',
    run: (state) => {
      if (state.predicted.length === 0) return {}
      const skip = new Set([...state.left, ...given])
      const own = columnOf(train, train.target as string)
      const y = own?.values ?? zeros([0])
      const yCells = own === undefined ? [] : cellsOf(own)
      // The rows with a target, and for a classifier a code the training split knows.
      const usable = (values: Tensor): number[] => {
        const present = logicalNot(isnan(values))
        const known = classes === 0 ? present : logicalAnd(present, less(values, classes))
        return toFlat(nonzero(known)[0] as Tensor)
      }
      const fold = { train: usable(y), test: usable(theirs.values) }
      if (fold.test.length === 0) return {}
      const X = concat([designOf(train, train, skip), designOf(train, test, skip)], 0) as Tensor
      const both = concat([y, theirs.values], 0) as Tensor
      const shifted = { train: fold.train, test: fold.test.map((i) => train.n + i) }
      const out = predictFold(model, X, both, shifted, classes, foldIn(root, 300))
      const chances = unstack(out, 0).map((chance) => toFlat(chance))
      const loss = (actual: number, p: readonly number[]): number =>
        classes > 0 ? 1 - (p[actual] as number) : Math.abs(actual - (p[0] as number))
      const inside = state.predicted.map(([row, p]) => loss(yCells[row] as number, p))
      const outside = fold.test.map((i, at) => loss(cellsOf(theirs)[i] as number, chances[at] as number[]))
      return { findings: [...state.findings, ...relationFindings(inside, outside, train.task, alpha)] }
    },
  })
}

/** Whether a column was left out for being constant: a constant in training can still differ in the test split. */
function columnConstant(state: DataCheckState, name: string): boolean {
  return state.findings.some((f) => f.kind === 'constant-column' && f.column === name)
}

/** The algorithm of a check run, and what it was built from. */
export interface DataCheckAlgorithm extends Algorithm<DataCheckState, DataCheckPath> {
  /** The number of steps a full run takes. */
  readonly steps: number
  /** The report of a state: of a finished run, or of one stopped part way. */
  report(state: DataCheckState): DataReport
}

/**
 * The data check as an algorithm: one check, column or fold per step.
 *
 * @param data - A table (as `readTable` gives it), or classification or regression data.
 * @param options - The target, a test split, the group and time columns and the thresholds.
 * @returns The algorithm, with the number of its steps and `report(state)`.
 * @throws OmaiError with code `value` for a column or check that is not there.
 * @example
 * ```ts
 * import { dataCheckAlgorithm } from 'omai-engine/data-check'
 * import { readTable } from 'omai-engine/data'
 * import { iterate } from 'omai-engine/trace'
 * const table = readTable('a,b\n1,x\n2,x\n3,x\n4,x')
 * const check = dataCheckAlgorithm(table)
 * const states = Array.from(iterate(check, { maxSteps: check.steps }))
 * check.report(states.at(-1).state).findings.map((f) => f.kind) // => ['constant-column']
 * ```
 */
export function dataCheckAlgorithm(data: DataCheckInput, options: DataCheckOptions = {}): DataCheckAlgorithm {
  const { train, jobs } = jobsOf(data, options)
  const report = (state: DataCheckState): DataReport => ({
    rows: train.n,
    columns: train.columns.map((c) => c.name),
    target: train.target,
    task: train.task,
    findings: state.findings,
    ok: state.findings.every((f) => f.severity === 'info'),
  })
  return {
    name: 'data-check',
    config: { steps: jobs.length, rows: train.n, columns: train.columns.length, alpha: options.alpha ?? 0.01 },
    schema: withContract(channels({}), channelSources(dataCheckChannels)),
    steps: jobs.length,
    report,
    init: () => ({ at: 0, findings: [], left: [], flagged: [], scores: [], predicted: [], tests: [] }),
    step: (state, ctx) => {
      const job = jobs[state.at]
      if (job === undefined) return state
      const write = channelWriter(ctx, dataCheckChannels)
      const patch = job.run(state, write)
      const next = { ...state, ...patch, at: state.at + 1 }
      write('check/name', () => job.name)
      write('check/findings', () => next.findings.length)
      if (next.findings.length > state.findings.length)
        write('finding', () => next.findings.slice(state.findings.length))
      return next
    },
    done: (state) => (state.at >= jobs.length ? 'completed' : undefined),
    reason: (state) => `all ${jobs.length} steps of the check were run: ${state.findings.length} findings`,
    serialise: (state) => state as unknown as Json,
    deserialise: (json) => json as unknown as DataCheckState,
  }
}

/** A data check as a method, for sessions. */
export type DataCheckMethod = ObservableMethod<
  Method<DataCheckState, Config, DataCheckPath> & {
    /** The number of steps a full run takes. */
    readonly steps: number
    report(state: DataCheckState): DataReport
  },
  DataCheckChannels
>

/**
 * The data check as a method: run it in a session, switch on channels with `withObservables` and read the report of
 * any state.
 *
 * @param data - A table (as `readTable` gives it), or classification or regression data.
 * @param options - As {@link dataCheckAlgorithm}.
 * @returns The method.
 * @index algorithm Check a dataset in a session, with channels for every step.
 * @example
 * ```ts
 * import { dataCheckMethod } from 'omai-engine/data-check'
 * import { readTable } from 'omai-engine/data'
 * import { session } from 'omai-engine/trace'
 * const check = dataCheckMethod(readTable('a,b\n1,x\n2,x\n3,x\n4,x'))
 * const watched = check.withObservables({ fit: { 'check/name': true } })
 * const run = session(watched, { mode: 'eager', steps: check.steps })
 * watched.observed(run.run())['check/name'].values.slice(0, 2) // => ['columns', 'missing']
 * check.report(run.state).ok // => false
 * ```
 */
export function dataCheckMethod(data: DataCheckInput, options: DataCheckOptions = {}): DataCheckMethod {
  const algorithm = dataCheckAlgorithm(data, options)
  const method = defineMethod<DataCheckState, Config, DataCheckPath>({
    name: algorithm.name,
    config: dict({}),
    make: () => algorithm,
    contract: channelSources(dataCheckChannels),
  })
  return observableMethod({ ...method, steps: algorithm.steps, report: algorithm.report }, dataCheckChannels)
}

/**
 * Check a dataset for faults before training on it: constant and identifier columns, gaps and whether they are random,
 * exact and near copies, columns that leak the target and encodings fitted on their own rows, labels or targets that look
 * wrong, outliers in one column or several, class imbalance, and, with `test`, copies across the splits, shared groups,
 * time overlap, and drift in one column, in all of them together and in the relation to the target.
 *
 * Every finding says which check made it, how much it matters, the column and rows concerned and, where it rests on a
 * test, the p-value. Noise in labels cannot be told from overlapping classes with certainty: where the classes overlap,
 * confident disagreements are listed as information and not warned of.
 *
 * @param data - A table (as `readTable` gives it), or classification or regression data.
 * @param options - The target, a test split, the group and time columns and the thresholds.
 * @returns The report.
 * @index function Report a dataset's faults: leaks, drift, label errors, duplicates, outliers.
 * @example
 * ```ts
 * import { dataCheck } from 'omai-engine/data-check'
 * import { readTable } from 'omai-engine/data'
 * import { arange, toFlat } from 'omai-engine/tensor'
 * const rows = toFlat(arange(40)).map((i) => `${i % 7},${(i * 13) % 11},${i < 34 ? 'no' : 'yes'}`)
 * const report = dataCheck(readTable(['size,price,sold', ...rows].join('\n'), { target: 'sold' }), { checks: ['imbalance'] })
 * report.findings.map((f) => [f.kind, f.severity]) // => [['class-imbalance', 'warning'], ['small-class', 'warning']]
 * ```
 */
export function dataCheck(data: DataCheckInput, options: DataCheckOptions = {}): DataReport {
  const algorithm = dataCheckAlgorithm(data, options)
  const run = runAlgorithm(algorithm, { seed: 0, maxSteps: Math.max(1, algorithm.steps) })
  return algorithm.report(run.state)
}
