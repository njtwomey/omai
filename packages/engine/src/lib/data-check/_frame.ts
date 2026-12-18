/**
 * What the checks read: a dataset as named columns of numbers, level codes or text, with the column to predict and the
 * task it makes. Built from a table (as `readTable` gives it) or from classification and regression data. A second
 * table (the test split) is coded with the levels of the first, so that a level means the same number in both.
 */

import { OmaiError, quantilesOf } from '../base/index.ts'
import type { TableData, TabularData } from '../data/index.ts'
import {
  cast,
  isnan,
  less,
  primalOf,
  reshape,
  searchsorted,
  sliceAxis,
  type Tensor,
  tensor,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'

const concrete = (x: Value): Tensor => primalOf(x) as Tensor

/** One column: numbers or level codes with NaN for a missing value, or text. */
export interface FrameColumn {
  readonly name: string
  readonly type: 'numeric' | 'categorical' | 'text'
  /** `[n]`, empty for a text column. */
  readonly values: Tensor<'float64'>
  readonly levels: readonly string[]
  readonly text: readonly (string | null)[]
}

/** The task the target column makes. */
export type CheckTask = 'classification' | 'regression' | 'none'

/** A dataset as the checks read it. */
export interface Frame {
  readonly n: number
  readonly columns: readonly FrameColumn[]
  readonly target: string | null
  readonly task: CheckTask
}

/** What the checks accept: a table, or classification or regression data. */
export type DataCheckInput = TableData | TabularData

const column = (
  name: string,
  type: FrameColumn['type'],
  values: Tensor,
  levels: readonly string[] = [],
  text: readonly (string | null)[] = [],
): FrameColumn => ({ name, type, values: concrete(cast(values, 'float64')) as Tensor<'float64'>, levels, text })

/** Level codes as numbers, with NaN for the missing code -1. */
const coded = (codes: Tensor): Tensor => concrete(where(less(codes, 0), Number.NaN, codes))

const reads = new WeakMap<FrameColumn, readonly number[]>()

/**
 * The numbers of a column for a loop that goes through them one by one, read from the tensor once and kept. The
 * result is not to be written to.
 */
export function cellsOf(c: FrameColumn): readonly number[] {
  const known = reads.get(c)
  if (known !== undefined) return known
  const cells = toFlat(c.values)
  reads.set(c, cells)
  return cells
}

function fromTable(data: TableData): FrameColumn[] {
  return Object.entries(data.columns).map(([name, c]) => {
    if (c.kind === 'numeric') return column(name, 'numeric', c.values)
    if (c.kind === 'categorical') return column(name, 'categorical', coded(c.codes), c.levels)
    if (c.kind === 'boolean') return column(name, 'categorical', c.values, ['false', 'true'])
    return column(name, 'text', zeros([0]), [], c.values)
  })
}

function fromXy(data: TabularData): { columns: FrameColumn[]; target: string } {
  if (data.kind !== 'classification' && data.kind !== 'regression')
    throw new OmaiError('value', `dataCheck: needs a table, classification or regression data, got ${data.kind}`)
  const n = data.x.shape[0] ?? 0
  const columns = data.featureNames.map((name, j) =>
    column(name, 'numeric', concrete(reshape(sliceAxis(data.x, 1, j, j + 1), [n]))),
  )
  let target = data.kind === 'regression' ? (data.targetNames[0] ?? 'y') : 'y'
  while (data.featureNames.includes(target)) target = `${target}_target`
  if (data.y.shape.length !== 1 && data.y.shape[1] !== 1)
    throw new OmaiError('shape', 'dataCheck: needs a single target per row')
  columns.push(
    data.kind === 'classification'
      ? column(target, 'categorical', coded(concrete(reshape(data.y, [n]))), data.classes)
      : column(target, 'numeric', concrete(reshape(data.y, [n]))),
  )
  return { columns, target }
}

/** The distinct values of a column that are present. */
export function distinctOf(c: FrameColumn): number {
  if (c.type === 'text') return new Set(c.text.filter((v) => v !== null)).size
  return new Set(cellsOf(c).filter((v) => !Number.isNaN(v))).size
}

/**
 * The frame of a dataset. A numeric target of whole numbers with few distinct values is read as class labels (a CSV's
 * 0 and 1), unless `task` says otherwise.
 */
export function frameOf(data: DataCheckInput, target?: string, task?: 'classification' | 'regression'): Frame {
  const { columns, target: own } =
    data.kind === 'table' ? { columns: fromTable(data), target: data.target } : fromXy(data)
  const name = target ?? own ?? null
  const n = columns[0]?.type === 'text' ? (columns[0]?.text.length ?? 0) : (columns[0]?.values.shape[0] ?? 0)
  if (n === 0) throw new OmaiError('value', 'dataCheck: the dataset has no rows')
  if (name === null) return { n, columns, target: null, task: 'none' }
  const at = columns.findIndex((c) => c.name === name)
  const y = columns[at]
  if (y === undefined) throw new OmaiError('value', `dataCheck: no column ${name}`)
  if (y.type === 'text') throw new OmaiError('value', `dataCheck: the target ${name} is a text column`)
  const present = cellsOf(y).filter((v) => !Number.isNaN(v))
  const distinct = [...new Set(present)].sort((a, b) => a - b)
  const whole = present.every((v) => Number.isInteger(v))
  const kind =
    task ??
    (y.type === 'categorical' || (whole && distinct.length <= Math.min(10, n / 5)) ? 'classification' : 'regression')
  if (kind === 'classification' && y.type === 'numeric') {
    // Each value's place among the sorted distinct values; a column with none present has no codes to give.
    const codes =
      distinct.length === 0 ? y.values : where(isnan(y.values), Number.NaN, searchsorted(tensor(distinct), y.values))
    columns[at] = column(name, 'categorical', concrete(codes), distinct.map(String))
  }
  if (kind === 'regression' && columns[at]?.type !== 'numeric')
    throw new OmaiError('value', `dataCheck: a regression target must be numeric, ${name} is not`)
  return { n, columns, target: name, task: kind }
}

/** A column of a frame, by name. */
export function columnOf(frame: Frame, name: string): FrameColumn | undefined {
  return frame.columns.find((c) => c.name === name)
}

/**
 * A second frame (a test split) coded like the first: categorical codes follow the first frame's levels, with levels it
 * never saw appended. A column the first frame reads as categorical is read so here too.
 */
export function alignTo(first: Frame, second: Frame): Frame {
  const columns = second.columns.map((c) => {
    const like = columnOf(first, c.name)
    if (like === undefined || like.type !== 'categorical') return c
    const own = c.type === 'categorical' ? c.levels : []
    const texts: readonly (string | null)[] =
      c.type === 'text'
        ? c.text
        : Array.from(cellsOf(c), (v) =>
            Number.isNaN(v) ? null : c.type === 'categorical' ? (own[v] as string) : String(v),
          )
    // Levels the first frame never saw follow its own, in the order they appear.
    const levels = [
      ...like.levels,
      ...new Set(texts.filter((t): t is string => t !== null && !like.levels.includes(t))),
    ]
    return column(
      c.name,
      'categorical',
      tensor(texts.map((t) => (t === null ? Number.NaN : levels.indexOf(t)))),
      levels,
    )
  })
  return { n: second.n, columns, target: second.target ?? first.target, task: first.task }
}

/** The median and the median absolute deviation (scaled to a standard deviation for normal data) of the values present. */
export function medianMad(values: Tensor | readonly number[]): { median: number; mad: number } {
  const present = ('shape' in values ? toFlat(values) : values).filter((v) => !Number.isNaN(v))
  if (present.length === 0) return { median: 0, mad: 0 }
  const [median = 0] = quantilesOf(present, [0.5])
  const [mad = 0] = quantilesOf(
    present.map((v) => Math.abs(v - median)),
    [0.5],
  )
  return { median, mad: 1.4826 * mad }
}
