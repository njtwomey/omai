/**
 * A CSV into a table of typed columns: `readTable` parses delimited text (`parseCsv`) and decides what each column
 * holds, numbers, true and false, or categories, with blank cells as missing values, so that a numeric column stays a
 * number instead of one category per value. The result is an ordinary table (`table`), which `tableToXy` turns into
 * features and a target.
 *
 * @index function Read a CSV into a table of typed columns.
 */

import { OmaiError } from '../base/index.ts'
import { type CsvOptions, parseCsv } from './archives.ts'
import type { DatasetMeta } from './schema/common.ts'
import type { TableData } from './schema/tabular.ts'
import { type ColumnInput, table } from './tensors.ts'

/** Options of {@link readTable}. */
export interface ReadTableOptions extends CsvOptions {
  /** The column to predict. */
  readonly target?: string
  /** Columns kept as text (names, identifiers): carried along, but not features. */
  readonly text?: readonly string[]
  /** Columns read as categories whatever they hold (a numeric code, a postcode, 0 and 1 classes). */
  readonly categorical?: readonly string[]
  /** Cells that are missing wherever they appear, beside blank ones (`'?'` in the UCI files). */
  readonly missing?: readonly string[]
  readonly meta?: Partial<DatasetMeta>
}

/**
 * The usual spellings of "no value" in exported files. They count as missing only in a column whose other cells are all
 * numbers or all true and false; in a column of words they are words (`NA` is also Namibia).
 */
const MARKERS = new Set(['NA', 'N/A', 'n/a', 'NaN', 'nan', 'null', 'NULL'])

const NUMBER = /^[+-]?((\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?|Infinity)$/
const BOOLEAN = /^(true|false)$/i

/** A column's cells (`null` for a missing one) as `table` takes them, the type decided by every value present. */
function typed(cells: readonly (string | null)[]): ColumnInput {
  const values = cells.filter((c): c is string => c !== null && !MARKERS.has(c.trim()))
  const every = (pattern: RegExp): boolean => values.every((v) => pattern.test(v.trim()))
  // A column with no value at all is a column of missing numbers, as pandas reads it.
  if (every(NUMBER)) return cells.map((c) => (c === null || MARKERS.has(c.trim()) ? null : Number(c)))
  if (every(BOOLEAN)) {
    const flags = cells.map((c) => (c === null || MARKERS.has(c.trim()) ? null : c.trim().toLowerCase()))
    // A boolean column holds no missing value, so one with gaps is a category of two levels.
    return flags.includes(null) ? flags : flags.map((f) => f === 'true')
  }
  return cells
}

/**
 * Read delimited text into a table (pandas `read_csv`): each column is numeric when every value in it is a number,
 * boolean when every value is `true` or `false` (in any case), and categorical otherwise. A blank cell is missing: NaN
 * in a numeric column, code -1 in a categorical one. `NA`, `N/A`, `NaN` and `null` are also missing in a column that is
 * otherwise numbers or booleans, and stay as they are in a column of words. A boolean column with a missing value
 * becomes a category with the levels `false` and `true`. A byte order mark at the start of the text is dropped.
 *
 * @param csvText - The text, its first row the column names unless `header` is false.
 * @param options - The target column, columns to keep as text or read as categories, further missing markers, the
 *   delimiter and header of {@link parseCsv} and metadata.
 * @returns The table; `tableToXy` gives features and a target from it.
 * @throws OmaiError with code `value` for a row whose number of fields is not that of the header, a repeated column
 *   name, or an option that names no column.
 * @concept datasets
 * @example
 * ```ts
 * import { readTable, tableToXy } from 'omai-engine/data'
 * const t = readTable('age,city,y\n30,Cork,1\n,Bray,2\n52,Cork,3\n', { target: 'y' })
 * t.columns['age']?.kind // => 'numeric'
 * t.columns['city']?.kind // => 'categorical'
 * tableToXy(t).featureNames // => ['age', 'city=Bray', 'city=Cork']
 * ```
 */
export function readTable(csvText: string, options: ReadTableOptions = {}): TableData {
  const source = csvText.charCodeAt(0) === 0xfeff ? csvText.slice(1) : csvText
  const { columns: header, rows } = parseCsv(source, options)
  const names = header.map((name, j) => (name === '' ? `c${j}` : name))
  const repeated = names.find((name, j) => names.indexOf(name) !== j)
  if (repeated !== undefined) throw new OmaiError('value', `readTable: two columns are named ${repeated}`)
  for (const name of [...(options.text ?? []), ...(options.categorical ?? [])])
    if (!names.includes(name)) throw new OmaiError('value', `readTable: no column ${name}`)
  const ragged = rows.findIndex((r) => r.length !== names.length)
  if (ragged >= 0)
    throw new OmaiError(
      'value',
      `readTable: data row ${ragged + 1} has ${rows[ragged]?.length} fields, the header ${names.length}`,
    )
  const missing = new Set(options.missing ?? [])
  const columns: Record<string, ColumnInput> = {}
  for (const [j, name] of names.entries()) {
    const cells = rows.map((r) => {
      const cell = r[j] as string
      const trimmed = cell.trim()
      return trimmed === '' || missing.has(trimmed) ? null : cell
    })
    const asWritten = options.text?.includes(name) === true || options.categorical?.includes(name) === true
    columns[name] = asWritten ? cells : typed(cells)
  }
  return table(columns, {
    ...(options.target === undefined ? {} : { target: options.target }),
    ...(options.text === undefined ? {} : { text: options.text }),
    ...(options.meta === undefined ? {} : { meta: options.meta }),
  })
}
