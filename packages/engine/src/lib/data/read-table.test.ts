import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { abalone, autoMpg, penguins } from '../datasets/index.ts'
import { pipeline } from '../learn/index.ts'
import { simpleImputer } from '../learn/preprocessing/index.ts'
import { linearModel } from '../linear/index.ts'
import { toFlat } from '../tensor/index.ts'
import { readTable } from './read-table.ts'
import type { TableColumn, TableData } from './schema/tabular.ts'
import { tableToXy } from './tensors.ts'

const column = (t: TableData, name: string): TableColumn => {
  const c = t.columns[name]
  if (c === undefined) throw new Error(`no column ${name}`)
  return c
}

/** The values of a column as text, a missing one as `gap`. */
const cellsOf = (c: TableColumn, gap: string): string[] => {
  switch (c.kind) {
    case 'numeric':
      return Array.from(c.values.data, (v) => (Number.isNaN(v) ? gap : String(v)))
    case 'categorical':
      return Array.from(c.codes.data, (code) => (code < 0 ? gap : (c.levels[code] as string)))
    case 'boolean':
      return Array.from(c.values.data, (v) => (v ? 'true' : 'false'))
    case 'text':
      return c.values.map((v) => v ?? gap)
  }
}

const quoted = (s: string): string => (/[",\n\r]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s)

/** A table written as a file would hold it. */
const toCsv = (t: TableData, gap = ''): string => {
  const names = Object.keys(t.columns)
  const cells = names.map((name) => cellsOf(column(t, name), gap))
  const rows = cells[0]?.map((_, i) => cells.map((c) => quoted(c[i] as string)).join(',')) ?? []
  return [names.map(quoted).join(','), ...rows, ''].join('\n')
}

const expectSameColumns = (read: TableData, written: TableData): void => {
  expect(Object.keys(read.columns)).toEqual(Object.keys(written.columns))
  for (const name of Object.keys(written.columns)) {
    expect(column(read, name).kind, name).toBe(column(written, name).kind)
    expect(cellsOf(column(read, name), ''), name).toEqual(cellsOf(column(written, name), ''))
  }
}

describe('readTable', () => {
  // The probe of the capability survey: through parseCsv and table, every age was a category of its own.
  it('keeps a numeric column numeric, so it is one feature and not one category per value', () => {
    const t = readTable('age,city,y\n30,Cork,1\n41,Bray,2\n52,Cork,3\n', { target: 'y' })
    const data = tableToXy(t)
    expect(data.featureNames).toEqual(['age', 'city=Bray', 'city=Cork'])
    expect(toFlat(data.x)).toEqual([30, 0, 1, 41, 1, 0, 52, 0, 1])
    expect(data.kind).toBe('regression')
    expect(toFlat(data.y)).toEqual([1, 2, 3])
  })

  it('reads numbers, true and false, and words, with blank cells missing in each', () => {
    const t = readTable('n,b,c\n-1.5e2,TRUE,red\n ,false,\n.5,True,blue\n')
    expect(column(t, 'n').kind).toBe('numeric')
    expect(cellsOf(column(t, 'n'), '?')).toEqual(['-150', '?', '0.5'])
    expect(column(t, 'b').kind).toBe('boolean')
    expect(column(t, 'c')).toMatchObject({ kind: 'categorical', levels: ['blue', 'red'] })
    expect(cellsOf(column(t, 'c'), '?')).toEqual(['red', '?', 'blue'])
  })

  it('reads a boolean column with a gap as a category of two levels', () => {
    const t = readTable('b,n\ntrue,1\n,2\nFalse,3\n')
    expect(column(t, 'b')).toMatchObject({ kind: 'categorical', levels: ['false', 'true'] })
    expect(cellsOf(column(t, 'b'), '?')).toEqual(['true', '?', 'false'])
  })

  it('takes NA as missing among numbers and as a word among words', () => {
    const t = readTable('length,continent\n39.1,NA\nNA,EU\nNaN,NA\n')
    expect(column(t, 'length').kind).toBe('numeric')
    expect(cellsOf(column(t, 'length'), '?')).toEqual(['39.1', '?', '?'])
    expect(column(t, 'continent')).toMatchObject({ kind: 'categorical', levels: ['EU', 'NA'] })
  })

  it('takes further missing markers, forced categories and text columns', () => {
    const csv = 'name,power,origin\nford,?,1\nvw,90,2\n'
    const t = readTable(csv, { missing: ['?'], categorical: ['origin'], text: ['name'], target: 'power' })
    expect(column(t, 'name')).toEqual({ kind: 'text', values: ['ford', 'vw'] })
    expect(cellsOf(column(t, 'power'), '?')).toEqual(['?', '90'])
    expect(column(t, 'origin')).toMatchObject({ kind: 'categorical', levels: ['1', '2'] })
    expect(t.target).toBe('power')
  })

  it('drops a byte order mark and takes a delimiter, no header and quoted fields', () => {
    const marked = `${String.fromCharCode(0xfeff)}a,b\r\n1,2\r\n`
    expect(Object.keys(readTable(marked).columns)).toEqual(['a', 'b'])
    const t = readTable('1;"x; y"\n2;z\n', { delimiter: ';', header: false })
    expect(column(t, 'c0').kind).toBe('numeric')
    expect(column(t, 'c1')).toMatchObject({ levels: ['x; y', 'z'] })
    // A column with no name (row names as R writes them) gets one by its place.
    expect(Object.keys(readTable(',a\n1,2\n').columns)).toEqual(['c0', 'a'])
  })

  it('refuses what it would otherwise read wrongly without saying so', () => {
    expect(() => readTable('a,b\n1,2\n3\n')).toThrow('data row 2 has 1 fields, the header 2')
    expect(() => readTable('a,b\n1,2,3\n')).toThrow(OmaiError)
    expect(() => readTable('a,a\n1,2\n')).toThrow('two columns are named a')
    expect(() => readTable('a\n1\n', { categorical: ['A'] })).toThrow('no column A')
    expect(() => readTable('a\n1\n', { target: 'y' })).toThrow('no target column y')
  })
})

describe('readTable on the mixed tables of the library written as CSV', () => {
  it('reads abalone back and fits a linear model with nothing done by hand', () => {
    const t = readTable(toCsv(abalone()), { target: 'rings' })
    expectSameColumns(t, abalone())
    const data = tableToXy(t)
    const model = linearModel().fit(data)
    // The R^2 of least squares on abalone's ten encoded features.
    expect(model.score?.(data)).toBeCloseTo(0.5379, 3)
  })

  // As R writes it. Among numbers NA is a gap anyway; among words it is one only when the caller says so.
  it('reads penguins back from a file whose gaps are written as NA', () => {
    const file = toCsv(penguins(), 'NA')
    expectSameColumns(readTable(file, { target: 'species', missing: ['NA'] }), penguins())
    const unsaid = readTable(file, { target: 'species' })
    expect(column(unsaid, 'bill_length_mm').kind).toBe('numeric')
    expect(column(unsaid, 'sex')).toMatchObject({ levels: ['NA', 'female', 'male'] })
  })

  it('reads auto MPG back with its gaps, and fits through an imputer', () => {
    const t = readTable(toCsv(autoMpg()), { target: 'mpg', text: ['carName'] })
    expectSameColumns(t, autoMpg())
    const data = tableToXy(t)
    // A linear model refuses a missing value by name; the gaps are filled by a step, not by hand.
    expect(() => linearModel().fit(data)).toThrow('impute first')
    const model = pipeline([
      ['impute', simpleImputer()],
      ['model', linearModel()],
    ]).fit(data)
    expect(model.score?.(data)).toBeCloseTo(0.8209, 3)
  })

  it('takes a file with blank cells through an imputer to a fit, the record showing the blanks', () => {
    const rows = [
      'age,city,score,y',
      '30,Cork,1.5,1',
      ',Bray,2.5,2',
      '52,,3.5,3',
      '41,Cork,,4',
      '38,Bray,5.5,5',
      '47,Cork,6,6',
    ]
    const data = tableToXy(readTable(`${rows.join('\n')}\n`, { target: 'y' }))
    const model = pipeline([
      ['impute', simpleImputer()],
      ['model', linearModel()],
    ]).fit(data)
    const record = model.exposition[0]
    if (record?.kind !== 'pipelineStages') throw new Error('no pipelineStages')
    expect(record.input?.rows[1]?.[0]).toBeNaN()
    expect(toFlat(model.predict?.(data.x) ?? data.x).every((v) => Number.isFinite(v))).toBe(true)
  })
})
