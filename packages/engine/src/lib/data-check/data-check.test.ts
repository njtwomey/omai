import { describe, expect, it } from 'vitest'
import {
  asGenerated,
  readTable,
  withClassImbalance,
  withDuplicates,
  withLabelNoise,
  withLeak,
  withMissing,
  withOutliers,
  xy,
} from '../data/index.ts'
import { gaussianClasses } from '../datasets/index.ts'
import { foldIn, key, normal, uniform } from '../random/index.ts'
import { ks2samp } from '../stats/tests/index.ts'
import { add, matmul, mul, tensor, toFlat } from '../tensor/index.ts'
import { encodeState, iterate, runAlgorithm, session } from '../trace/index.ts'
import {
  type DataCheckInput,
  type DataCheckOptions,
  type DataFinding,
  dataCheck,
  dataCheckAlgorithm,
  dataCheckMethod,
  type FindingKind,
} from './data-check.ts'

const MEANS = [
  [3.5, 0, 0],
  [-1.75, 3.03, 0],
  [-1.75, -3.03, 0],
]
const blobs = (seed: number, n = 300) => gaussianClasses(key(seed), { means: MEANS, n })
/** A linear target with noise. */
const linear = (seed: number, n = 300) => {
  const x = normal(key(seed), [n, 3])
  const noise = mul(normal(foldIn(key(seed), 1), [n]), 0.3)
  return asGenerated(xy(x, add(matmul(x, tensor([0.33, 0.67, 1])), noise)))
}
/** A table as a CSV would give it: integers, a skewed column, a category and a yes/no target. */
function csv(seed: number, n: number): string {
  const z = toFlat(normal(key(seed), [n, 3]))
  const u = toFlat(uniform(key(seed + 5000), [n, 2]))
  const lines = ['age,income,city,visits,bought']
  for (let i = 0; i < n; i++) {
    const age = Math.round(40 + 12 * (z[3 * i] as number))
    const income = Math.round(Math.exp(10 + 0.6 * (z[3 * i + 1] as number)))
    const city = ['north', 'south', 'east', 'west'][Math.floor((u[2 * i] as number) * 4)]
    const visits = Math.floor(-3 * Math.log(1 - (u[2 * i + 1] as number)))
    const score = (age - 40) / 12 + (z[3 * i + 1] as number) + 0.3 * (z[3 * i + 2] as number)
    lines.push([age, income, city, visits, score > 0 ? 'yes' : 'no'].join(','))
  }
  return lines.join('\n')
}
const table = (seed: number, n = 300) => readTable(csv(seed, n), { target: 'bought' })

const faults = (findings: readonly DataFinding[]): string[] =>
  findings.filter((f) => f.severity !== 'info').map((f) => `${f.kind} ${f.column ?? ''}`.trim())
const rowsOf = (findings: readonly DataFinding[], ...kinds: FindingKind[]): number[] => [
  ...new Set(findings.filter((f) => kinds.includes(f.kind)).flatMap((f) => f.rows)),
]
const planted = (flags: unknown): number[] =>
  toFlat(flags as never)
    .map((v, i) => (v ? i : -1))
    .filter((i) => i >= 0)

describe('clean data', () => {
  it('raises a warning in few runs', () => {
    const cases: [DataCheckInput, DataCheckOptions][] = [11, 12, 13].flatMap((s) => [
      [blobs(s).data, {}],
      [linear(s).data, {}],
      [table(s), {}],
      [blobs(s).data, { test: blobs(s + 100, 150).data }],
      [table(s), { test: table(s + 100, 150) }],
    ])
    const flagged = cases
      .map(([data, options]) => faults(dataCheck(data, options).findings))
      .filter((f) => f.length > 0)
    expect(flagged.length).toBeLessThanOrEqual(1)
  })

  it('says it is fine', () => {
    const report = dataCheck(blobs(1).data)
    expect(report).toMatchObject({ rows: 300, target: 'y', task: 'classification', ok: true })
  })
})

describe('planted faults', () => {
  const moved = () => {
    const b = blobs(8, 150).data
    return { ...b, x: add(b.x, tensor([0, 0, 1])) as typeof b.x }
  }
  const concept = () => {
    const b = blobs(8, 150).data
    return {
      ...b,
      y: tensor(
        toFlat(b.y).map((v) => (v + 1) % 3),
        { dtype: 'int32' },
      ),
    }
  }
  const cases: [string, DataCheckInput, DataCheckOptions, FindingKind, string | null][] = [
    [
      'a column that copies the classes',
      withLeak(blobs(2), { kind: 'target', key: key(70) }).data,
      {},
      'predicts-target',
      'leak',
    ],
    [
      'a column that copies a number',
      withLeak(linear(2), { kind: 'target', key: key(70) }).data,
      {},
      'predicts-target',
      'leak',
    ],
    [
      'a target encoding',
      withLeak(linear(3), { kind: 'targetEncoding', key: key(71) }).data,
      {},
      'target-encoding',
      'leak',
    ],
    ['copied rows', withDuplicates(blobs(4), { fraction: 0.05, key: key(72) }).data, {}, 'duplicate-rows', null],
    [
      'jittered copies',
      withDuplicates(blobs(4), { fraction: 0.05, jitter: 0.001, key: key(72) }).data,
      {},
      'near-duplicate-rows',
      null,
    ],
    ['gaps at random', withMissing(blobs(5), { rate: 0.1, key: key(73) }).data, {}, 'missing-values', 'x0'],
    [
      'gaps that follow another column',
      withMissing(blobs(5), { mechanism: 'MAR', rate: 0.2, columns: [0], drivers: [1], key: key(73) }).data,
      {},
      'missing-depends',
      'x0',
    ],
    ['a rare class', withClassImbalance(blobs(6), { ratio: 10, key: key(74) }).data, {}, 'class-imbalance', 'y'],
    ['a shifted column in the test split', blobs(7).data, { test: moved() }, 'column-drift', 'x2'],
    ['a changed relation in the test split', blobs(7).data, { test: concept() }, 'relation-drift', null],
  ]

  it.each(cases)('finds %s', (_, data, options, kind, column) => {
    const found = dataCheck(data, options).findings.filter((f) => f.kind === kind && f.severity !== 'info')
    expect(found.map((f) => f.column)).toContain(column)
  })

  it('lists the rows whose labels were flipped', () => {
    const noisy = withLabelNoise(blobs(9), { rate: 0.05, key: key(75) })
    const truth = planted(noisy.truth.latents?.['flipped'])
    const rows = rowsOf(dataCheck(noisy.data).findings, 'label-errors')
    const hits = rows.filter((i) => truth.includes(i)).length
    expect(hits / truth.length).toBeGreaterThanOrEqual(0.85)
    expect(hits / rows.length).toBeGreaterThanOrEqual(0.9)
  })

  it('lists the rows with outlying features', () => {
    const faulty = withOutliers(blobs(10), { fraction: 0.03, scale: 8, key: key(76) })
    const truth = planted(faulty.truth.latents?.['outliers'])
    const rows = rowsOf(dataCheck(faulty.data).findings, 'outlier-values', 'outlier-rows')
    const hits = rows.filter((i) => truth.includes(i)).length
    expect(hits / truth.length).toBeGreaterThanOrEqual(0.85)
    expect(hits / rows.length).toBeGreaterThanOrEqual(0.9)
  })

  it('lists a row that only its columns together set apart', () => {
    const z = toFlat(normal(key(20), [300, 2]))
    const x = Array.from({ length: 300 }, (_, i) => [
      z[2 * i] as number,
      0.95 * (z[2 * i] as number) + 0.3 * (z[2 * i + 1] as number),
    ])
    x[50] = [1.8, -1.8]
    const report = dataCheck(xy(x, toFlat(linear(20).data.y)), { checks: ['outliers'] })
    expect(faults(report.findings)).toEqual(['outlier-rows'])
    expect(rowsOf(report.findings, 'outlier-rows')).toEqual([50])
  })

  it('lists the rows with a wrong numeric target', () => {
    const data = linear(21).data
    const rows = [3, 40, 77, 114, 151, 188]
    const y = tensor(toFlat(data.y).map((v, i) => (rows.includes(i) ? v + (i % 2 ? 3 : -3) : v)))
    const found = rowsOf(dataCheck({ ...data, y }, { checks: ['labels'] }).findings, 'target-errors')
    expect(found.filter((i) => rows.includes(i)).length).toBeGreaterThanOrEqual(5)
    expect(found.filter((i) => !rows.includes(i)).length).toBeLessThanOrEqual(1)
  })

  it('finds test rows copied from training, shared groups and times that overlap', () => {
    const rows = (seed: number, first: number) =>
      csv(seed, 100)
        .split('\n')
        .slice(1)
        .map((line, i) => `p${first + Math.floor(i / 5)},${first * 4 + i},${line}`)
    const header = 'patient,day,age,income,city,visits,bought'
    const train = rows(30, 10)
    const test = [...rows(31, 0).slice(0, 90), ...train.slice(0, 10)]
    const read = (lines: string[]) => readTable([header, ...lines].join('\n'), { target: 'bought' })
    const report = dataCheck(read(train), { test: read(test), group: 'patient', time: 'day' })
    const by = new Map(report.findings.map((f) => [f.kind, f]))
    expect(by.get('split-overlap')?.rows).toEqual([90, 91, 92, 93, 94, 95, 96, 97, 98, 99])
    expect(by.get('group-overlap')?.column).toBe('patient')
    expect(by.get('time-overlap')?.column).toBe('day')
    expect(report.findings.filter((f) => f.kind === 'identifier-column')).toEqual([])
    expect(report.ok).toBe(false)
  })

  it('finds what a CSV brings: identifiers, constants, gaps, new columns and new levels', () => {
    const lines = csv(32, 100).split('\n')
    const withExtras = lines.map((line, i) => (i === 0 ? `id,source,${line}` : `${i},web,${line}`))
    const train = readTable(withExtras.join('\n'), { target: 'bought' })
    const test = readTable(
      csv(33, 60)
        .split('\n')
        .map((line, i) =>
          i === 0 ? `${line},extra` : `${i < 5 ? line.replace(/north|south|east|west/, 'abroad') : line},1`,
        )
        .join('\n'),
      { target: 'bought' },
    )
    const found = faults(dataCheck(train, { test }).findings)
    expect(found).toEqual(
      expect.arrayContaining([
        'identifier-column id',
        'constant-column source',
        'schema-drift id',
        'schema-drift source',
        'schema-drift extra',
        'unseen-level city',
      ]),
    )
  })
})

describe('the run', () => {
  const data = withLeak(blobs(40), { kind: 'target', key: key(80) }).data
  const test = blobs(41, 150).data

  it('records each column compared, with the statistic of the two-sample test', () => {
    const same = withLeak(blobs(42, 150), { kind: 'target', key: key(81) }).data
    const method = dataCheckMethod(data, { test: same }).withObservables({ fit: 'all' })
    const run = session(method, { mode: 'eager', steps: method.steps })
    const seen = method.observed(run.run())
    expect(seen['drift/column'].values).toEqual(['x0', 'x1', 'x2', 'leak', 'y'])
    const column = (x: unknown, j: number) => toFlat(x as never).filter((_, i) => i % 4 === j)
    expect(toFlat(seen['drift/statistic'].values)[1]).toBeCloseTo(
      ks2samp(column(data.x, 1), column(same.x, 1)).statistic,
      12,
    )
    expect(seen['check/name'].values).toHaveLength(method.steps)
    expect(seen.finding.values.flat()).toEqual(method.report(run.state).findings)
    expect(seen['leak/column'].values).toEqual(['x0', 'x1', 'x2', 'leak'])
    expect(toFlat(seen['leak/score'].values)[3]).toBe(1)
    expect(seen['labels/suspicion'].shape).toEqual([300])
    expect(seen['outliers/distance'].shape).toEqual([300])
    expect(seen['missing/fraction'].shape).toEqual([5])
  })

  it('records nothing unless asked', () => {
    const method = dataCheckMethod(data)
    const run = session(method, { mode: 'eager', steps: method.steps })
    expect(run.run().events.filter((e) => e.type === 'metric' || e.type === 'message')).toEqual([])
    expect(method.report(run.state).findings).toEqual(dataCheck(data).findings)
  })

  it('stops after any step and goes on from the saved state', () => {
    const algorithm = dataCheckAlgorithm(data, { test })
    const states = Array.from(iterate(algorithm, { seed: 0, maxSteps: algorithm.steps }))
    expect(states).toHaveLength(algorithm.steps + 1)
    const at = 8
    const saved = JSON.parse(JSON.stringify(encodeState(algorithm, states[at]?.state as never)))
    const resumed = runAlgorithm(algorithm, {
      seed: 0,
      maxSteps: algorithm.steps,
      start: { step: at, state: saved, serialised: true },
    })
    expect(algorithm.report(resumed.state)).toEqual(dataCheck(data, { test }))
  })

  it('runs only the checks asked for', () => {
    const report = dataCheck(data, { checks: ['imbalance', 'missing'] })
    expect(report.findings).toEqual([])
  })

  it('says what is not there', () => {
    expect(() => dataCheck(table(50), { target: 'price' })).toThrow(/no column price/)
    expect(() => dataCheck(table(50), { group: 'patient' })).toThrow(/no column patient/)
    expect(() => dataCheck(table(50), { checks: ['spelling' as never] })).toThrow(/no check spelling/)
    expect(() => dataCheck(table(50), { task: 'regression' })).toThrow(/must be numeric/)
  })
})
