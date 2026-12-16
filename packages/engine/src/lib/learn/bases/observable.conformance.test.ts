/**
 * Every estimator with typed observables, held to the channels it lists: one row per model. With everything switched on each
 * declared channel is written and has its declared dtype, rank and dimensions; with nothing switched on nothing is; and
 * the channels of a fit and of a query never share a tape. A converted estimator with no row here fails the last test.
 */

import { describe, expect, it } from 'vitest'
import { indexedMethods } from '../../../testing/observables.ts'
import { key, normal } from '../../random/index.ts'
import { asTensor, type TensorLike, toArray, toFlat } from '../../tensor/index.ts'
import {
  type ChannelInfo,
  type ChannelTable,
  exportRun,
  parseRun,
  type Run,
  readChannel,
  type Stepped,
  standardChannels,
  type TimingSpan,
  type ValueType,
  valueProblem,
} from '../../trace/index.ts'
import * as trees from '../../trees/index.ts'
import * as learn from '../index.ts'

/** What the checks read of an estimator, whatever its channels. */
interface Model {
  readonly channels: {
    readonly fit: Readonly<Record<string, ChannelInfo>>
    readonly predict: Readonly<Record<string, ChannelInfo>>
  }
  fit(data: learn.LearnData, options?: { readonly key?: ReturnType<typeof key> }): Fitted
  session(data: learn.LearnData): { advance(): unknown; run(): Run }
  withObservables(choices: { readonly fit?: Choice; readonly predict?: Choice }): Model
}

type Choice = 'all' | { readonly timing: { readonly clock: () => number } }

interface Fitted {
  readonly run: Run
  readonly observed: Readonly<Record<string, unknown>>
  predict(x: TensorLike): TensorLike
  predictProba?(x: TensorLike): TensorLike
  query(x: TensorLike): {
    readonly predicted: TensorLike
    readonly proba?: TensorLike
    readonly observed: Readonly<Record<string, unknown>>
    readonly run: Run
  }
}

const QUERIES = 5
const x = toArray(normal(key(1), [30, 2])) as number[][]
const queries = toArray(normal(key(2), [QUERIES, 2])) as number[][]
const classes: learn.LearnData = { x, y: x.map(([a = 0, b = 0]) => (a + b > 0.5 ? 2 : a > 0 ? 1 : 0)) }
const values: learn.LearnData = { x, y: x.map(([a = 0, b = 0]) => a - 2 * b) }

const ROWS: readonly (readonly [string, () => unknown, learn.LearnData])[] = [
  ['kNeighboursClassifier', () => learn.kNeighboursClassifier({ nNeighbors: 3 }), classes],
  ['kNeighboursRegressor', () => learn.kNeighboursRegressor({ nNeighbors: 3 }), values],
  ['radiusNeighboursClassifier', () => learn.radiusNeighboursClassifier({ radius: 3 }), classes],
  ['radiusNeighboursRegressor', () => learn.radiusNeighboursRegressor({ radius: 3 }), values],
  ['decisionTreeClassifier', () => trees.decisionTreeClassifier({ maxDepth: 3 }), classes],
  ['decisionTreeRegressor', () => trees.decisionTreeRegressor({ maxDepth: 3 }), values],
  ['extraTreeClassifier', () => trees.extraTreeClassifier({ maxDepth: 3 }), classes],
  ['extraTreeRegressor', () => trees.extraTreeRegressor({ maxDepth: 3 }), values],
]

/** The path an event of a tape is on. */
const pathsOf = (run: Run): string[] =>
  run.events.flatMap((e) => {
    if (e.type === 'message') return [e.kind]
    return e.type === 'metric' || e.type === 'tensor' ? [e.name] : []
  })

const tableOf = (catalogue: readonly ChannelInfo[]): ChannelTable<Record<string, unknown>> =>
  Object.fromEntries(catalogue.map((c) => [c.name, c])) as unknown as ChannelTable<Record<string, unknown>>

/** Every tensor dimension named for the queries, as the value of a channel has it. */
function querySizes(type: ValueType, value: unknown): [string, number][] {
  if (type.kind === 'tensor') {
    const { shape } = value as { readonly shape: readonly number[] }
    return type.dims.flatMap((d, i) => (String(d).startsWith('queries') ? [[String(d), shape[i] as number]] : []))
  }
  if (type.kind !== 'record') return []
  return Object.entries(type.fields).flatMap(([field, of]) =>
    querySizes(of, (value as Readonly<Record<string, unknown>>)[field]),
  )
}

describe.each(ROWS)('the channels of %s', (_name, create, data) => {
  const model = create() as Model
  const catalogue = [...Object.values(model.channels.fit), ...Object.values(model.channels.predict)]
  const fitNames = Object.keys(model.channels.fit)
  const predictNames = Object.keys(model.channels.predict)
  /** The model's own channels: what `'all'` switches on. `timing` needs a clock and is checked apart. */
  const own = (phase: 'fit' | 'predict'): ChannelInfo[] =>
    Object.values(model.channels[phase]).filter((c) => c.name !== 'timing')

  it('are listed by name, each with its phase and a description', () => {
    // `timing` is the one name both phases have.
    expect(new Set([...fitNames, ...predictNames]).size).toBe(catalogue.length - 1)
    expect(own('fit').length).toBeGreaterThan(0)
    expect(own('predict').length).toBeGreaterThan(0)
    expect([fitNames.includes('timing'), predictNames.includes('timing')]).toEqual([true, true])
    for (const phase of ['fit', 'predict'] as const)
      for (const [name, channel] of Object.entries(model.channels[phase])) {
        expect([channel.name, channel.phase]).toEqual([name, phase])
        expect(channel.description, name).not.toBe('')
      }
  })

  it('are all written when all are on, with their declared types, live and from a saved tape', () => {
    const fitted = model.withObservables({ fit: 'all', predict: 'all' }).fit(data, { key: key(3) })
    const q = fitted.query(queries)
    for (const [phase, observed, run] of [
      ['fit', fitted.observed, fitted.run],
      ['predict', q.observed, q.run],
    ] as const) {
      const declared = own(phase)
      expect(pathsOf(run)).not.toContain('timing')
      expect(Object.keys(observed).sort()).toEqual(declared.map((c) => c.name).sort())
      const saved = parseRun(exportRun(run))
      for (const channel of declared) {
        const value = observed[channel.name]
        expect(pathsOf(run), channel.name).toContain(channel.name)
        const read = readChannel(saved, tableOf(declared), channel.name)
        expect(read, channel.name).toEqual(value)
        if (channel.written === 'once') expect(valueProblem(channel.type, value, channel.name)).toBeUndefined()
        else
          for (const step of seriesOf(value)) {
            expect(valueProblem(channel.type, step, channel.name)).toBeUndefined()
          }
        if (phase === 'predict')
          for (const [dim, size] of querySizes(channel.type, value))
            expect(size, `${channel.name}: ${dim}`).toBe(dim === 'queries' ? QUERIES : QUERIES + 1)
      }
    }
    // Neither phase's channels reach the other's tape.
    for (const name of predictNames) expect(pathsOf(fitted.run)).not.toContain(name)
    for (const name of fitNames) expect(pathsOf(q.run)).not.toContain(name)
  })

  it('times a fit and a query with the clock it is given, and changes nothing else', () => {
    let now = 0
    const clock = (): number => now++
    const timed = model.withObservables({ fit: { timing: { clock } }, predict: { timing: { clock } } })
    const off = model.fit(data, { key: key(3) })
    const on = timed.fit(data, { key: key(3) })
    const q = on.query(queries)
    const spansOf = (observed: Readonly<Record<string, unknown>>): readonly TimingSpan[] =>
      (observed['timing'] as Stepped<readonly TimingSpan[]>).values
    for (const [observed, run, whole] of [
      [on.observed, on.run, 'fit'],
      [q.observed, q.run, 'query'],
    ] as const) {
      const spans = spansOf(observed)
      expect(spans.at(-1)?.label).toBe(whole)
      const all = spans.at(-1) as TimingSpan
      for (const span of spans) {
        expect(span.duration, span.label).toBeGreaterThan(0)
        // Everything measured lies within the whole.
        expect(span.start, span.label).toBeGreaterThanOrEqual(all.start)
        expect(span.start + span.duration, span.label).toBeLessThanOrEqual(all.start + all.duration)
      }
      // A saved tape gives the same records back, with their types.
      expect(readChannel(parseRun(exportRun(run)), standardChannels, 'timing').values).toEqual(spans)
    }
    expect(spansOf(on.observed).map((s) => s.label)).toEqual(expect.arrayContaining(['init', 'step']))
    expect(spansOf(q.observed).map((s) => s.label)).toContain('predicted')
    // The answers, and the rest of the tape, are those of the untimed model.
    expect(toFlat(asTensor(q.predicted))).toEqual(toFlat(asTensor(off.predict(queries))))
    expect(on.run.events.filter((e) => e.type !== 'message').map((e) => e.type)).toEqual(
      off.run.events.map((e) => e.type),
    )
  })

  it('leave no trace when all are off', () => {
    const fitted = model.fit(data, { key: key(3) })
    const q = fitted.query(queries)
    expect([fitted.observed, q.observed, q.run.events]).toEqual([{}, {}, []])
    const live = model.session(data)
    live.advance()
    for (const name of [...fitNames, ...predictNames]) {
      expect(pathsOf(fitted.run)).not.toContain(name)
      expect(pathsOf(live.run())).not.toContain(name)
    }
  })

  it('do not change an answer', () => {
    const off = model.fit(data, { key: key(3) })
    const on = model.withObservables({ fit: 'all', predict: 'all' }).fit(data, { key: key(3) })
    const q = on.query(queries)
    const numbers = (v: TensorLike): number[] => toFlat(asTensor(v))
    expect(numbers(q.predicted)).toEqual(numbers(off.predict(queries)))
    expect(numbers(on.predict(queries))).toEqual(numbers(off.predict(queries)))
    const proba = off.predictProba?.(queries)
    expect(q.proba === undefined).toBe(proba === undefined)
    if (proba !== undefined) expect(numbers(q.proba as TensorLike)).toEqual(numbers(proba))
  })
})

/** The values of a channel written step by step, one at a time. */
function seriesOf(value: unknown): unknown[] {
  const { values: series } = value as { readonly values: unknown }
  return Array.isArray(series) ? series : toFlat(asTensor(series as TensorLike))
}

it('has a row for every indexed estimator that has observables', () => {
  const converted = [
    [learn, indexedMethods('learn')],
    [trees, indexedMethods('trees')],
  ].flatMap(([exports, names]) =>
    (names as readonly string[]).filter((name) => {
      const factory = (exports as Readonly<Record<string, unknown>>)[name]
      if (typeof factory !== 'function') return false
      try {
        const made = (factory as () => unknown)()
        return typeof made === 'object' && made !== null && 'withObservables' in made
      } catch {
        // A factory that needs arguments: none of those has observables yet.
        return false
      }
    }),
  )
  expect(converted.sort()).toEqual(ROWS.map(([name]) => name).sort())
})
