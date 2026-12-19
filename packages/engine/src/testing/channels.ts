/**
 * The checks every estimator with typed observables is held to, one row per model. With everything switched on each
 * declared channel is written and has its declared dtype, rank and dimensions; with nothing switched on nothing is,
 * but for the training curves a network's row names; the
 * channels of a fit and of a query never share a tape; timing and the channels change no answer; every answer of a query
 * is what its verb returns, and a verb and the channel that holds its answer agree; and contributions add up, with the
 * intercept, to the score.
 */

import { describe, expect, it } from 'vitest'
import type { LearnData } from '../lib/estimator/index.ts'
import { key } from '../lib/random/index.ts'
import { asTensor, type TensorLike, toFlat } from '../lib/tensor/index.ts'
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
} from '../lib/trace/index.ts'

/** The answers a query can have, each with the verb that returns it. */
const ANSWERS: readonly (readonly [answer: string, verb: string])[] = [
  ['predicted', 'predict'],
  ['proba', 'predictProba'],
  ['transformed', 'transform'],
  ['logDensity', 'scoreSamples'],
  ['lowRank', 'lowRank'],
  ['sparsePart', 'sparsePart'],
]

/** What the checks read of an estimator, whatever its channels. */
interface Model {
  readonly channels: {
    readonly fit: Readonly<Record<string, ChannelInfo>>
    readonly predict: Readonly<Record<string, ChannelInfo>>
  }
  fit(data: LearnData, options?: { readonly key?: ReturnType<typeof key> }): Fitted
  session?(data: LearnData): { advance(): unknown; run(): Run }
  withObservables(choices: { readonly fit?: Choice; readonly predict?: Choice }): Model
}

type Choice = 'all' | { readonly timing: { readonly clock: () => number } }

interface Fitted {
  readonly run: Run
  readonly params: Readonly<Record<string, unknown>>
  readonly observed: Readonly<Record<string, unknown>>
  query(x: TensorLike): Readonly<Record<string, unknown>> & {
    readonly observed: Readonly<Record<string, unknown>>
    readonly run: Run
  }
}

/** A verb of a fitted model by name, when it has it. */
const verbOf = (fitted: Fitted, verb: string): ((x: TensorLike) => TensorLike) | undefined =>
  (fitted as unknown as Readonly<Record<string, ((x: TensorLike) => TensorLike) | undefined>>)[verb]

/** Contributions that must add up, with an intercept, to a score. */
export interface Sum {
  readonly contributions: string
  readonly score: string
  /** From the fitted parameters: one number, or one per output (default `params.intercept`, else 0).
   * `score` is a predict channel or an answer of the query. */
  readonly intercept: (params: Readonly<Record<string, unknown>>) => number | readonly number[]
}

/** One model to check. */
export interface ChannelRow {
  readonly name: string
  readonly make: () => unknown
  readonly data: LearnData
  /** The rows asked about. */
  readonly queries: readonly (readonly number[])[]
  /** Verbs whose answer a predict channel holds, by the verb's name. */
  readonly same?: Readonly<Record<string, string>>
  /** The sums that must hold (default the contributions to the score, when the model has both). */
  readonly sums?: readonly Sum[]
  /** The answers of the model's queries, each with its verb, where they are not the usual ones (an outlier score). */
  readonly answers?: Readonly<Record<string, string>>
  /** The channels a fit records with nothing switched on: a network's training curves (default none). */
  readonly defaults?: readonly string[]
  /** The fit ends as it starts (a single solve), so a timed one has no step. */
  readonly atOnce?: boolean
}

const DEFAULT_SUM: Sum = {
  contributions: 'query/contributions',
  score: 'query/score',
  intercept: (params) => (typeof params['intercept'] === 'number' ? params['intercept'] : 0),
}

/** JSON has no negative zero, so a saved tape gives +0 back for one: the live value as a tape would give it. */
function unsigned(value: unknown): unknown {
  if (typeof value === 'number') return value + 0
  if (ArrayBuffer.isView(value)) return Array.from(value as unknown as ArrayLike<number>, (v) => v + 0)
  if (Array.isArray(value)) return value.map(unsigned)
  if (value === null || typeof value !== 'object') return value
  const entries = Object.entries(value).map(([name, v]) => [name, unsigned(v)])
  return Object.assign(Object.create(Object.getPrototypeOf(value)), Object.fromEntries(entries))
}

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
  if (value === null) return []
  if (type.kind === 'tensor') {
    const { shape } = value as { readonly shape: readonly number[] }
    return type.dims.flatMap((d, i) => (String(d).startsWith('queries') ? [[String(d), shape[i] as number]] : []))
  }
  if (type.kind !== 'record') return []
  return Object.entries(type.fields).flatMap(([field, of]) =>
    querySizes(of, (value as Readonly<Record<string, unknown>>)[field]),
  )
}

/** The values of a channel written step by step, one at a time. */
function seriesOf(value: unknown): unknown[] {
  const { values: series } = value as { readonly values: unknown }
  return Array.isArray(series) ? series : toFlat(asTensor(series as TensorLike))
}

const numbers = (v: unknown): number[] => toFlat(asTensor(v as TensorLike))

/** `contributions` summed over the features, plus the intercept, against the score. */
/** The tensor of a channel written as `{ values }`, for values that may not be finite. */
const unwrapped = (value: unknown): unknown =>
  typeof value === 'object' && value !== null && 'values' in value ? (value as { values: unknown }).values : value

function checkSum(sum: Sum, q: ReturnType<Fitted['query']>, params: Fitted['params']): void {
  const contributions = unwrapped(q.observed[sum.contributions])
  if (contributions === null || contributions === undefined) return
  const { shape } = contributions as { readonly shape: readonly number[] }
  const [queries = 0, features = 0, outputs = 1] = shape
  const values = numbers(contributions)
  const score = numbers(unwrapped(q.observed[sum.score] ?? q[sum.score]))
  const given = sum.intercept(params)
  expect(score.length, sum.score).toBe(queries * outputs)
  for (let q = 0; q < queries; q++)
    for (let o = 0; o < outputs; o++) {
      let total = typeof given === 'number' ? given : (given[o] as number)
      for (let j = 0; j < features; j++) total += values[(q * features + j) * outputs + o] as number
      const target = score[q * outputs + o] as number
      expect(Math.abs(total - target), `${sum.contributions} of query ${q}`).toBeLessThanOrEqual(
        1e-9 * Math.max(1, Math.abs(target)),
      )
    }
}

/**
 * Hold every row to the channels it lists.
 *
 * @param rows - One per model.
 */
export function describeChannels(rows: readonly ChannelRow[]): void {
  describe.each(rows.map((row) => [row.name, row] as const))('the channels of %s', (_name, row) => {
    const { data, queries } = row
    const model = row.make() as Model
    const catalogue = [...Object.values(model.channels.fit), ...Object.values(model.channels.predict)]
    const fitNames = Object.keys(model.channels.fit)
    const predictNames = Object.keys(model.channels.predict)
    /** The model's own channels: what `'all'` switches on. `timing` needs a clock and is checked apart. */
    const own = (phase: 'fit' | 'predict'): ChannelInfo[] =>
      Object.values(model.channels[phase]).filter((c) => c.name !== 'timing')
    const on = model.withObservables({ fit: 'all', predict: 'all' })
    const known = row.answers === undefined ? ANSWERS : Object.entries(row.answers)

    /** The answers of this model's queries: those whose verb it has. */
    const answersOf = (fitted: Fitted): (readonly [string, string])[] =>
      known.filter(([, verb]) => typeof verbOf(fitted, verb) === 'function')

    it('are listed by name, each with its phase and a description', () => {
      // `timing` is the one name both phases have.
      expect(new Set([...fitNames, ...predictNames]).size).toBe(catalogue.length - 1)
      // A model that answers about new rows says what lies behind the answer; one that does not has nothing to list.
      expect(own('predict').length > 0).toBe(answersOf(model.fit(data, { key: key(3) })).length > 0)
      expect([fitNames.includes('timing'), predictNames.includes('timing')]).toEqual([true, true])
      for (const phase of ['fit', 'predict'] as const)
        for (const [name, channel] of Object.entries(model.channels[phase])) {
          expect([channel.name, channel.phase]).toEqual([name, phase])
          expect(channel.description, name).not.toBe('')
        }
    })

    it('are all written when all are on, with their declared types, live and from a saved tape', () => {
      const fitted = on.fit(data, { key: key(3) })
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
          // A channel that says only some configurations write it need not be written by this one.
          if (channel.when !== undefined && !pathsOf(run).includes(channel.name)) continue
          expect(pathsOf(run), channel.name).toContain(channel.name)
          const read = readChannel(saved, tableOf(declared), channel.name)
          expect(unsigned(read), channel.name).toEqual(unsigned(value))
          if (channel.written === 'once') expect(valueProblem(channel.type, value, channel.name)).toBeUndefined()
          else
            for (const step of seriesOf(value)) expect(valueProblem(channel.type, step, channel.name)).toBeUndefined()
          if (phase === 'predict')
            for (const [dim, size] of querySizes(channel.type, value))
              expect(size, `${channel.name}: ${dim}`).toBe(dim === 'queries' ? queries.length : queries.length + 1)
        }
      }
      // Neither phase's channels reach the other's tape.
      for (const name of predictNames) if (name !== 'timing') expect(pathsOf(fitted.run)).not.toContain(name)
      for (const name of fitNames) if (name !== 'timing') expect(pathsOf(q.run)).not.toContain(name)
    })

    it('times a fit and a query with the clock it is given, and changes nothing else', () => {
      let now = 0
      const clock = (): number => now++
      const timed = model.withObservables({ fit: { timing: { clock } }, predict: { timing: { clock } } })
      const off = model.fit(data, { key: key(3) })
      const fitted = timed.fit(data, { key: key(3) })
      const q = fitted.query(queries)
      const spansOf = (observed: Readonly<Record<string, unknown>>): readonly TimingSpan[] =>
        (observed['timing'] as Stepped<readonly TimingSpan[]>).values
      for (const [observed, run, whole] of [
        [fitted.observed, fitted.run, 'fit'],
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
      // An iterative fit times its init and steps; a fit of one call (its session has one step, the fit) times the fit.
      const oneCall = (model as { method?: (d: unknown) => { readonly oneCall?: boolean } }).method?.(data).oneCall
      if (model.session !== undefined && oneCall !== true)
        expect(spansOf(fitted.observed).map((s) => s.label)).toEqual(
          expect.arrayContaining(row.atOnce === true ? ['init'] : ['init', 'step']),
        )
      const labels = spansOf(q.observed).map((s) => s.label)
      const answers = answersOf(off)
      for (const [answer] of answers) expect(labels).toContain(answer)
      // What only a channel needs is not computed while the channel is off.
      for (const only of ['query/contributions', 'query/scoreContributions', 'query/reconstruction'])
        expect(labels).not.toContain(only)
      // The answers, and the rest of the tape, are those of the untimed model.
      for (const [answer, verb] of answers)
        expect(numbers(q[answer]), answer).toEqual(numbers(verbOf(off, verb)?.(queries)))
      const traced = (run: Run): number => run.events.filter((e) => e.type === 'metric' || e.type === 'tensor').length
      expect(traced(fitted.run)).toBe(traced(off.run))
    })

    it('leave no trace when all are off', () => {
      const fitted = model.fit(data, { key: key(3) })
      const q = fitted.query(queries)
      expect([fitted.observed, q.observed, q.run.events]).toEqual([{}, {}, []])
      const tapes = [fitted.run]
      const live = model.session?.(data)
      if (live !== undefined) {
        live.advance()
        tapes.push(live.run())
      }
      const kept = row.defaults ?? []
      for (const path of kept) expect(pathsOf(fitted.run)).toContain(path)
      for (const name of [...fitNames, ...predictNames].filter((n) => !kept.includes(n)))
        for (const tape of tapes) expect(pathsOf(tape)).not.toContain(name)
    })

    it('do not change an answer, and hold what the verbs answer', () => {
      const off = model.fit(data, { key: key(3) })
      const fitted = on.fit(data, { key: key(3) })
      const q = fitted.query(queries)
      for (const [answer, verb] of known) {
        const ask = verbOf(off, verb)
        expect(answer in q, answer).toBe(typeof ask === 'function')
        if (ask === undefined) continue
        const expected = numbers(ask(queries))
        expect(numbers(q[answer]), answer).toEqual(expected)
        expect(numbers(verbOf(fitted, verb)?.(queries)), verb).toEqual(expected)
      }
      for (const [verb, channel] of Object.entries(row.same ?? {})) {
        const answer = (off as unknown as Record<string, (x: unknown) => unknown>)[verb]
        expect(answer, verb).toBeTypeOf('function')
        expect(numbers(q.observed[channel]), `${verb} and ${channel}`).toEqual(
          numbers((answer as (x: unknown) => unknown)(queries)),
        )
      }
      const sums = row.sums ?? ('query/contributions' in model.channels.predict ? [DEFAULT_SUM] : [])
      for (const sum of sums) checkSum(sum, q, fitted.params)
    })
  })
}
