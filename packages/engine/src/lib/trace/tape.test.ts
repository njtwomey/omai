import { describe, expect, it } from 'vitest'
import { dict } from '../space/index.ts'
import { EventTape } from './_tape.ts'
import { Log, scalar } from './contract.ts'
import type { MetricEvent, Run, RunEvent, TraceEvent } from './events.ts'
import { messages, metricSeries } from './query.ts'
import { exportRun, isRun, mergeRuns, parseRun } from './replay.ts'
import { defineMethod, session } from './session.ts'
import { tapeOf } from './tape.ts'
import { recorder } from './tracer.ts'

const metric = (step: number, name = 'a', runId = 'r'): MetricEvent => ({
  type: 'metric',
  runId,
  step,
  name,
  value: step * 2,
})

describe('the tape of a recorder', () => {
  it('keeps events as a log: the events array stays the same object while events are appended and forgotten', () => {
    const rec = recorder()
    const events = rec.events
    const kept = [metric(0), metric(1), metric(2)]
    for (const e of kept) rec.emit(e)
    expect(rec.events).toBe(events)
    expect(events).toEqual(kept)
    rec.forget(kept[1] as MetricEvent)
    // Reading after a forget compacts the log in place, so what a caller holds is still the log.
    expect(rec.events).toBe(events)
    expect(events).toEqual([kept[0], kept[2]])
    rec.forget(metric(2))
    rec.forget(kept[1] as MetricEvent)
    expect(rec.events).toEqual([kept[0], kept[2]])
  })

  it('leaves tombstones for forgotten events and compacts the log once a quarter of it is dead', () => {
    const tape = new EventTape(1)
    const all: MetricEvent[] = []
    for (let t = 0; t < 40; t++) {
      const e = metric(t)
      all.push(e)
      tape.append(e)
    }
    expect([tape.size, tape.forgotten, tape.version, tape.compactions]).toEqual([40, 0, 40, 0])
    // 10 of 40 is a quarter, not more than one: the log still holds the tombstones.
    for (const e of all.slice(0, 10)) tape.forget(e)
    expect([tape.size, tape.forgotten, tape.version, tape.compactions]).toEqual([30, 10, 50, 0])
    expect(metricSeries(tape.view(), 'a').steps).toEqual(all.slice(10).map((e) => e.step))
    tape.forget(all[10] as MetricEvent)
    expect([tape.size, tape.forgotten, tape.compactions]).toEqual([29, 11, 1])
    expect(tape.events).toEqual(all.slice(11))
    expect(metricSeries(tape.view(), 'a').steps).toEqual(all.slice(11).map((e) => e.step))
  })

  it('works out which runs are inside others once, and again when a run begins or is forgotten', () => {
    const opened = (runId: string, parent?: string): RunEvent => ({
      type: 'run',
      runId,
      name: 'n',
      seed: 0,
      version: 'v',
      config: {},
      ...(parent === undefined ? {} : { parent }),
    })
    const tape = new EventTape()
    tape.append(opened('outer'))
    tape.append(opened('inner', 'outer'))
    tape.append(metric(0, 'a', 'outer'))
    tape.append(metric(0, 'a', 'inner'))
    for (let i = 0; i < 20; i++) expect(metricSeries(tape.view(), 'a').steps).toEqual([0])
    expect(tape.innerScans).toBe(1)
    // More events of the runs known: nothing to work out again.
    tape.append(metric(1, 'a', 'outer'))
    expect(metricSeries(tape.view(), 'a').steps).toEqual([0, 1])
    expect(tape.innerScans).toBe(1)
    // A run begins inside another: its events are not the outer run's.
    const later = opened('later', 'outer')
    tape.append(later)
    tape.append(metric(2, 'a', 'later'))
    expect(metricSeries(tape.view(), 'a').steps).toEqual([0, 1])
    expect(tape.innerScans).toBe(2)
    // A run event forgotten: the run is no longer known to be inside, and what was worked out is not kept.
    tape.forget(later)
    expect(metricSeries(tape.view(), 'a').steps).toEqual([0, 1, 2])
    expect(tape.innerScans).toBe(3)
  })

  it('a view made before a compaction still reads what it held, less what was forgotten', () => {
    const tape = new EventTape(1)
    const all = Array.from({ length: 12 }, (_, t) => metric(t))
    for (const e of all.slice(0, 8)) tape.append(e)
    const early = tape.view()
    for (const e of all.slice(8)) tape.append(e)
    for (const e of all.slice(0, 5)) tape.forget(e)
    expect(tape.compactions).toBeGreaterThan(0)
    expect(metricSeries(early, 'a').steps).toEqual([5, 6, 7])
    expect(early.events.map((e) => (e as MetricEvent).step)).toEqual([5, 6, 7])
    expect(metricSeries(tape.view(), 'a').steps).toEqual([5, 6, 7, 8, 9, 10, 11])
  })

  it('since gives what was appended from a cursor, and the cursor to ask from next', () => {
    const rec = recorder()
    const first = [metric(0), metric(1)]
    for (const e of first) rec.emit(e)
    const a = rec.tape.since(0)
    expect(a).toEqual({ events: first, cursor: 2 })
    const second = [metric(2), metric(3)]
    for (const e of second) rec.emit(e)
    rec.forget(second[0] as MetricEvent)
    expect(rec.tape.since(a.cursor)).toEqual({ events: [second[1]], cursor: 4 })
    expect(rec.tape.since(4)).toEqual({ events: [], cursor: 4 })
    expect(rec.tape.forgotten).toBe(1)
  })
})

describe('the view a recorder hands out as its run', () => {
  const sample = (): ReturnType<typeof recorder> => {
    const rec = recorder()
    rec.emit({ type: 'run', runId: 'r', name: 'x', seed: 0, version: '1', config: {} })
    rec.emit(metric(0))
    rec.emit({ type: 'message', runId: 'r', step: 0, kind: 'k', payload: { n: 1 } })
    rec.emit({ type: 'checkpoint', runId: 'r', step: 0, state: 7 })
    rec.emit({ type: 'end', runId: 'r', status: 'completed', steps: 1, summary: {} })
    return rec
  }

  it('is a Run that spreads, stringifies, parses and clones like the plain run of its events', () => {
    const rec = sample()
    const view = rec.run()
    const plain: Run = { schema: 'omai.run/1', events: [...rec.events] }
    expect(Object.keys(view)).toEqual(['schema', 'events'])
    expect(view).toEqual(plain)
    expect({ ...view }).toEqual(plain)
    expect(JSON.stringify(view)).toBe(JSON.stringify(plain))
    expect(exportRun(view)).toBe(exportRun(plain))
    expect(parseRun(exportRun(view))).toEqual(plain)
    expect(structuredClone(view)).toEqual(plain)
    expect(mergeRuns([view, view]).events).toEqual([...plain.events, ...plain.events])
  })

  it('is a valid run to the schema', () => {
    const rec = sample()
    expect(isRun(rec.run())).toBe(true)
    expect(parseRun(rec.run()).events).toHaveLength(5)
  })

  it('is the tape as it stood at the call: later events are not in it, and its events are built once', () => {
    const rec = sample()
    const view = rec.run()
    rec.emit(metric(1))
    rec.emit({ type: 'message', runId: 'r', step: 1, kind: 'k', payload: { n: 2 } })
    expect(metricSeries(view, 'a').steps).toEqual([0])
    expect(messages(view).map((m) => m.step)).toEqual([0])
    expect(view.events.length).toBe(5)
    expect(view.events).toBe(view.events)
    expect(metricSeries(rec.run(), 'a').steps).toEqual([0, 1])
    expect(rec.run().events.length).toBe(7)
  })

  it('answers the readers from the index: with its events unreadable it still reads', () => {
    const rec = sample()
    const view = rec.run()
    Object.defineProperty(view, 'events', {
      get: () => {
        throw new Error('scanned')
      },
    })
    expect(metricSeries(view, 'a').values).toEqual([0])
    expect(messages(view, 'k').length).toBe(1)
  })

  it('a hand-made run with the same events is scanned and answers the same', () => {
    const rec = sample()
    const plain: Run = { schema: 'omai.run/1', events: [...rec.events] }
    expect(metricSeries(plain, 'a')).toEqual(metricSeries(rec.run(), 'a'))
    expect(messages(plain)).toEqual(messages(rec.run()))
  })
})

describe('a session and its tape', () => {
  const counter = defineMethod<number, Record<string, never>, string>({
    name: 'counter',
    config: dict({}),
    make: () => ({
      name: 'count',
      config: {},
      init: () => 0,
      step: (s, ctx) => {
        ctx.log('count', s)
        return s + 1
      },
      serialise: (s) => s,
      deserialise: (j) => j as number,
    }),
    contract: { count: scalar() },
    defaults: { count: Log() },
  })

  it('hands out its run as a view of the tape it keeps, which a window slides', () => {
    const s = session(counter, { mode: 'live', steps: 100, logs: { count: Log({ keep: 3 }) }, checkpointEvery: 10 })
    s.advance({ steps: 50 })
    const tape = tapeOf(s.run())
    expect(tape).toBeDefined()
    const cursor = tape?.since(0).cursor ?? 0
    const before = s.run()
    const held = s.run().events
    s.advance({ steps: 20 })
    // The array a view has built keeps what it held; a read through the index no longer finds what the window forgot.
    expect(held.filter((e) => e.type === 'metric').map((e) => (e as MetricEvent).step)).toEqual([47, 48, 49])
    expect(metricSeries(before, 'count').steps).toEqual([])
    expect(metricSeries(s.run(), 'count').steps).toEqual([67, 68, 69])
    expect(tape?.forgotten).toBeGreaterThan(60)
    const news = tape?.since(cursor).events ?? []
    expect(news.filter((e: TraceEvent) => e.type === 'metric').map((e) => (e as MetricEvent).step)).toEqual([
      67, 68, 69,
    ])
    expect(s.stateAt(33)).toBe(33)
  })

  it('has no tape when it keeps nothing', () => {
    const s = session(counter, { mode: 'eager', steps: 5, logs: 'off', past: false })
    expect(tapeOf(s.run())).toBeUndefined()
    expect(s.run().events).toEqual([])
  })
})
