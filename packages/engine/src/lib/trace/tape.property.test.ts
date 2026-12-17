import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { EventTape } from './_tape.ts'
import type { Algorithm } from './algorithm.ts'
import { seek } from './checkpoint.ts'
import type { Run, TraceEvent } from './events.ts'
import { episodes, frames, messages, metricSeries, runTree, subSteps, summary, tensorSeries } from './query.ts'
import { recorder } from './tracer.ts'

const RUNS = ['r', 'r/c#1', 'r/c#2'] as const

type Op =
  | {
      readonly op: 'metric'
      readonly name: string
      readonly run: number
      readonly step: number
      readonly value: number
    }
  | { readonly op: 'tensor'; readonly name: string; readonly run: number; readonly step: number }
  | { readonly op: 'message'; readonly kind: string; readonly run: number; readonly step: number }
  | { readonly op: 'frame' | 'episode' | 'run' | 'end' | 'log'; readonly run: number; readonly step: number }
  | { readonly op: 'checkpoint'; readonly run: number; readonly step: number }
  | { readonly op: 'forget'; readonly index: number }
  | { readonly op: 'view' }
  | { readonly op: 'read' }

const run = fc.integer({ min: 0, max: 2 })
const step = fc.integer({ min: 0, max: 6 })
const ops: fc.Arbitrary<readonly Op[]> = fc.array(
  fc.oneof(
    {
      weight: 6,
      arbitrary: fc.record({
        op: fc.constant('metric' as const),
        name: fc.constantFrom('a', 'b', 'c'),
        run,
        step,
        value: fc.double(),
      }),
    },
    {
      weight: 3,
      arbitrary: fc.record({ op: fc.constant('tensor' as const), name: fc.constantFrom('w', 'v'), run, step }),
    },
    {
      weight: 4,
      arbitrary: fc.record({ op: fc.constant('message' as const), kind: fc.constantFrom('k', 'j', 'm'), run, step }),
    },
    {
      weight: 1,
      arbitrary: fc.record({
        op: fc.constantFrom('frame' as const, 'episode' as const, 'run' as const, 'end' as const, 'log' as const),
        run,
        step,
      }),
    },
    { weight: 2, arbitrary: fc.record({ op: fc.constant('checkpoint' as const), run, step }) },
    { weight: 8, arbitrary: fc.record({ op: fc.constant('forget' as const), index: fc.nat({ max: 400 }) }) },
    { weight: 1, arbitrary: fc.constant({ op: 'view' as const }) },
    { weight: 2, arbitrary: fc.constant({ op: 'read' as const }) },
  ),
  { minLength: 20, maxLength: 260, size: 'max' },
)

/** Counts up from the checkpoint it is given (the states differ, so a tie between checkpoints of one step shows). */
const count: Algorithm<number> = {
  name: 'count',
  config: {},
  init: () => 0,
  step: (s) => s + 1,
  serialise: (s) => s,
  deserialise: (j) => j as number,
}

/** What every reader of query.ts and seek answer over a run (a thrown error is an answer too). */
function answers(r: Run): unknown {
  const seeks = [-1, 0, 1, 3, 6, 9].map((s) => {
    try {
      return seek(count, r, s, { seed: 0 })
    } catch (e) {
      return String(e)
    }
  })
  return {
    metrics: ['a', 'b', 'c', 'none'].map((n) => [metricSeries(r, n), ...RUNS.map((id) => metricSeries(r, n, id))]),
    tensors: ['w', 'v', 'none'].map((n) => [tensorSeries(r, n), ...RUNS.map((id) => tensorSeries(r, n, id))]),
    messages: [
      messages(r),
      ...['k', 'j', 'm', 'none'].map((k) => messages(r, k)),
      ...RUNS.map((id) => messages(r, undefined, id)),
      ...RUNS.map((id) => messages(r, 'k', id)),
    ],
    subSteps: [
      subSteps(r),
      ...[0, 1, 2, 3, 6, 9, Number.NaN].map((s) => subSteps(r, { step: s })),
      ...[0, 2, 5].map((s) => subSteps(r, { step: s, kind: ['k', 'm'], runId: 'r/c#1' })),
      subSteps(r, { kind: 'j' }),
      ...RUNS.map((id) => subSteps(r, { runId: id })),
      ...RUNS.map((id) => subSteps(r, { runId: id, step: 3 })),
    ],
    frames: [frames(r), ...RUNS.map((id) => frames(r, id))],
    episodes: [episodes(r), ...RUNS.map((id) => episodes(r, id))],
    runTree: runTree(r),
    summary: summary(r),
    seeks,
  }
}

/** The same answers from a plain run holding the events, which the readers scan. */
const scanned = (events: readonly TraceEvent[]): Run => ({ schema: 'omai.run/1', events: [...events] })

describe('a view of the tape answers as a scan of its events does', () => {
  it('after any appends and forgets, compactions included, for the view of now and for views made earlier', () => {
    let compactions = 0
    fc.assert(
      fc.property(ops, fc.boolean(), fc.integer({ min: 1, max: 6 }), (list, sorted, floor) => {
        // A low floor compacts often, so positions move under the index many times in a short list.
        const rec = new EventTape(floor)
        const all: TraceEvent[] = []
        const views: { readonly view: Run; readonly made: readonly TraceEvent[] }[] = []
        let counter = 0
        let lastCheckpoint = 0
        const put = (e: TraceEvent): void => {
          all.push(e)
          rec.append(e)
        }
        const gone = new Set<TraceEvent>()
        const liveNow = (): TraceEvent[] => all.filter((e) => !gone.has(e))
        const check = (): void => {
          // The events that should be on the tape, kept apart from the tape (which may hold tombstones that a read of
          // `events` would compact away).
          const live = liveNow()
          expect(answers(rec.view())).toEqual(answers(scanned(live)))
          // An older view reads what it held, less what has been forgotten since.
          const alive = new Set(live)
          for (const v of views) expect(answers(v.view)).toEqual(answers(scanned(v.made.filter((e) => alive.has(e)))))
        }
        for (const o of list) {
          const runId = 'run' in o ? (RUNS[o.run] ?? 'r') : 'r'
          switch (o.op) {
            case 'metric':
              put({ type: 'metric', runId, step: o.step, name: o.name, value: o.value })
              break
            case 'tensor':
              put({ type: 'tensor', runId, step: o.step, name: o.name, role: 'state', shape: [1], values: [counter++] })
              break
            case 'message':
              put({ type: 'message', runId, step: o.step, kind: o.kind, payload: { n: counter++ } })
              break
            case 'frame':
              put({ type: 'frame', runId, step: o.step, frame: { n: counter++ } })
              break
            case 'episode':
              put({ type: 'episode', runId, episode: counter++, return: o.step, length: 1, terminated: true })
              break
            case 'run':
              put({
                type: 'run',
                runId,
                name: 'x',
                seed: 0,
                version: '1',
                config: {},
                // A child names its parent (a run that named itself would make a run tree that never ends).
                ...(o.run > 0 && o.step > 2 ? { parent: 'r' } : {}),
              })
              break
            case 'end':
              put({ type: 'end', runId, status: 'completed', steps: o.step, summary: { n: counter++ } })
              break
            case 'log':
              put({ type: 'log', runId, step: o.step, level: 'info', text: 'x' })
              break
            case 'checkpoint': {
              // Steps in order when asked to (what one run writes), arbitrary otherwise (child runs write their own).
              lastCheckpoint += o.step % 2
              const s = sorted ? lastCheckpoint : o.step
              put({ type: 'checkpoint', runId, step: s, state: counter++ })
              break
            }
            case 'forget':
              if (all.length > 0) {
                const e = all[o.index % all.length] as TraceEvent
                rec.forget(e)
                gone.add(e)
              }
              break
            case 'view':
              views.push({ view: rec.view(), made: liveNow() })
              break
            case 'read':
              check()
              break
          }
        }
        check()
        expect([...rec.events]).toEqual(liveNow())
        compactions += rec.compactions
      }),
    )
    // The lists are long enough, and the floor low enough, for the log to have been compacted many times.
    expect(compactions).toBeGreaterThan(10)
  })

  it('answers from the index: a view whose events cannot be read still reads', () => {
    const rec = recorder()
    for (let t = 0; t < 30; t++) {
      rec.emit({ type: 'metric', runId: 'r', step: t, name: 'a', value: t })
      rec.emit({ type: 'message', runId: 'r', step: t, kind: 'k', payload: { t } })
      if (t % 10 === 0) rec.emit({ type: 'checkpoint', runId: 'r', step: t, state: t })
    }
    const view = rec.run()
    const expected = answers(scanned(rec.tape.events))
    Object.defineProperty(view, 'events', {
      get: () => {
        throw new Error('the readers scanned the events')
      },
    })
    expect(answers(view)).toEqual(expected)
  })
})

describe('what is new on a tape', () => {
  it('since gives the live events appended from a cursor, and a cursor survives forgets and compactions', () => {
    fc.assert(
      fc.property(ops, (list) => {
        const rec = recorder()
        const all: TraceEvent[] = []
        let cursor = 0
        let counter = 0
        let seenFrom = 0
        const gone = new Set<TraceEvent>()
        for (const o of list) {
          if (o.op === 'forget') {
            if (all.length > 0) {
              const e = all[o.index % all.length] as TraceEvent
              rec.forget(e)
              gone.add(e)
            }
          } else if (o.op === 'read') {
            const got = rec.tape.since(cursor)
            expect(got.events).toEqual(all.slice(seenFrom).filter((e) => !gone.has(e)))
            expect(got.cursor).toBe(all.length)
            cursor = got.cursor
            seenFrom = all.length
          } else if (o.op !== 'view') {
            const e: TraceEvent = { type: 'log', runId: 'r', step: counter++, level: 'info', text: o.op }
            all.push(e)
            rec.emit(e)
          }
        }
        const live = all.filter((e) => !gone.has(e))
        expect(rec.tape.since(0).events).toEqual(live)
        expect(rec.tape.since(all.length).events).toEqual([])
        expect(rec.tape.size).toBe(live.length)
        expect(rec.tape.version).toBe(all.length + rec.tape.forgotten)
      }),
    )
  })
})
