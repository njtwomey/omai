import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { dict } from '../space/index.ts'
import { type Algorithm, divergedIfNotFinite, runAlgorithm, toleranceStop } from './algorithm.ts'
import { event, On, scalar } from './contract.ts'
import type { EndEvent, Run } from './events.ts'
import { TraceEventSchema } from './events.ts'
import { traceCall } from './instrument.ts'
import { parseRun, replay } from './replay.ts'
import { defineMethod, session } from './session.ts'
import { recorder, startRun } from './tracer.ts'

const endOf = (run: Run): EndEvent => run.events.filter((e): e is EndEvent => e.type === 'end').at(-1) as EndEvent

/** Halves its state from 8 and stops below `tol`, saying so with the value against the tolerance. */
const halving = (tol: number, calls?: { n: number }): Algorithm<number> => ({
  name: 'halving',
  config: {},
  init: () => 8,
  step: (x) => x / 2,
  done: (x) => (x < tol ? 'converged' : undefined),
  observe: (x) => ({ metrics: { x } }),
  reason: (x) => {
    if (calls !== undefined) calls.n += 1
    return toleranceStop('value below tolerance', x, tol)
  },
})

const endAfter = (algorithm: Algorithm<number>, maxSteps: number): EndEvent => {
  const rec = recorder()
  runAlgorithm(algorithm, { seed: 0, maxSteps, tracer: rec })
  return endOf(rec.run())
}

describe('a search that counts its candidates', () => {
  const search = (nan: number, succeeded: number, verdict: 'converged' | 'stopped'): Algorithm<number> => ({
    name: 'search',
    config: {},
    init: () => 0,
    step: (t) => t + 1,
    done: (t) => (t >= 1 ? verdict : undefined),
    reason: () => 'over',
    tally: () => ({ nan, succeeded }),
  })

  it('adds the counts to the reason when a candidate had no value', () => {
    expect(endAfter(search(2, 3, 'stopped'), 5)).toMatchObject({
      status: 'stopped',
      reason: 'over; 2 of 5 candidates gave a value that is not a number',
    })
    expect(endAfter(search(0, 3, 'stopped'), 5)).toMatchObject({ status: 'stopped', reason: 'over' })
  })

  it('ends diverged a run with no candidate that had a value, unless it converged', () => {
    expect(endAfter(search(4, 0, 'stopped'), 5)).toMatchObject({
      status: 'diverged',
      reason: 'no candidate gave a number (4 tried)',
    })
    expect(endAfter(search(4, 0, 'converged'), 5)).toMatchObject({
      status: 'converged',
      reason: 'over; 4 of 4 candidates gave a value that is not a number',
    })
  })
})

describe('the end event says why the run ended', () => {
  it('carries the algorithm’s reason, and the stop test’s value and tolerance in the summary', () => {
    expect(endAfter(halving(1), 10)).toEqual({
      type: 'end',
      runId: 'halving:0',
      status: 'converged',
      steps: 4,
      summary: { x: 0.5, stopValue: 0.5, stopTolerance: 1 },
      reason: 'value below tolerance (0.5 against 1)',
    })
  })

  it('takes a plain string as a reason, with no numbers added to the summary', () => {
    const end = endAfter({ ...halving(1), reason: () => 'small enough' }, 10)
    expect(end).toMatchObject({ status: 'converged', reason: 'small enough', summary: { x: 0.5 } })
    expect(Object.keys(end.summary)).toEqual(['x'])
  })

  it('says the budget ran out when a run ends `completed` with no verdict of its own', () => {
    const end = endAfter(halving(1e-300), 3)
    expect(end).toMatchObject({ status: 'completed', steps: 3, reason: 'maximum number of iterations (3) reached' })
    expect(end.summary).toEqual({ x: 1 })
  })

  it('says a state that left the finite numbers did, unless the algorithm says more', () => {
    const blowUp: Algorithm<number> = {
      name: 'blowUp',
      config: {},
      init: () => 1,
      step: () => Number.NaN,
      done: (x) => (Number.isNaN(x) ? 'diverged' : undefined),
    }
    expect(endAfter(blowUp, 5)).toMatchObject({ status: 'diverged', reason: 'objective or state not finite' })
    expect(endAfter({ ...blowUp, reason: () => 'the step was NaN' }, 5)).toMatchObject({
      status: 'diverged',
      reason: 'the step was NaN',
    })
  })

  it('ends a loop whose loss is not finite diverged, where it would have run its budget out', () => {
    // The loss halves, then turns NaN at step 3: a `done` that is only a step count ends `completed` with NaN on the tape.
    const loss = (t: number): number => (t < 3 ? 8 / 2 ** t : Number.NaN)
    const loop = (watched: boolean): Algorithm<number> => ({
      name: 'loop',
      config: {},
      init: () => 0,
      step: (t) => t + 1,
      done: (t) => (watched ? divergedIfNotFinite(loss(t)) : undefined) ?? (t >= 6 ? 'completed' : undefined),
      observe: (t) => ({ metrics: { loss: loss(t) } }),
    })
    expect(endAfter(loop(false), 10)).toMatchObject({ status: 'completed', steps: 6 })
    expect(endAfter(loop(true), 10)).toMatchObject({
      status: 'diverged',
      steps: 3,
      reason: 'objective or state not finite',
    })
  })

  it('leaves a run that has nothing to say without a reason', () => {
    const { reason: _reason, ...silent } = halving(1)
    const end = endAfter(silent, 10)
    expect(end.status).toBe('converged')
    expect('reason' in end).toBe(false)
  })

  it('asks for the reason once, at the end, and never with no tracer', () => {
    const calls = { n: 0 }
    runAlgorithm(halving(1, calls), { seed: 0, maxSteps: 10 })
    expect(calls.n).toBe(0)
    endAfter(halving(1, calls), 10)
    expect(calls.n).toBe(1)
  })

  it('takes a reason from a run handle directly', () => {
    const rec = recorder()
    startRun(rec, { name: 'r', seed: 0, config: {} }).end('failed', 2, {}, 'no feasible point')
    expect(endOf(rec.run())).toMatchObject({ status: 'failed', reason: 'no feasible point' })
  })

  it('gives a traced call that threw the error’s message', () => {
    const rec = recorder()
    expect(() =>
      traceCall(
        'boom',
        () => {
          throw new Error('singular matrix')
        },
        { tracer: rec },
      ),
    ).toThrow('singular matrix')
    expect(endOf(rec.run())).toMatchObject({ status: 'failed', reason: 'singular matrix' })
  })
})

describe('divergedIfNotFinite', () => {
  it('lets a run go on while every number is finite', () => {
    expect(divergedIfNotFinite()).toBeUndefined()
    expect(divergedIfNotFinite(0, -3.5, 1e300)).toBeUndefined()
    expect(divergedIfNotFinite([1, 2, 3], new Float64Array([4, 5]))).toBeUndefined()
  })

  it('says diverged at a NaN or an infinity, alone or in a list', () => {
    expect(divergedIfNotFinite(Number.NaN)).toBe('diverged')
    expect(divergedIfNotFinite(1, Number.POSITIVE_INFINITY)).toBe('diverged')
    expect(divergedIfNotFinite(1, [2, Number.NEGATIVE_INFINITY])).toBe('diverged')
    expect(divergedIfNotFinite(new Float64Array([0, Number.NaN]))).toBe('diverged')
  })
})

describe('the reason through a session', () => {
  const counter = defineMethod<number, Record<string, never>>({
    name: 'counter',
    config: dict({}),
    make: () => ({
      name: 'count',
      config: {},
      init: () => 0,
      step: (s, ctx) => {
        if ((s + 1) % 3 === 0) ctx.emit('tick/end', { at: s + 1 })
        return s + 1
      },
      done: (s) => (s >= 100 ? 'converged' : undefined),
      reason: (s) => toleranceStop('count reached the target', s, 100),
    }),
    contract: { 'tick/end': event({ context: { at: 'the count' } }), count: scalar() },
  })

  it('keeps what a hook’s stop(reason) was given', () => {
    const s = session(counter, {
      mode: 'eager',
      steps: 50,
      logs: { 'tick/end': On((h) => h.stop(`tick ${(h.context as { at: number }).at}`)) },
    })
    expect(s.status).toBe('stopped')
    expect(endOf(s.run())).toMatchObject({ status: 'stopped', steps: 3, reason: 'tick 3' })
  })

  it('keeps the first reason when a step is stopped twice', () => {
    const s = session(counter, {
      mode: 'eager',
      steps: 50,
      logs: {
        'tick/end': On((h) => {
          h.stop('first')
          h.stop('second')
        }),
      },
    })
    expect(endOf(s.run()).reason).toBe('first')
  })

  it('says so when the caller stops it', () => {
    const s = session(counter, { mode: 'live', steps: 50 })
    s.advance({ steps: 2 })
    s.stop?.()
    expect(endOf(s.run())).toMatchObject({ status: 'stopped', steps: 2, reason: 'stopped by the caller' })
  })

  it('takes the algorithm’s own reason and its numbers, and the budget as the default', () => {
    expect(endOf(session(counter, { mode: 'eager', steps: 1000 }).run())).toMatchObject({
      status: 'converged',
      steps: 100,
      reason: 'count reached the target (100 against 100)',
      summary: { stopValue: 100, stopTolerance: 100 },
    })
    expect(endOf(session(counter, { mode: 'eager', steps: 7 }).run())).toMatchObject({
      status: 'completed',
      steps: 7,
      reason: 'maximum number of iterations (7) reached',
    })
  })
})

describe('tapes recorded before the reason existed', () => {
  const stored = readFileSync(
    new URL('../../../../../examples/autodiff/newton/tape-newton.json', import.meta.url),
    'utf8',
  )

  it('an end event with no reason validates, with one it keeps it, and a reason that is not text is refused', () => {
    const end = { type: 'end', runId: 'r', status: 'converged', steps: 3, summary: { loss: 0 } }
    expect(TraceEventSchema.parse(end)).toEqual(end)
    expect(TraceEventSchema.parse({ ...end, reason: 'done' })).toEqual({ ...end, reason: 'done' })
    expect(TraceEventSchema.safeParse({ ...end, reason: 3 }).success).toBe(false)
  })

  it('a stored tape parses and replays, whether or not its end events have a reason', () => {
    const run = parseRun(stored)
    const stripped = {
      ...run,
      events: run.events.map((e) => {
        if (e.type !== 'end') return e
        const { reason: _reason, ...rest } = e
        return rest
      }),
    }
    for (const tape of [run, parseRun(JSON.stringify(stripped))]) {
      const seen: string[] = []
      replay(tape, { end: (e) => seen.push(e.status) })
      expect(seen).toEqual(['converged'])
    }
    const withReason = JSON.stringify({
      ...stripped,
      events: stripped.events.map((e) => (e.type === 'end' ? { ...e, reason: 'gradient norm below tolerance' } : e)),
    })
    expect(endOf(parseRun(withReason)).reason).toBe('gradient norm below tolerance')
  })
})
