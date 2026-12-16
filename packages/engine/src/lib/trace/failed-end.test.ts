/**
 * A run whose computation throws leaves a tape that ends: an `end` event of status `failed` with the error's message
 * for its reason, and the error goes on unchanged (observability audit D-F10, D-B2). The runner and a session both.
 */

import { describe, expect, it } from 'vitest'
import { dict } from '../space/index.ts'
import { type Algorithm, runAlgorithm } from './algorithm.ts'
import { scalar } from './contract.ts'
import type { EndEvent, Run } from './events.ts'
import { metricSeries } from './query.ts'
import { defineMethod, session } from './session.ts'
import { recorder } from './tracer.ts'

const endsOf = (run: Run): EndEvent[] => run.events.filter((e): e is EndEvent => e.type === 'end')

/** Counts up, observing the count, and throws `boom` when asked to take step `at`. */
const counting = (at: number, hooks: Partial<Algorithm<number>> = {}): Algorithm<number> => ({
  name: 'counting',
  config: {},
  init: () => 0,
  step: (s) => {
    if (s === at) throw new Error(`boom at step ${s}`)
    return s + 1
  },
  observe: (s) => ({ metrics: { count: s } }),
  ...hooks,
})

describe('runAlgorithm with a step that throws', () => {
  it('ends the tape failed with the message, keeps the steps before it, and throws the same error', () => {
    const rec = recorder()
    const algorithm = counting(2)
    let thrown: unknown
    try {
      runAlgorithm(algorithm, { seed: 0, maxSteps: 10, tracer: rec })
    } catch (error) {
      thrown = error
    }
    expect(thrown).toBeInstanceOf(Error)
    expect((thrown as Error).message).toBe('boom at step 2')
    const run = rec.run()
    expect(metricSeries(run, 'count').values).toEqual([0, 1, 2])
    const ends = endsOf(run)
    expect(ends).toHaveLength(1)
    expect(ends[0]).toMatchObject({ status: 'failed', steps: 2, reason: 'boom at step 2' })
    expect(run.events.at(-1)).toBe(ends[0])
  })

  it('rethrows the very error the step threw', () => {
    const failure = new RangeError('out of range')
    const algorithm = counting(1, {
      step: () => {
        throw failure
      },
    })
    const caught = (): unknown => {
      try {
        runAlgorithm(algorithm, { seed: 0, maxSteps: 5, tracer: recorder() })
      } catch (error) {
        return error
      }
      return undefined
    }
    expect(caught()).toBe(failure)
  })

  it('does the same with no tracer: the throw is all there is', () => {
    expect(() => runAlgorithm(counting(2), { seed: 0, maxSteps: 10 })).toThrow('boom at step 2')
    expect(runAlgorithm(counting(99), { seed: 0, maxSteps: 4 })).toMatchObject({
      state: 4,
      steps: 4,
      status: 'completed',
    })
  })

  it('ends a healthy run exactly as before', () => {
    const rec = recorder()
    runAlgorithm(counting(99), { seed: 0, maxSteps: 3, tracer: rec })
    const ends = endsOf(rec.run())
    expect(ends).toHaveLength(1)
    expect(ends[0]).toMatchObject({ status: 'completed', steps: 3, reason: 'maximum number of iterations (3) reached' })
  })

  it('ends the tape when init, an observation or done throws, and words a thrown string as it is', () => {
    const reasonOf = (algorithm: Algorithm<number>): string | undefined => {
      const rec = recorder()
      expect(() => runAlgorithm(algorithm, { seed: 0, maxSteps: 10, tracer: rec })).toThrow()
      const ends = endsOf(rec.run())
      expect(ends).toHaveLength(1)
      expect(ends[0]?.status).toBe('failed')
      return ends[0]?.reason
    }
    expect(
      reasonOf(
        counting(99, {
          init: () => {
            throw new Error('no start')
          },
        }),
      ),
    ).toBe('no start')
    expect(
      reasonOf(
        counting(99, {
          observe: (s) => {
            if (s === 3) throw new Error('cannot observe 3')
            return { metrics: { count: s } }
          },
        }),
      ),
    ).toBe('cannot observe 3')
    expect(
      reasonOf(
        counting(99, {
          done: (s) => {
            if (s === 2) throw new Error('done failed')
            return undefined
          },
        }),
      ),
    ).toBe('done failed')
    expect(
      reasonOf(
        counting(99, {
          step: () => {
            throw 'a plain string'
          },
        }),
      ),
    ).toBe('a plain string')
  })

  it('ends the run of an inner algorithm and the run around it', () => {
    const rec = recorder()
    const outer: Algorithm<number> = {
      name: 'outer',
      config: {},
      init: () => 0,
      step: (s, ctx) => {
        runAlgorithm(counting(1), { seed: 0, maxSteps: 5, parent: ctx.run })
        return s + 1
      },
    }
    expect(() => runAlgorithm(outer, { seed: 0, maxSteps: 3, tracer: rec })).toThrow('boom at step 1')
    const ends = endsOf(rec.run())
    expect(ends.map((e) => [e.runId, e.status, e.reason])).toEqual([
      ['outer:0/counting#1', 'failed', 'boom at step 1'],
      ['outer:0', 'failed', 'boom at step 1'],
    ])
  })
})

describe('a session whose step throws', () => {
  const failing = defineMethod<number, Record<string, never>>({
    name: 'failing',
    config: dict({}),
    make: () =>
      counting(2, {
        step: (s) => {
          if (s === 2) throw new Error('boom at step 2')
          return s + 1
        },
      }),
    contract: { count: scalar({ from: 'count' }) },
    defaults: {},
  })

  it('ends its run failed, once, stands where it was with the status failed, and throws the error', () => {
    const s = session(failing, { mode: 'live', steps: 10, logs: 'all' })
    expect(() => s.advance()).toThrow('boom at step 2')
    expect(s.status).toBe('failed')
    expect(s.t).toBe(0)
    const run = s.run()
    expect(endsOf(run)).toHaveLength(1)
    expect(endsOf(run)[0]).toMatchObject({ status: 'failed', steps: 2, reason: 'boom at step 2' })
    // Asked again, it does not take the failed step again, and the tape keeps its one end.
    expect(s.advance().status).toBe('failed')
    expect(endsOf(s.run())).toHaveLength(1)
  })

  it('does so in the eager mode too: the session throws while it is built', () => {
    expect(() => session(failing, { mode: 'eager', steps: 10 })).toThrow('boom at step 2')
  })
})
