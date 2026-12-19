import { describe, expect, it } from 'vitest'
import { foldIn, type Key, key, randomBits } from '../random/index.ts'
import { dict, int } from '../space/index.ts'
import type { Algorithm } from './algorithm.ts'
import { seek } from './checkpoint.ts'
import { derived, event, Log, On, type Subscription, scalar } from './contract.ts'
import type { Run, RunEvent } from './events.ts'
import { subRun } from './nesting.ts'
import { policies } from './policy.ts'
import { firstDifference, messages, metricSeries } from './query.ts'
import { exportRun, parseRun } from './replay.ts'
import { channels } from './schema.ts'
import { dataCard, defineMethod, type SessionOptions, session, zoom } from './session.ts'

/** Counts up by `by`, logging the count, firing `tick/end` every third step, with a native `twice` metric. */
const counter = defineMethod<number, { readonly by: number }>({
  name: 'counter',
  config: dict({ by: int(1, 5, { default: 1 }) }),
  make: (c) => {
    const alg: Algorithm<number> = {
      name: 'count',
      config: { by: c.by },
      init: () => 0,
      step: (s, ctx) => {
        ctx.log('count', s)
        if (ctx.wants('expensive')) ctx.log('expensive', -s)
        const next = s + c.by
        if (next % 3 === 0) ctx.emit('tick/end', { at: next })
        return next
      },
      done: (s) => (s >= 100 ? 'converged' : undefined),
      observe: (s) => ({ metrics: { twice: 2 * s } }),
      serialise: (s) => s,
      deserialise: (j) => j as number,
    }
    return alg
  },
  contract: {
    count: scalar(),
    expensive: scalar(),
    doubled: scalar({ from: 'twice' }),
    square: derived({ compute: (s: number) => s * s }),
    'tick/end': event({ context: { at: 'the count' } }),
  },
  defaults: { count: Log() },
  hooks: {
    stopAt: (o) => (h) => {
      if ((h.context as { at: number }).at >= (o as { at: number }).at) h.stop('enough')
    },
  },
})

describe('sessions', () => {
  it('eager and live modes record the same tape and reach the same state', () => {
    const eager = session(counter, { mode: 'eager', steps: 10, logs: 'all' })
    const live = session(counter, { mode: 'live', steps: 10, logs: 'all' })
    expect(live.t).toBe(0)
    live.advance({ steps: 3 })
    live.advance({ steps: 3 })
    live.advance()
    expect(live.t).toBe(10)
    expect(live.status).toBe('completed')
    expect(live.run()).toEqual(eager.run())
    expect(metricSeries(eager.run(), 'count').values).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    expect(metricSeries(eager.run(), 'doubled').values).toEqual([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
    expect(metricSeries(eager.run(), 'square').values).toEqual([0, 1, 4, 9, 16, 25, 36, 49, 64, 81, 100])
    expect(messages(eager.run(), 'tick/end').map((m) => m.step)).toEqual([2, 5, 8])
  })

  it("'off' keeps nothing and costs nothing, and the method's defaults are a small choice", () => {
    const off = session(counter, { mode: 'eager', steps: 10, logs: 'off', past: false })
    expect(off.state).toBe(10)
    expect(off.run().events).toEqual([])
    // Without a past an earlier step is the run replayed from its start (decided 2026-11-28; it used to throw).
    expect(off.stateAt(3)).toBe(3)
    const some = session(counter, { mode: 'eager', steps: 10 })
    expect(
      some
        .run()
        .events.filter((e) => e.type === 'metric')
        .every((e) => e.type === 'metric' && e.name === 'count'),
    ).toBe(true)
  })

  it("an 'off' session still keeps its past: it can seek a middle step, and only the run, checkpoints and end are kept", () => {
    const off = session(counter, { mode: 'eager', steps: 10, logs: 'off', checkpointEvery: 3 })
    expect(off.stateAt(5)).toBe(5)
    expect(new Set(off.run().events.map((e) => e.type))).toEqual(new Set(['run', 'checkpoint', 'end']))
  })

  it('without a past keeps no checkpoints whatever it logs, and seeks, probes and forks by replaying from the start', () => {
    const kept = session(counter, { mode: 'eager', steps: 20, config: { by: 2 }, logs: 'all' })
    const bare = session(counter, { mode: 'eager', steps: 20, config: { by: 2 }, logs: 'all', past: false })
    // The same tape as with a past, less its checkpoints.
    expect(kept.run().events.filter((e) => e.type === 'checkpoint')).toHaveLength(21)
    expect(bare.run().events).toEqual(kept.run().events.filter((e) => e.type !== 'checkpoint'))
    expect([bare.stateAt(0), bare.stateAt(5), bare.stateAt(19), bare.probe(7, 'square')]).toEqual([0, 10, 38, 196])
    const same = bare.fork(5)
    same.advance()
    expect(same.state).toBe(bare.state)
    // A fork without a past replays from its own first state, and keeps no checkpoint either.
    const slower = bare.fork(5, { config: { by: 1 } })
    slower.advance()
    expect([slower.state, slower.stateAt(7), slower.stateAt(5)]).toEqual([25, 12, 10])
    expect(slower.run().events.some((e) => e.type === 'checkpoint')).toBe(false)
  })

  it('observes the state only at the steps a subscribed path is due, and keeps the tape it kept before', () => {
    let observed: number[] = []
    const watched = defineMethod<number, { readonly by: number }>({
      ...counter,
      make: (c, k) => {
        const alg = counter.make(c, k)
        return {
          ...alg,
          observe: (s, t) => {
            observed.push(t)
            return alg.observe?.(s, t) ?? {}
          },
        }
      },
    })
    const observations = (logs: Subscription): number[] => {
      observed = []
      session(watched, { mode: 'eager', steps: 10, logs })
      return observed
    }
    // Nothing subscribed, with or without a past: no observation at all.
    expect(observations('off')).toEqual([])
    expect(observations({})).toEqual([])
    // A path every fourth or fifth step: those steps, and no others (not even the last).
    expect(observations({ count: Log({ every: 4 }) })).toEqual([0, 4, 8])
    expect(observations({ doubled: Log({ every: 5 }) })).toEqual([0, 5, 10])
    // A path on an event: the step after each firing.
    expect(observations({ doubled: Log({ every: 'tick/end' }) })).toEqual([3, 6, 9])
    // A path due at every step, whatever feeds it: every step, as before.
    expect(observations({ count: Log() })).toHaveLength(11)
    // The tapes are those of a session that observed every step.
    const tape = (logs: Subscription): readonly number[][] => {
      const s = session(counter, { mode: 'eager', steps: 10, logs })
      return [metricSeries(s.run(), 'doubled').steps, metricSeries(s.run(), 'doubled').values]
    }
    expect(tape({ doubled: Log({ every: 5 }) })).toEqual([
      [0, 5, 10],
      [0, 10, 20],
    ])
    expect(tape({ doubled: Log({ every: 'tick/end' }) })).toEqual([
      [3, 6, 9],
      [6, 12, 18],
    ])
    expect(tape({ doubled: Log({ every: 'logSpaced' }) })).toEqual([
      [0, 1, 2, 4, 8],
      [0, 2, 4, 8, 16],
    ])
  })

  it('schedules by steps and by events, and skips what nobody asked for', () => {
    const s = session(counter, {
      mode: 'eager',
      steps: 12,
      logs: { count: Log({ every: 4 }), doubled: Log({ every: ['tick/end', 2] }), square: Log({ every: 'tick/end' }) },
    })
    expect(metricSeries(s.run(), 'count').steps).toEqual([0, 4, 8])
    expect(metricSeries(s.run(), 'square').steps).toEqual([3, 6, 9, 12])
    expect(metricSeries(s.run(), 'doubled').steps).toEqual([6, 12])
    expect(metricSeries(s.run(), 'expensive').values).toEqual([])
    expect(s.stepsOf('tick/end')).toEqual([2, 5, 8, 11])
  })

  it('seeks any step from checkpoints, probes derived paths there, and forks exactly or on a new seed', () => {
    const s = session(counter, { mode: 'eager', steps: 20, checkpointEvery: 8, config: { by: 2 } })
    expect(s.stateAt(5)).toBe(10)
    expect(s.stateAt(20)).toBe(40)
    expect(s.probe(7, 'square')).toBe(196)
    expect(() => s.probe(7, 'count')).toThrow(/not a derived path/)
    expect(() => s.stateAt(21)).toThrow(/not been reached/)
    const same = s.fork(5)
    expect(same.t).toBe(5)
    same.advance()
    expect(same.state).toBe(s.state)
    expect(metricSeries(same.run(), 'count').steps[0]).toBe(5)
    const slower = s.fork(5, { config: { by: 1 } })
    slower.advance()
    expect(slower.state).toBe(10 + 15)
    expect(slower.stateAt(5)).toBe(10)
  })

  it('branches a keyed session on a new seed, over what the session built', () => {
    // The offset stands for what `make` builds from its key (data, an environment): a fork keeps it.
    const walk = defineMethod({
      name: 'walk',
      config: dict({}),
      make: (_config, built): Algorithm<number> => {
        const offset = randomBits(built, 1)[0] as number
        return {
          name: 'walk',
          config: {},
          init: () => 0,
          step: (s, ctx) => {
            ctx.log('offset', offset)
            return s + ((randomBits(ctx.key, 1)[0] as number) % 1000)
          },
          serialise: (s) => s,
          deserialise: (j) => j as number,
        }
      },
      contract: { offset: scalar() },
      defaults: { offset: Log() },
    })
    const parent = session(walk, { key: foldIn(key(5), 1), steps: 40, mode: 'eager' })
    const ended = (options?: { readonly seed?: number }) => {
      const fork = parent.fork(20, options)
      fork.advance()
      return fork
    }
    const [own, two, nine] = [ended(), ended({ seed: 2 }), ended({ seed: 999 })]
    expect(own.state).toBe(parent.state)
    // A root that is no seed's has no seed, and key(0) is another root, so a fork on seed 0 branches.
    expect(parent.seed).toBeUndefined()
    expect(ended({ seed: 0 }).state).not.toBe(parent.state)
    expect(new Set([parent.state, two.state, nine.state]).size).toBe(3)
    expect(ended({ seed: 2 }).state).toBe(two.state)
    expect(two.stateAt(20)).toBe(parent.stateAt(20))
    const built = metricSeries(parent.run(), 'offset').values[0]
    for (const fork of [own, two, nine]) expect(metricSeries(fork.run(), 'offset').values[0]).toBe(built)
    // A fork of a branch continues the branch, not the first parent.
    const again = two.fork(30)
    again.advance()
    expect(again.state).toBe(two.state)
  })

  it('records the key of a keyed run, so a saved run seeks the state it had', () => {
    const walk = defineMethod({
      name: 'walk',
      config: dict({}),
      make: (): Algorithm<number> => ({
        name: 'walk',
        config: {},
        init: () => 0,
        step: (s, ctx) => s + ((randomBits(ctx.key, 1)[0] as number) % 1000),
        serialise: (s) => s,
        deserialise: (j) => j as number,
      }),
      contract: {},
    })
    const opened = (options: { readonly key?: Key; readonly seed?: number }) => {
      const live = session(walk, { ...options, mode: 'eager', steps: 40, checkpointEvery: 10 })
      const saved = parseRun(exportRun(live.run()))
      return { live, saved, run: saved.events[0] as RunEvent }
    }
    const keyed = opened({ key: foldIn(key(7), 3) })
    expect(keyed.run.seed).toBeNull()
    expect(keyed.run.key).toEqual(foldIn(key(7), 3).words)
    // A key that is a seed's says that seed, and it wins over the seed given.
    for (const [options, seed] of [
      [{}, 0],
      [{ seed: 4 }, 4],
      [{ key: key(9) }, 9],
      [{ key: key(9), seed: 4 }, 9],
    ] as const) {
      const { live, run } = opened(options)
      expect([live.seed, run.seed, run.key]).toEqual([seed, seed, undefined])
      expect(session(walk, { seed, mode: 'eager', steps: 40 }).state).toBe(live.state)
    }
    for (const { live, saved } of [keyed, opened({}), opened({ seed: 4 }), opened({ key: key(9) })]) {
      expect(seek(walk.make({}, key(0)), saved, 25)).toBe(live.stateAt(25))
      // A fork's tape seeks too, on the key it goes on with.
      const fork = live.fork(20)
      fork.advance()
      expect(seek(walk.make({}, key(0)), parseRun(exportRun(fork.run())), 33)).toBe(live.stateAt(33))
    }
  })

  it('seeks from its own checkpoints, not those of the runs inside its steps', () => {
    const inner: Algorithm<number> = {
      name: 'inner',
      config: {},
      init: () => 100,
      step: (s) => s + 1,
      serialise: (s) => s,
      deserialise: (j) => j as number,
    }
    const outer = defineMethod({
      name: 'outer',
      config: dict({}),
      make: (): Algorithm<number> => ({
        name: 'outer',
        config: {},
        init: () => 0,
        step: (s, ctx) => {
          subRun(ctx, inner, { maxSteps: 3 })
          return s + 1
        },
        serialise: (s) => s,
        deserialise: (j) => j as number,
      }),
      contract: {},
    })
    const live = session(outer, { steps: 3, mode: 'eager' })
    expect([0, 1, 2, 3].map(live.stateAt)).toEqual([0, 1, 2, 3])
    const saved = parseRun(exportRun(live.run()))
    expect(saved.events.filter((e) => e.type === 'checkpoint' && e.state === 101)).not.toEqual([])
    expect([0, 1, 2, 3].map((t) => seek(outer.make({}, key(0)), saved, t))).toEqual([0, 1, 2, 3])
  })

  it('keeps what runs inside its steps record when asked, apart from its own paths', () => {
    const inner: Algorithm<number> = {
      name: 'inner',
      config: {},
      schema: channels({ metrics: { loss: { description: 'loss' }, gap: { description: 'gap' } }, tensors: {} }),
      init: () => 100,
      step: (s) => s + 1,
      observe: (s) => ({ metrics: { loss: s, gap: s }, tensors: {} }),
    }
    const outer = defineMethod({
      name: 'outer',
      config: dict({}),
      make: (): Algorithm<number> => ({
        name: 'outer',
        config: {},
        init: () => 0,
        step: (s, ctx) => {
          subRun(ctx, inner, { maxSteps: 2 })
          ctx.log('loss', s)
          return s + 1
        },
      }),
      contract: { loss: scalar() },
    })
    const run = (options: Pick<SessionOptions<number, Record<string, never>>, 'inner' | 'logs' | 'past'>): Run =>
      session(outer, { steps: 2, mode: 'eager', logs: { loss: Log() }, ...options }).run()
    const shared = run({})
    expect(shared.events.filter((e) => e.type === 'metric' && e.name === 'gap')).toEqual([])
    const kept = run({ inner: policies.debug })
    expect(metricSeries(kept, 'loss')).toEqual({ steps: [0, 1], values: [0, 1] })
    expect(metricSeries(kept, 'gap', 'outer:0/inner#2').values).toEqual([100, 101, 102])
    expect(metricSeries(kept, 'loss', 'outer:0/inner#2').values).toEqual([100, 101, 102])
    expect(metricSeries(run({ inner: policies.debug, logs: 'off', past: false }), 'gap').values).toHaveLength(6)
    const silent = run({ inner: 'off' })
    expect(silent.events.filter((e) => e.type === 'run')).toHaveLength(1)
    expect(metricSeries(silent, 'loss').values).toEqual([0, 1])
  })

  it('records a path written by its own name though the contract renames a channel to it', () => {
    const method = defineMethod({
      name: 'renamed',
      config: dict({}),
      make: (): Algorithm<number> => ({
        name: 'renamed',
        config: {},
        init: () => 0,
        step: (s, ctx) => {
          ctx.log('solver/size', s)
          return s + 1
        },
      }),
      contract: { 'solver/size': scalar({ from: 'size' }) },
    })
    const s = session(method, { steps: 3, mode: 'eager', logs: 'all' })
    expect(metricSeries(s.run(), 'solver/size').values).toEqual([0, 1, 2])
  })

  it('keeps a window of a path: the latest events stay, checkpoints and seeking are untouched, defaults may keep', () => {
    const logs = { count: Log({ keep: 3 }), doubled: Log({ keep: 'last' }), square: Log() }
    const eager = session(counter, { mode: 'eager', steps: 10, checkpointEvery: 3, logs })
    expect(metricSeries(eager.run(), 'count').steps).toEqual([7, 8, 9])
    expect(metricSeries(eager.run(), 'doubled')).toEqual({ steps: [10], values: [20] })
    expect(metricSeries(eager.run(), 'square').steps.length).toBe(11)
    expect(eager.run().events.flatMap((e) => (e.type === 'checkpoint' ? [e.step] : []))).toEqual([0, 3, 6, 9])
    expect(eager.stateAt(5)).toBe(5)
    const live = session(counter, { mode: 'live', steps: 10, checkpointEvery: 3, logs })
    live.advance({ steps: 4 })
    expect(metricSeries(live.run(), 'count').steps).toEqual([1, 2, 3])
    live.advance()
    expect(live.run()).toEqual(eager.run())
    const last = defineMethod({ ...counter, defaults: { count: Log({ keep: 'last' }) } })
    expect(metricSeries(session(last, { mode: 'eager', steps: 5 }).run(), 'count')).toEqual({ steps: [4], values: [4] })
  })

  it('runs named hooks and stops the run when asked', () => {
    const s = session(counter, { mode: 'eager', steps: 50, logs: { 'tick/end': On('stopAt', { at: 9 }) } })
    expect(s.status).toBe('stopped')
    expect(s.state).toBe(9)
    const inline = session(counter, { mode: 'live', steps: 50, logs: { 'tick/end': On((h) => h.stop('now')) } })
    inline.advance()
    expect(inline.state).toBe(3)
  })

  it('eager to a point, then live', () => {
    const s = session(counter, { mode: { eager: ['tick/end', 2] }, steps: 100 })
    expect(s.stepsOf('tick/end').length).toBeGreaterThanOrEqual(2)
    expect(s.status).toBeUndefined()
    s.advance()
    expect(s.status).toBe('converged')
    const steps = session(counter, { mode: { eager: 4 }, steps: 100 })
    expect(steps.t).toBe(4)
  })

  it('rejects bad methods and configurations', () => {
    expect(() => defineMethod({ ...counter, contract: { 'a//b': scalar() } })).toThrow(/malformed/)
    expect(() => defineMethod({ ...counter, defaults: { nope: Log() } })).toThrow(/no path/)
    expect(() => session(counter, { config: { by: 99 } })).toThrow(/outside/)
    expect(() => session(counter, { logs: { nope: Log() } })).toThrow(/no path/)
  })
})

describe('a contract that is a function of the configuration and key', () => {
  /** Counts how many times the contract and `make` are asked, and with which keys. */
  const asked = { contract: [] as string[], make: [] as string[] }
  const tagged = (paths: Record<string, ReturnType<typeof scalar>>, defaults?: Subscription<string>) =>
    defineMethod<number, { readonly by: number }, string>({
      name: 'tagged',
      config: dict({ by: int(1, 5, { default: 1 }) }),
      make: (c, key) => {
        asked.make.push(key.words.join(','))
        return {
          name: 'tagged',
          config: { by: c.by },
          init: () => 0,
          step: (s: number, ctx) => {
            ctx.log('count', s)
            return s + c.by
          },
          done: (s) => (s >= 6 ? 'converged' : undefined),
          serialise: (s) => s,
          deserialise: (j) => j as number,
        }
      },
      contract: (_c, key) => {
        asked.contract.push(key.words.join(','))
        return paths
      },
      ...(defaults === undefined ? {} : { defaults }),
    })

  it('is read once for a session, with the key the session builds with, and not at its definition', () => {
    asked.contract.length = 0
    asked.make.length = 0
    const m = tagged({ count: scalar() }, { count: Log() })
    expect(asked.contract).toEqual([])
    const s = session(m, { mode: 'eager', steps: 10, seed: 3 })
    expect(metricSeries(s.run(), 'count').values).toEqual([0, 1, 2, 3, 4, 5])
    expect(asked.contract).toHaveLength(1)
    expect(asked.make).toEqual(asked.contract)
  })

  it('is checked when its first session reads it, like a contract that is a value is checked when defined', () => {
    const malformed = tagged({ 'a//b': scalar() })
    expect(() => session(malformed, { mode: 'eager', steps: 2 })).toThrow(/malformed/)
    const missing = tagged({ count: scalar() }, { nope: Log() })
    expect(() => session(missing, { mode: 'eager', steps: 2 })).toThrow(/no path/)
    // A method that passed its first check is not checked again by the sessions that follow (forks included).
    const fine = tagged({ count: scalar() }, { count: Log() })
    const s = session(fine, { mode: 'live', steps: 10 })
    s.advance({ steps: 2 })
    expect(metricSeries(s.fork(1).run(), 'count').values).toEqual([])
  })

  it('takes defaults that are a function of the contract it is given', () => {
    const wants: string[][] = []
    const m = defineMethod<number, { readonly by: number }, string>({
      name: 'by-contract',
      config: dict({ by: int(1, 5, { default: 1 }) }),
      make: (c) => ({
        name: 'by',
        config: {},
        init: () => 0,
        step: (s: number, ctx) => {
          ctx.log('count', s)
          if (ctx.wants('extra')) ctx.log('extra', 10 * s)
          return s + c.by
        },
        done: (s) => (s >= 6 ? 'converged' : undefined),
      }),
      contract: (c) => (c.by === 1 ? { count: scalar(), extra: scalar() } : { count: scalar() }),
      defaults: (contract) => {
        wants.push(Object.keys(contract))
        return Object.fromEntries(Object.keys(contract).map((path) => [path, Log()]))
      },
    })
    const one = session(m, { mode: 'eager', steps: 10, config: { by: 1 } })
    expect(metricSeries(one.run(), 'extra').values).toEqual([0, 10, 20, 30, 40, 50])
    const two = session(m, { mode: 'eager', steps: 10, config: { by: 2 } })
    expect(metricSeries(two.run(), 'count').values).toEqual([0, 2, 4])
    expect(metricSeries(two.run(), 'extra').values).toEqual([])
    expect(wants.every((paths) => paths.includes('count'))).toBe(true)
  })
})

describe('a state mutated in place', () => {
  interface Frontier {
    readonly open: number[]
  }
  const search = defineMethod<Frontier, Record<string, never>>({
    name: 'search',
    config: dict({}),
    make: () => ({
      name: 'search',
      config: {},
      init: () => ({ open: [] }),
      step: (s, ctx) => {
        s.open.push(ctx.t)
        return s
      },
      serialise: (s) => ({ open: [...s.open] }),
      deserialise: (j) => ({ open: [...(j as { open: number[] }).open] }),
    }),
    contract: {},
    defaults: {},
  })

  it('has `state` as the live object, and `stateAt` exact through checkpoints', () => {
    const s = session(search, { mode: 'eager', steps: 6 })
    const before = s.state
    expect(before.open).toEqual([0, 1, 2, 3, 4, 5])
    expect(s.stateAt(2).open).toEqual([0, 1])
    expect(s.stateAt(4).open).toEqual([0, 1, 2, 3])
    expect(s.state).toBe(before)
  })

  it('stop ends the run where it stands, as stopped, with the tape whole; a run that has ended is left alone', () => {
    const s = session(counter, { mode: 'live', steps: 100 })
    s.advance({ steps: 5 })
    s.stop?.()
    expect(s.status).toBe('stopped')
    expect(s.t).toBe(5)
    expect(s.advance({ steps: 5 }).t).toBe(5)
    expect(s.stateAt(3)).toBe(3)
    const done = session(counter, { mode: 'eager', steps: 4 })
    done.stop?.()
    expect(done.status).toBe('completed')
  })
})

/** A random walk that logs the draw it took and observes where it is. */
const walk = defineMethod<{ readonly x: number }, Record<string, never>>({
  name: 'walk',
  config: dict({}),
  make: () => ({
    name: 'walk',
    config: {},
    init: () => ({ x: 0 }),
    step: (s, ctx) => {
      const draw = (randomBits(ctx.key, 1)[0] as number) / 2 ** 32
      ctx.log('draw', draw)
      return { x: s.x + draw }
    },
    observe: (s) => ({ metrics: { x: s.x } }),
    serialise: (s) => ({ x: s.x }),
    deserialise: (j) => j as { x: number },
  }),
  contract: { x: scalar(), draw: scalar() },
  defaults: { x: Log({ every: 20 }) },
})

describe('zoom', () => {
  it('records a window in full, reaches the states the run had and leaves its tape alone', () => {
    const s = session(walk, { mode: 'eager', steps: 60, seed: 5 })
    const before = s.run().events.length
    expect(metricSeries(s.run(), 'draw').values).toEqual([])
    const close = zoom(s, 23, 31)
    expect(close.t).toBe(31)
    expect(close.state).toEqual(s.stateAt(31))
    expect(metricSeries(close.run(), 'x').steps).toEqual([23, 24, 25, 26, 27, 28, 29, 30, 31])
    expect(metricSeries(close.run(), 'draw').steps).toEqual([23, 24, 25, 26, 27, 28, 29, 30])
    expect(metricSeries(close.run(), 'x').values.at(-1)).toBe(s.stateAt(31).x)
    expect(s.run().events.length).toBe(before)
  })

  it('runs to the end of the run by default and ends as it did', () => {
    const s = session(walk, { mode: 'eager', steps: 60, seed: 5 })
    const close = zoom(s, 50)
    expect([close.t, close.status, close.state]).toEqual([60, 'completed', s.state])
    const replayed = session(walk, { mode: 'eager', steps: 60, seed: 5, past: false })
    expect(zoom(replayed, 0, 60).state).toEqual(s.state)
  })

  it('takes the paths asked for, and refuses a window the run has not covered', () => {
    const s = session(walk, { mode: 'live', steps: 60 })
    expect(() => zoom(s, 0)).toThrow(/not within the 0 steps run/)
    s.advance({ steps: 10 })
    expect(() => zoom(s, 4, 4)).toThrow(/not within/)
    expect(() => zoom(s, 4, 11)).toThrow(/not within/)
    expect(() => zoom(s, -1, 3)).toThrow(/not within/)
    const only = zoom(s, 2, 5, { logs: { draw: Log() } })
    expect(metricSeries(only.run(), 'draw').steps).toEqual([2, 3, 4])
    expect(metricSeries(only.run(), 'x').values).toEqual([])
  })

  it('keeps what the runs inside its steps record', () => {
    const inner: Algorithm<number> = {
      name: 'inner',
      config: {},
      init: () => 0,
      step: (s) => s + 1,
      observe: (s) => ({ metrics: { gap: s } }),
      done: (s) => (s >= 2 ? 'converged' : undefined),
    }
    const outer = defineMethod<number, Record<string, never>>({
      name: 'outer',
      config: dict({}),
      make: () => ({
        name: 'outer',
        config: {},
        init: () => 0,
        step: (s, ctx) => {
          subRun(ctx, inner, { maxSteps: 5 })
          return s + 1
        },
        serialise: (s) => s,
        deserialise: (j) => j as number,
      }),
      contract: {},
    })
    const s = session(outer, { mode: 'eager', steps: 4 })
    const close = zoom(s, 1, 3)
    expect(close.run().events.filter((e) => e.type === 'run')).toHaveLength(3)
    expect(
      zoom(s, 1, 3, { inner: 'off' })
        .run()
        .events.filter((e) => e.type === 'run'),
    ).toHaveLength(1)
  })
})

describe('a fork with an edited state', () => {
  const run = () => session(walk, { mode: 'eager', steps: 30, seed: 5, logs: 'all' })

  it('reproduces the run when the edit changes nothing', () => {
    const s = run()
    const same = s.fork(12, { edit: (state) => state })
    same.advance()
    expect(same.state).toEqual(s.state)
    expect(firstDifference(s.run(), same.run())).toBeUndefined()
  })

  it('goes on from the edited state, on the same draws, and says so on the tape', () => {
    const s = run()
    const moved = s.fork(12, { edit: (state) => ({ x: state.x + 100 }) })
    expect(metricSeries(moved.run(), 'x')).toEqual({ steps: [12], values: [s.stateAt(12).x + 100] })
    moved.advance()
    expect(moved.state.x).toBeCloseTo(s.state.x + 100, 9)
    expect(metricSeries(moved.run(), 'draw').values).toEqual(metricSeries(s.run(), 'draw').values.slice(12))
    expect(firstDifference(s.run(), moved.run())).toMatchObject({ step: 12, path: 'x' })
    expect(moved.stateAt(20).x).toBeCloseTo(s.stateAt(20).x + 100, 9)
    const saved = parseRun(exportRun(moved.run())).events[0] as RunEvent
    expect(saved.edited).toBe(true)
    // A fork of an edited fork descends from the edit; a fork of the run does not.
    expect((moved.fork(20).run().events[0] as RunEvent).edited).toBe(true)
    expect((s.fork(20).run().events[0] as RunEvent).edited).toBeUndefined()
  })

  it('hands the edit a copy: changing it in place leaves the session as it was', () => {
    const search = defineMethod<{ readonly open: number[] }, Record<string, never>>({
      name: 'search',
      config: dict({}),
      make: () => ({
        name: 'search',
        config: {},
        init: () => ({ open: [] }),
        step: (s, ctx) => {
          s.open.push(ctx.t)
          return s
        },
        serialise: (s) => s,
        deserialise: (j) => j as { open: number[] },
      }),
      contract: {},
    })
    const s = session(search, { mode: 'eager', steps: 4 })
    const cleared = s.fork(4, {
      edit: (state) => {
        state.open.length = 0
        return state
      },
    })
    expect([cleared.state.open, s.state.open]).toEqual([[], [0, 1, 2, 3]])
  })
})

describe('a fork where the session stands', () => {
  /** Pushes the step onto a list it keeps in its state, in place, as the contract allows. */
  const pushing = defineMethod<{ readonly seen: number[] }, Record<string, never>>({
    name: 'pushing',
    config: dict({}),
    make: () => ({
      name: 'pushing',
      config: {},
      init: () => ({ seen: [] }),
      step: (s, ctx) => {
        s.seen.push(ctx.t)
        return s
      },
      serialise: (s) => s,
      deserialise: (j) => j as { seen: number[] },
    }),
    contract: {},
  })

  it('leaves the parent as it was when the algorithm changes its state in place', () => {
    const parent = session(pushing, { mode: 'live', steps: 10 })
    parent.advance({ steps: 4 })
    const fork = parent.fork(4, { seed: 9 })
    fork.advance()
    expect(parent.state.seen).toEqual([0, 1, 2, 3])
    parent.advance()
    expect(parent.state.seen).toHaveLength(10)
    expect(fork.state.seen).toHaveLength(10)
    expect(fork.state).not.toBe(parent.state)
  })
})

describe('a saved run that describes itself', () => {
  const data = {
    x: [
      [1, 2],
      [3, 4],
      [5, 6],
    ],
    y: [0, 1, 0],
    featureNames: ['width', 'height'],
    targetNames: ['tall'],
  }

  it('keeps its key, settings, data shape and column names through a save', () => {
    const s = session({ ...counter, data: dataCard(data) }, { mode: 'eager', steps: 4, config: { by: 2 }, key: key(9) })
    const opened = parseRun(exportRun(s.run())).events[0] as RunEvent
    expect(opened.seed).toBe(9)
    expect(opened.config).toEqual({ by: 2 })
    expect(opened.data).toEqual({ shape: { x: [3, 2], y: [3] }, columns: ['width', 'height'], targets: ['tall'] })
    expect((s.fork(2).run().events[0] as RunEvent).data).toEqual(opened.data)
    const derivedKey: Key = foldIn(key(9), 1)
    const keyed = session(counter, { mode: 'eager', steps: 2, key: derivedKey, data: { shape: { x: [1] } } })
    const saved = parseRun(exportRun(keyed.run())).events[0] as RunEvent
    expect([saved.seed, saved.key, saved.data]).toEqual([null, [...derivedKey.words], { shape: { x: [1] } }])
  })

  it('says nothing of data it was not told of', () => {
    const s = session(counter, { mode: 'eager', steps: 2 })
    expect((s.run().events[0] as RunEvent).data).toBeUndefined()
  })

  it('gives the length of what is not numbers in a box', () => {
    expect(dataCard({ x: ['a', 'b'] }).shape).toEqual({ x: [2] })
    expect(dataCard({ x: [[1], [1, 2], [3]] }).shape).toEqual({ x: [3] })
  })
})

describe('the seed a session draws from', () => {
  const idOf = (s: { run(): Run }): string => (s.run().events.find((e) => e.type === 'run') as RunEvent).runId

  it('ends the run id, whichever way the session was asked for it', () => {
    const open = (options: Partial<SessionOptions<number, { readonly by: number }>>) =>
      session(counter, { mode: 'eager', steps: 6, ...options })
    expect(idOf(open({ seed: 3 }))).toBe('counter:3')
    expect(idOf(open({ key: key(5) }))).toBe('counter:5')
    expect(idOf(open({ seed: 3, key: key(5) }))).toBe('counter:5')
    expect(open({ key: key(5) }).seed).toBe(5)
    // A key that is no seed's has no seed, whatever seed was asked for: the run id names the key's words (F9).
    const derivedKey = open({ seed: 2, key: foldIn(key(9), 1) })
    const words = foldIn(key(9), 1)
      .words.map((w) => w.toString(16).padStart(8, '0'))
      .join('')
    expect([derivedKey.seed, idOf(derivedKey)]).toEqual([undefined, `counter:k${words}`])
  })

  it('is the one a fork names, with its start step', () => {
    const s = session(counter, { mode: 'eager', steps: 6, key: key(5) })
    expect(idOf(s)).toBe('counter:5')
    expect(idOf(s.fork(2))).toBe('counter:5@2')
    expect(idOf(s.fork(2, { seed: 8 }))).toBe('counter:8@2')
    expect(idOf(s.fork(2, { seed: 5 }))).toBe('counter:5@2')
  })

  it('is branched from by a fork seed unless key(seed) is the root of the session itself', () => {
    const own = session(walk, { mode: 'eager', steps: 30, seed: 4, logs: 'all' })
    const same = own.fork(10, { seed: 4 })
    same.advance()
    expect(same.state).toEqual(own.state)

    // A session on a key of its own has no seed, and key(0) is not its root.
    const derived = session(walk, { mode: 'eager', steps: 30, key: foldIn(key(7), 5), logs: 'all' })
    expect(derived.seed).toBeUndefined()
    const continued = derived.fork(10)
    continued.advance()
    expect(continued.state).toEqual(derived.state)
    const branched = derived.fork(10, { seed: 0 })
    branched.advance()
    expect(branched.state).not.toEqual(derived.state)
    const fresh = session(walk, { mode: 'eager', steps: 30, seed: 0, logs: 'all' })
    expect(metricSeries(branched.run(), 'draw').values).toEqual(metricSeries(fresh.run(), 'draw').values.slice(10))
  })
})

describe('configuration names', () => {
  it('a session refuses a name outside the space, naming the nearest one', () => {
    expect(() => session(counter, { config: { bye: 2 } as never })).toThrow(
      "counter: unknown option 'bye' (did you mean 'by'?)",
    )
    expect(() => session(counter, { mode: 'eager', steps: 3 }).fork(1, { config: { bye: 2 } as never })).toThrow(
      "unknown option 'bye'",
    )
    expect(session(counter, { mode: 'eager', steps: 3, config: { by: 2 } }).state).toBe(6)
  })

  it('a method that reads names of its own opts out with freeConfig', () => {
    const free = defineMethod<number, Record<string, number>>({
      name: 'free',
      config: dict({}),
      freeConfig: true,
      make: (c) => ({
        name: 'free',
        config: {},
        init: () => c['start'] ?? 0,
        step: (s) => s + 1,
      }),
      contract: {},
    })
    expect(session(free, { mode: 'eager', steps: 2, config: { start: 5 } }).state).toBe(7)
  })
})
