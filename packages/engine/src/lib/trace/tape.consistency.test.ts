// The tape is a log with an index: a view in place of a copy, checkpoints captured and encoded on first read. Whatever the tape does, the
// readers must answer as a plain scan of the same events would (a hand-made run has no index), a view read later is the tape as it stood at
// the call, every state a seek or a session returns is the state a straight run to that step reaches (the checkpoints and the replay
// change nothing, even for a state changed in place), and a window keeps exactly the latest events of its path.
import { describe, expect, it } from 'vitest'
import { initialCentres, lloydAlgorithm } from '../cluster/kmeans.ts'
import { generate } from '../data/index.ts'
import { blobs } from '../datasets/index.ts'
import { gaussianMixture } from '../mixture/index.ts'
import { key } from '../random/index.ts'
import { dict } from '../space/index.ts'
import { tensor } from '../tensor/index.ts'
import { type Algorithm, runAlgorithm } from './algorithm.ts'
import { checkpointEvery, seek } from './checkpoint.ts'
import { derived, event, frame, Log, message, scalar, tensor as tensorPath } from './contract.ts'
import type { Run } from './events.ts'
import { subRun } from './nesting.ts'
import { policies } from './policy.ts'
import { episodes, frames, messages, metricSeries, runTree, subSteps, summary, tensorSeries } from './query.ts'
import { exportRun, mergeRuns, parseRun } from './replay.ts'
import { encodeState, stateFromJson, stateToJson } from './serialise.ts'
import { defineMethod, session } from './session.ts'
import { recorder } from './tracer.ts'

const h = (x: unknown): string => JSON.stringify(x)
const state = (s: unknown): string => h(stateToJson(s))

/** The answer of every reader of `query.ts` over a run, one hash each. */
function readings(run: Run): Record<string, string> {
  const metrics = new Set<string>()
  const tensors = new Set<string>()
  const kinds = new Set<string>()
  const ids = new Set<string>()
  for (const e of run.events) {
    ids.add(e.runId)
    if (e.type === 'metric') metrics.add(e.name)
    if (e.type === 'tensor') tensors.add(e.name)
    if (e.type === 'message') kinds.add(e.kind)
  }
  const m = [...metrics].sort()
  const t = [...tensors].sort()
  const k = [...kinds].sort()
  const r = [...ids].sort()
  return {
    metrics: h(m.map((n) => [n, metricSeries(run, n)])),
    metricsByRun: h(r.flatMap((id) => m.map((n) => [id, n, metricSeries(run, n, id)]))),
    tensors: h(t.map((n) => [n, tensorSeries(run, n)])),
    tensorsByRun: h(r.flatMap((id) => t.map((n) => [id, n, tensorSeries(run, n, id)]))),
    messages: h(messages(run)),
    messagesByKind: h(k.map((n) => [n, messages(run, n)])),
    subSteps: h([
      subSteps(run),
      subSteps(run, { step: 0 }),
      subSteps(run, { step: 3 }),
      subSteps(run, { step: 99999 }),
      subSteps(run, { kind: 'note' }),
      subSteps(run, { kind: k, step: 2 }),
      ...r.map((id) => subSteps(run, { runId: id })),
      ...r.map((id) => subSteps(run, { runId: id, step: 1, kind: k.slice(0, 1) })),
    ]),
    frames: h([frames(run), ...r.map((id) => frames(run, id))]),
    episodes: h([episodes(run), ...r.map((id) => episodes(run, id))]),
    runTree: h(runTree(run)),
    summary: h(summary(run)),
    all: h(exportRun(run)),
    parsed: h(exportRun(parseRun(exportRun(run)))),
    merged: h(exportRun(mergeRuns([run, run]))),
  }
}

interface Rich {
  readonly x: Float64Array
  readonly w: ReturnType<typeof tensor>
  readonly n: number
  readonly hist: readonly number[]
  readonly tag: { readonly neg: number; readonly big: number; readonly nan: number; readonly name: string }
}

const inner: Algorithm<number> = {
  name: 'inner',
  config: {},
  init: () => 0,
  step: (s) => s + 1,
  observe: (s) => ({ metrics: { inner: s }, messages: [{ kind: 'obs', payload: { s } }] }),
}

/** A state of a typed array, a tensor, a list and odd numbers, replaced at each step; every kind of event, children included. */
const rich: Algorithm<Rich> = {
  name: 'rich',
  config: { size: 5 },
  init: () => ({
    x: Float64Array.of(1, 2, 3, 4, 5),
    w: tensor([
      [1, 2],
      [3, 4],
    ]),
    n: 0,
    hist: [],
    tag: { neg: -0, big: Number.POSITIVE_INFINITY, nan: Number.NaN, name: 'rich' },
  }),
  step: (s, ctx) => {
    ctx.emit('note', { t: ctx.t, odd: ctx.t % 2 === 1 })
    if (ctx.t % 3 === 0) ctx.run.episode(ctx.t / 3, ctx.t, ctx.t + 1, ctx.t % 2 === 0)
    subRun(ctx, inner, { maxSteps: 2 })
    return {
      x: Float64Array.from(s.x, (v, i) => v * 0.5 + (ctx.t + 1) * (i + 1)),
      w: tensor([
        [ctx.t + 1, 2],
        [3, s.n],
      ]),
      n: s.n + 1,
      hist: [...s.hist, ctx.t],
      tag: s.tag,
    }
  },
  observe: (s, t) => ({
    metrics: { norm: s.x.reduce((a, v) => a + v * v, 0), n: s.n },
    tensors: { x: { role: 'state', value: s.x }, w: { role: 'param', value: s.w } },
    messages: [{ kind: 'obs', payload: { t, n: s.n } }],
    frame: { t, x: Array.from(s.x) },
  }),
  done: (s) => (s.n >= 12 ? 'converged' : undefined),
  serialise: (s) => stateToJson(s),
  deserialise: (j) => stateFromJson(j) as Rich,
}

const richMethod = defineMethod<Rich, Record<string, never>, string>({
  name: 'rich',
  config: dict({}),
  make: () => rich,
  contract: {
    norm: scalar(),
    n: scalar(),
    x: tensorPath({ role: 'state' }),
    w: tensorPath({ role: 'param' }),
    obs: message(),
    note: message(),
    scene: frame(),
    tick: event(),
    size: derived({ compute: (s: Rich) => s.x.length + s.n }),
  },
  defaults: { norm: Log() },
})

/** Counts up by 2, logging the count, firing `tick/end` every third step, with a native `twice` metric. */
const counter = defineMethod<number, Record<string, never>, string>({
  name: 'counter',
  config: dict({}),
  make: () => ({
    name: 'count',
    config: {},
    init: () => 0,
    step: (s, ctx) => {
      ctx.log('count', s)
      if (ctx.wants('expensive')) ctx.log('expensive', -s)
      const next = s + 2
      if (next % 3 === 0 || next % 5 === 0) ctx.emit('tick/end', { at: next })
      return next
    },
    done: (s) => (s >= 400 ? 'converged' : undefined),
    observe: (s) => ({ metrics: { twice: 2 * s } }),
    serialise: (s) => s,
    deserialise: (j) => j as number,
  }),
  contract: {
    count: scalar(),
    expensive: scalar(),
    doubled: scalar({ from: 'twice' }),
    square: derived({ compute: (s: number) => s * s }),
    'tick/end': event({ context: { at: 'the count' } }),
  },
  defaults: { count: Log() },
})

/** The same events as a hand-made run, which has no index and is scanned by every reader. */
const plainOf = (run: Run): Run => ({ schema: 'omai.run/1', events: [...run.events] })

/** The state a straight run of the algorithm reaches after `t` steps. */
const straight = <S>(alg: Algorithm<S>, t: number, seed: number): S => runAlgorithm(alg, { maxSteps: t, seed }).state

describe('the readers answer as a scan of the same events', () => {
  it('a recorded run of every kind of event, with children: every reader, and the seeks', () => {
    const rec = recorder()
    const policy = { ...policies.debug, checkpointInterval: 3 }
    const r = runAlgorithm(rich, { maxSteps: 14, tracer: rec, policy, seed: 7 })
    expect([r.steps, r.status]).toEqual([12, 'converged'])
    const indexed = readings(rec.run())
    expect(indexed).toEqual(readings(plainOf(rec.run())))
    expect(indexed['all']).toBe(h(exportRun(plainOf(rec.run()))))
    for (let t = 0; t <= 12; t++)
      expect(state(seek(rich, rec.run(), t, { seed: 7 })), `seek ${t}`).toBe(state(straight(rich, t, 7)))
  })

  it('a session of every kind of path, eager and live, with a past', () => {
    const eager = session(richMethod, { mode: 'eager', steps: 12, logs: 'all', checkpointEvery: 3 })
    expect(readings(eager.run())).toEqual(readings(plainOf(eager.run())))
    for (let t = 0; t <= 12; t++) expect(state(eager.stateAt(t)), `stateAt ${t}`).toBe(state(straight(rich, t, 0)))
    // The derived path size is x.length + n, and n is the step.
    expect([eager.probe(4, 'size'), eager.probe(11, 'size')]).toEqual([9, 16])
    const live = session(richMethod, { mode: 'live', steps: 12, logs: 'all', checkpointEvery: 3 })
    let total = 0
    for (const n of [1, 2, 3, 1, 5]) {
      live.advance({ steps: n })
      total += n
      expect(live.t).toBe(total)
      expect(readings(live.run())).toEqual(readings(plainOf(live.run())))
      // The tape of a live session after n steps is the tape of an eager one asked for n.
      const reference = session(richMethod, { mode: 'eager', steps: total, logs: 'all', checkpointEvery: 3 })
      expect(readings(live.run())['metrics']).toEqual(readings(reference.run())['metrics'])
      expect(state(live.state)).toBe(state(reference.state))
    }
    const forked = eager.fork(5)
    forked.advance()
    expect(forked.t).toBe(12)
    expect(state(forked.state)).toBe(state(eager.state))
    const some = session(richMethod, { mode: 'eager', steps: 12, checkpointEvery: 4 })
    expect(readings(some.run())).toEqual(readings(plainOf(some.run())))
    expect(state(some.stateAt(7))).toBe(state(straight(rich, 7, 0)))
    const off = session(richMethod, { mode: 'eager', steps: 12, logs: 'off', checkpointEvery: 5 })
    expect(state(off.stateAt(8))).toBe(state(straight(rich, 8, 0)))
  })
})

describe('a view read later is the tape as it stood at the call', () => {
  it('the early and middle views keep what they held, and every state is the count', () => {
    const s = session(counter, { mode: 'live', steps: 60, logs: 'all', checkpointEvery: 5 })
    s.advance({ steps: 7 })
    const early = s.run()
    const earlyReadings = readings(early)
    const earlySeries = metricSeries(early, 'count')
    s.advance({ steps: 11 })
    const middle = s.run()
    const middleReadings = readings(middle)
    s.advance()
    expect(readings(early)).toEqual(earlyReadings)
    expect(metricSeries(early, 'count')).toEqual(earlySeries)
    expect(readings(middle)).toEqual(middleReadings)
    expect(readings(s.run())).toEqual(readings(plainOf(s.run())))
    // The count goes up by two: step t holds 2t, whatever was recorded or forgotten.
    for (let t = 0; t <= 30; t++) expect(s.stateAt(t)).toBe(2 * t)
    expect([seek(s.algorithm, early, 6, { seed: 0 }), seek(s.algorithm, middle, 17, { seed: 0 })]).toEqual([12, 34])
    for (const t of [3, 12, 20]) {
      const f = s.fork(t)
      f.advance({ steps: 4 })
      expect([f.t, f.state]).toEqual([t + 4, 2 * (t + 4)])
    }
  })
})

describe('windows keep the latest events of their path', () => {
  it('after every slice a windowed read is the tail of the full read, and the states are untouched', () => {
    const logs = {
      count: Log({ keep: 3 }),
      doubled: Log({ keep: 'last' }),
      square: Log({ keep: 40 }),
      'tick/end': Log({ keep: 5 }),
      expensive: Log(),
    }
    const windowed = session(counter, { mode: 'live', steps: 400, logs, checkpointEvery: 7 })
    const full = session(counter, { mode: 'live', steps: 400, logs: 'all', checkpointEvery: 7 })
    let total = 0
    for (const n of [1, 4, 9, 16, 33, 50, 80]) {
      windowed.advance({ steps: n })
      full.advance({ steps: n })
      total += n
      for (const [name, keep] of [
        ['count', 3],
        ['doubled', 1],
        ['square', 40],
      ] as const) {
        const a = metricSeries(windowed.run(), name)
        const b = metricSeries(full.run(), name)
        expect(a.steps, `${name} after ${total}`).toEqual(b.steps.slice(-keep))
        expect(a.values).toEqual(b.values.slice(-keep))
      }
      const ticks = messages(windowed.run(), 'tick/end')
      expect(ticks).toEqual(messages(full.run(), 'tick/end').slice(-5))
      expect(readings(windowed.run())).toEqual(readings(plainOf(windowed.run())))
    }
    for (let i = 0; i < 12; i++) expect(windowed.stateAt(i * 17)).toBe(2 * i * 17)
    windowed.advance()
    expect([windowed.t, windowed.status]).toEqual([200, 'converged'])
    expect(readings(windowed.run())).toEqual(readings(plainOf(windowed.run())))
    const some = session(richMethod, {
      mode: 'live',
      steps: 12,
      checkpointEvery: 2,
      logs: {
        norm: Log({ keep: 4 }),
        x: Log({ keep: 2, detail: 'full' }),
        obs: Log({ keep: 3 }),
        note: Log(),
        scene: Log({ keep: 'last' }),
      },
    })
    for (const n of [2, 3, 7]) {
      some.advance({ steps: n })
      expect(readings(some.run())).toEqual(readings(plainOf(some.run())))
    }
    expect(metricSeries(some.run(), 'norm').steps.length).toBeLessThanOrEqual(4)
  })

  it('without a past, and with nothing kept', () => {
    const bare = session(counter, { mode: 'eager', steps: 40, logs: 'all', past: false })
    expect(readings(bare.run())).toEqual(readings(plainOf(bare.run())))
    expect([bare.stateAt(0), bare.stateAt(5), bare.stateAt(19), bare.probe(7, 'square')]).toEqual([0, 10, 38, 196])
    const forked = bare.fork(5)
    forked.advance({ steps: 3 })
    expect([forked.t, forked.stateAt(6)]).toEqual([8, 12])
    const none = session(counter, { mode: 'eager', steps: 10, logs: 'off', past: false })
    expect(none.stateAt(3)).toBe(6)
  })
})

describe('states outside the generic copy, and states changed in place', () => {
  it('a state of Maps replays to the state of a straight run', () => {
    const mapped: Algorithm<{ readonly seen: Map<number, number>; readonly n: number }> = {
      name: 'mapped',
      config: {},
      init: () => ({ seen: new Map(), n: 0 }),
      step: (s, ctx) => ({ seen: new Map(s.seen).set(ctx.t, ctx.t * ctx.t), n: s.n + 1 }),
      observe: (s) => ({ metrics: { size: s.seen.size } }),
      serialise: (s) => ({ seen: [...s.seen], n: s.n }),
      deserialise: (j) => {
        const o = j as { seen: [number, number][]; n: number }
        return { seen: new Map(o.seen), n: o.n }
      },
    }
    const rec = recorder()
    runAlgorithm(mapped, { maxSteps: 9, tracer: rec, policy: checkpointEvery(2), seed: 1 })
    for (let t = 0; t <= 9; t++) {
      const got = encodeState(mapped, seek(mapped, rec.run(), t, { seed: 1 }))
      expect(h(got), `seek ${t}`).toBe(h(encodeState(mapped, straight(mapped, t, 1))))
    }
    // The state at step t holds the squares of the steps before it.
    expect(h(encodeState(mapped, seek(mapped, rec.run(), 4, { seed: 1 })))).toBe(
      h({
        seen: [
          [0, 0],
          [1, 1],
          [2, 4],
          [3, 9],
        ],
        n: 4,
      }),
    )
  })

  it('a state changed in place is not changed in the checkpoints: every seek is the straight run', () => {
    interface Frontier {
      readonly open: number[]
      readonly xs: Float64Array
    }
    const search: Algorithm<Frontier> = {
      name: 'search',
      config: {},
      init: () => ({ open: [], xs: new Float64Array(3) }),
      step: (s, ctx) => {
        s.open.push(ctx.t)
        s.xs[ctx.t % 3] = (s.xs[ctx.t % 3] ?? 0) + ctx.t
        return s
      },
      observe: (s) => ({ metrics: { open: s.open.length } }),
      serialise: (s) => ({ open: [...s.open], xs: Array.from(s.xs) }),
      deserialise: (j) => {
        const o = j as { open: number[]; xs: number[] }
        return { open: [...o.open], xs: Float64Array.from(o.xs) }
      },
    }
    const rec = recorder()
    runAlgorithm(search, { maxSteps: 9, tracer: rec, policy: checkpointEvery(2), seed: 1 })
    for (let t = 0; t <= 9; t++) {
      const got = h(encodeState(search, seek(search, rec.run(), t, { seed: 1 })))
      // After t steps: the open list is 0..t-1 and the sums of the steps in each residue class mod 3.
      const open = Array.from({ length: t }, (_, i) => i)
      const sums = [0, 1, 2].map((r) => open.filter((i) => i % 3 === r).reduce((a, b) => a + b, 0))
      expect(got, `seek ${t}`).toBe(h({ open, xs: sums }))
    }
  })
})

describe('library algorithms: k-means and a Gaussian mixture', () => {
  it('every seek of a k-means run is the state of a straight run to that step, and the readers match a scan', () => {
    const { data } = generate(blobs, { key: key(3), knobs: { n: 80, centers: 4, clusterStd: 1.6 } })
    const alg = lloydAlgorithm(data.x, initialCentres(data.x, 4, 'random', key(1)))
    const rec = recorder()
    const r = runAlgorithm(alg, { maxSteps: 30, tracer: rec, policy: checkpointEvery(2, policies.teaching), seed: 0 })
    expect(readings(rec.run())).toEqual(readings(plainOf(rec.run())))
    for (let t = 0; t <= Math.min(r.steps, 10); t++)
      expect(state(seek(alg, rec.run(), t, { seed: 0 })), `seek ${t}`).toBe(state(straight(alg, t, 0)))
  })

  it('the states of a mixture session are those of a fresh session advanced as far', () => {
    const { data } = generate(blobs, { key: key(3), knobs: { n: 80, centers: 4, clusterStd: 1.6 } })
    const make = () => gaussianMixture.with({ nComponents: 3 }).session(data, { key: key(2), logs: 'all' })
    const s = make()
    s.advance({ steps: 6 })
    expect(readings(s.run())).toEqual(readings(plainOf(s.run())))
    for (let t = 0; t <= s.t; t++) {
      const fresh = make()
      if (t > 0) fresh.advance({ steps: t })
      expect(state(s.stateAt(t)), `stateAt ${t}`).toBe(state(fresh.state))
    }
  })
})
