import { describe, expect, it } from 'vitest'
import { bitExact, hashOf } from '../../testing/pins.ts'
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
import { stateFromJson, stateToJson } from './serialise.ts'
import { defineMethod, session } from './session.ts'
import { recorder } from './tracer.ts'

// The recorder, the readers and the checkpoints pinned bit for bit, from the code before the tape became a log with an index
// (a view in place of a copy, checkpoints captured and encoded on first read): every tape export, every reader's answer and
// every state a seek returns are hashes of what the old code made.
const PINS: Record<string, string> = {
  'rich/result': 'feac2f5e1004ba4c',
  'rich/readings': '0e1d4c33e3df9777',
  'rich/events': '86500eb8541ffee6',
  'rich/seek': '1c5dd7574769ce3b',
  'rich-session/readings': 'c7d58556bb89ff68',
  'rich-session/stateAt': '1c5dd7574769ce3b',
  'rich-session/probe': 'df1884037ff2ddc5',
  'rich-session/slices': '9175b7db7c196da3',
  'rich-session/fork': 'd9321d370196dbd9',
  'rich-session/defaults': '4cab8a12e5ec3058',
  'rich-session/off': '1fc35f5d33cd5fd1',
  'counter/early': '7fb991563d96ee04',
  'counter/middle': 'd004b611c576b085',
  'counter/late': '5dc24faabb7360e8',
  'counter/stateAt': '0242fb34e61dfb64',
  'counter/seekEarly': '11e83077119361b3',
  'counter/forks': '6eedc54e431b813c',
  'window/slices': 'f297b4d7407b1e11',
  'window/stateAt': 'c6a666d1e42dbc25',
  'window/end': '71a57e292e8ef6b9',
  'window/events': 'f02e045b129161b9',
  'window/rich': '88ef758004d0ea58',
  'bare/readings': 'fff78b715a338ebf',
  'bare/stateAt': 'de18ac0ded559877',
  'bare/fork': '87727def91bff7cd',
  'bare/none': '9159d7769539a834',
  'mapped/events': '38290f9b445a6ef7',
  'mapped/seek': '456cbde426161128',
  'search/events': '0947f019cc645af9',
  'search/seek': '3ccc3c2e4dc0bcec',
  'kmeans/result': '34431a0d2ff1580d',
  'kmeans/readings': 'fb7379669541d948',
  'kmeans/seek': '8f7316322e437fba',
  'mixture/readings': '550ddb45676dca45',
  'mixture/stateAt': 'a6756db6f57a76b0',
}
const pin = (name: string, actual: unknown): void => {
  expect({ name, got: hashOf(JSON.stringify(actual)) }).toEqual({ name, got: PINS[name] })
}

const h = (x: unknown): string => hashOf(JSON.stringify(x))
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
    all: hashOf(exportRun(run)),
    parsed: hashOf(exportRun(parseRun(exportRun(run)))),
    merged: hashOf(exportRun(mergeRuns([run, run]))),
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

describe.skipIf(!bitExact)('the tape, its readers and its checkpoints, as the code before the index made them', () => {
  it('a recorded run of every kind of event, with children, and its seeks', () => {
    const rec = recorder()
    const policy = { ...policies.debug, checkpointInterval: 3 }
    const r = runAlgorithm(rich, { maxSteps: 14, tracer: rec, policy, seed: 7 })
    pin('rich/result', [r.steps, r.status, r.runId, state(r.state)])
    pin('rich/readings', readings(rec.run()))
    pin('rich/events', hashOf(JSON.stringify(rec.events)))
    pin(
      'rich/seek',
      Array.from({ length: 13 }, (_, t) => state(seek(rich, rec.run(), t, { seed: 7 }))),
    )
  })

  it('a session of every kind of path, eager and live, with a past', () => {
    const eager = session(richMethod, { mode: 'eager', steps: 12, logs: 'all', checkpointEvery: 3 })
    pin('rich-session/readings', readings(eager.run()))
    pin(
      'rich-session/stateAt',
      Array.from({ length: 13 }, (_, t) => state(eager.stateAt(t))),
    )
    pin('rich-session/probe', [eager.probe(4, 'size'), eager.probe(11, 'size')])
    const live = session(richMethod, { mode: 'live', steps: 12, logs: 'all', checkpointEvery: 3 })
    const slices: unknown[] = []
    for (const n of [1, 2, 3, 1, 5]) {
      live.advance({ steps: n })
      slices.push([live.t, readings(live.run())])
    }
    pin('rich-session/slices', slices)
    const forked = eager.fork(5)
    forked.advance()
    pin('rich-session/fork', [forked.t, readings(forked.run()), state(forked.state)])
    const some = session(richMethod, { mode: 'eager', steps: 12, checkpointEvery: 4 })
    pin('rich-session/defaults', [readings(some.run()), state(some.stateAt(7))])
    const off = session(richMethod, { mode: 'eager', steps: 12, logs: 'off', checkpointEvery: 5 })
    pin('rich-session/off', [readings(off.run()), state(off.stateAt(8))])
  })

  it('a view read later is the tape as it stood at the call', () => {
    const s = session(counter, { mode: 'live', steps: 60, logs: 'all', checkpointEvery: 5 })
    s.advance({ steps: 7 })
    const early = s.run()
    const earlySeries = metricSeries(early, 'count')
    s.advance({ steps: 11 })
    const middle = s.run()
    s.advance()
    pin('counter/early', [readings(early), earlySeries])
    pin('counter/middle', readings(middle))
    pin('counter/late', readings(s.run()))
    pin(
      'counter/stateAt',
      Array.from({ length: 31 }, (_, t) => s.stateAt(t)),
    )
    pin('counter/seekEarly', [seek(s.algorithm, early, 6, { seed: 0 }), seek(s.algorithm, middle, 17, { seed: 0 })])
    const forks = [3, 12, 20].map((t) => {
      const f = s.fork(t)
      f.advance({ steps: 4 })
      return [f.t, readings(f.run()), f.state]
    })
    pin('counter/forks', forks)
  })

  it('windows: the latest events stay, compaction happens, and every read after each slice is as before', () => {
    const logs = {
      count: Log({ keep: 3 }),
      doubled: Log({ keep: 'last' }),
      square: Log({ keep: 40 }),
      'tick/end': Log({ keep: 5 }),
      expensive: Log(),
    }
    const s = session(counter, { mode: 'live', steps: 400, logs, checkpointEvery: 7 })
    const slices: unknown[] = []
    for (const n of [1, 4, 9, 16, 33, 50, 80]) {
      s.advance({ steps: n })
      slices.push([s.t, readings(s.run())])
    }
    pin('window/slices', slices)
    pin(
      'window/stateAt',
      Array.from({ length: 12 }, (_, i) => s.stateAt(i * 17)),
    )
    s.advance()
    pin('window/end', [s.t, s.status, readings(s.run())])
    const events = s.run().events
    pin('window/events', hashOf(JSON.stringify(events)))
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
    const more: unknown[] = []
    for (const n of [2, 3, 7]) {
      some.advance({ steps: n })
      more.push([some.t, readings(some.run())])
    }
    pin('window/rich', more)
  })

  it('without a past, and with nothing kept', () => {
    const bare = session(counter, { mode: 'eager', steps: 40, logs: 'all', past: false })
    pin('bare/readings', readings(bare.run()))
    pin('bare/stateAt', [bare.stateAt(0), bare.stateAt(5), bare.stateAt(19), bare.probe(7, 'square')])
    const forked = bare.fork(5)
    forked.advance({ steps: 3 })
    pin('bare/fork', [forked.t, readings(forked.run()), forked.stateAt(6)])
    const none = session(counter, { mode: 'eager', steps: 10, logs: 'off', past: false })
    pin('bare/none', [none.run(), none.stateAt(3)])
  })

  it('states outside the generic copy, and states changed in place', () => {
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
    pin('mapped/events', hashOf(JSON.stringify(rec.events)))
    pin(
      'mapped/seek',
      Array.from({ length: 10 }, (_, t) => JSON.stringify(mapped.serialise?.(seek(mapped, rec.run(), t, { seed: 1 })))),
    )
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
    const rec2 = recorder()
    runAlgorithm(search, { maxSteps: 9, tracer: rec2, policy: checkpointEvery(2), seed: 1 })
    pin('search/events', hashOf(JSON.stringify(rec2.events)))
    pin(
      'search/seek',
      Array.from({ length: 10 }, (_, t) =>
        JSON.stringify(search.serialise?.(seek(search, rec2.run(), t, { seed: 1 }))),
      ),
    )
  })

  it('library algorithms: k-means and a Gaussian mixture', () => {
    const { data } = generate(blobs, { key: key(3), knobs: { n: 80, centers: 4, clusterStd: 1.6 } })
    const alg = lloydAlgorithm(data.x, initialCentres(data.x, 4, 'random', key(1)))
    const rec = recorder()
    const r = runAlgorithm(alg, { maxSteps: 30, tracer: rec, policy: checkpointEvery(2, policies.teaching), seed: 0 })
    pin('kmeans/result', [r.steps, r.status])
    pin('kmeans/readings', readings(rec.run()))
    pin(
      'kmeans/seek',
      Array.from({ length: Math.min(r.steps, 10) + 1 }, (_, t) => state(seek(alg, rec.run(), t, { seed: 0 }))),
    )
    const s = gaussianMixture.with({ nComponents: 3 }).session(data, { key: key(2), logs: 'all' })
    s.advance({ steps: 6 })
    pin('mixture/readings', readings(s.run()))
    pin(
      'mixture/stateAt',
      Array.from({ length: s.t + 1 }, (_, t) => state(s.stateAt(t))),
    )
  })
})
