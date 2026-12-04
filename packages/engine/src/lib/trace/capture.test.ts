import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { expectCheckpointsEqual } from '../../testing/checkpoints.ts'
import { initialCentres, lloydAlgorithm } from '../cluster/kmeans.ts'
import { generate } from '../data/index.ts'
import { blobs } from '../datasets/index.ts'
import { nmfAlgorithm, nndsvda } from '../decomposition/nmf.ts'
import { degreesOfFreedomAlgorithm, rademacherAlgorithm } from '../learn/theory.ts'
import { key } from '../random/index.ts'
import { vmdAlgorithm } from '../signal/decompositions.ts'
import { type TensorLike, tensor } from '../tensor/index.ts'
import { type Algorithm, runAlgorithm } from './algorithm.ts'
import { checkpointEvery, seek } from './checkpoint.ts'
import type { CheckpointEvent } from './events.ts'
import { policies, tracePolicy } from './policy.ts'
import { copyState, stateToJson } from './serialise.ts'
import { recorder } from './tracer.ts'

interface Vec {
  readonly x: Float64Array
  readonly n: number
}

/** A state of a typed array, replaced at every step, whose serialiser is told when it is asked. */
const counting = (log: unknown[], extra: Partial<Algorithm<Vec>> = {}): Algorithm<Vec> => ({
  name: 'vec',
  config: {},
  init: () => ({ x: Float64Array.of(1, 2, 3), n: 0 }),
  step: (s) => ({ x: Float64Array.from(s.x, (v) => v + s.n), n: s.n + 1 }),
  serialise: (s) => {
    log.push(s)
    return stateToJson(s)
  },
  deserialise: (j) => {
    const o = j as { x: { $typed: string; values: number[] }; n: number }
    return { x: Float64Array.from(o.x.values), n: o.n }
  },
  ...extra,
})

const checkpoints = (rec: ReturnType<typeof recorder>): CheckpointEvent[] =>
  rec.tape.events.filter((e): e is CheckpointEvent => e.type === 'checkpoint')

describe('copyState', () => {
  it('copies typed arrays, plain objects and arrays; shares tensors; keeps undefined fields, -0 and NaN', () => {
    const t = tensor([1, 2])
    const state = { a: Float64Array.of(1, -0, Number.NaN), b: [1, [2, 3]], c: { d: undefined, t }, e: 'x', f: 5n }
    const copy = copyState(state)
    expect(copy).not.toBe(state)
    expect(copy.a).not.toBe(state.a)
    expect(copy.b).not.toBe(state.b)
    expect(copy.b[1]).not.toBe(state.b[1])
    expect(copy.c.t).toBe(t)
    expect(Object.hasOwn(copy.c, 'd')).toBe(true)
    expect(Object.is(copy.a[1], -0)).toBe(true)
    expect(copy.a[2]).toBeNaN()
    state.a[0] = 9
    ;(state.b[1] as number[])[0] = 9
    expect([copy.a[0], (copy.b[1] as number[])[0]]).toEqual([1, 2])
  })

  it('refuses what stateToJson refuses, and a cycle', () => {
    expect(() => copyState({ m: new Map() })).toThrow(/class instance/)
    expect(() => copyState({ s: new Set() })).toThrow(/class instance/)
    expect(() => copyState({ f: () => 1 })).toThrow(/function/)
    expect(() => copyState(new (class P {})())).toThrow(/class instance/)
    expect(() => copyState(new DataView(new ArrayBuffer(8)))).toThrow(/class instance/)
    const loop: Record<string, unknown> = {}
    loop['self'] = loop
    expect(() => copyState(loop)).toThrow(/cyclic/)
  })

  it('keeps a __proto__ key as data and a null prototype', () => {
    const odd = JSON.parse('{"__proto__": {"a": 1}, "b": 2}') as { b: number }
    const copy = copyState(odd)
    expect(Object.getPrototypeOf(copy)).toBe(Object.prototype)
    expect(Object.keys(copy)).toEqual(['__proto__', 'b'])
    const bare = Object.assign(Object.create(null) as Record<string, number>, { a: 1 })
    expect(Object.getPrototypeOf(copyState(bare))).toBeNull()
  })

  it('encodes to the JSON of the state it copies, and is not changed when the state is', () => {
    const leaf = fc.oneof(
      fc.double(),
      fc.integer(),
      fc.string(),
      fc.boolean(),
      fc.constant(null),
      fc.constant(undefined),
      fc.bigInt(),
    )
    const typed = fc.oneof(fc.float64Array(), fc.float32Array(), fc.int32Array(), fc.uint8Array(), fc.int8Array())
    const tensors = fc.array(fc.double({ noNaN: true }), { minLength: 1, maxLength: 4 }).map((a) => tensor(a))
    const states = fc.letrec((tie) => ({
      node: fc.oneof(
        { depthSize: 'small' },
        leaf,
        typed,
        tensors,
        fc.array(tie('node'), { maxLength: 4 }),
        fc.dictionary(fc.string({ maxLength: 4 }), tie('node'), { maxKeys: 4 }),
      ),
    })).node
    const scramble = (x: unknown): void => {
      if (ArrayBuffer.isView(x)) (x as unknown as Float64Array).fill(7)
      else if (Array.isArray(x))
        x.forEach((v, i) => {
          if (typeof v === 'object' && v !== null) scramble(v)
          else x[i] = 'changed'
        })
      else if (typeof x === 'object' && x !== null && !('kind' in x && 'data' in x))
        for (const v of Object.values(x)) scramble(v)
    }
    fc.assert(
      fc.property(states, (state) => {
        const before = stateToJson(state)
        const copy = copyState(state)
        expect(stateToJson(copy)).toEqual(before)
        scramble(state)
        expect(stateToJson(copy)).toEqual(before)
      }),
    )
  })
})

describe('a checkpoint is a copy of the state, encoded when it is first read', () => {
  it('does not serialise at the step, serialises each checkpoint once when read, and reads as the eager JSON', () => {
    const asked: unknown[] = []
    const rec = recorder()
    runAlgorithm(counting(asked), { maxSteps: 6, tracer: rec, policy: checkpointEvery(2) })
    expect(asked).toHaveLength(0)
    const events = checkpoints(rec)
    expect(events.map((e) => e.step)).toEqual([0, 2, 4, 6])
    expect(Object.keys(events[0] ?? {})).toEqual(['type', 'runId', 'step', 'state'])
    const first = events[1]?.state
    expect(asked).toHaveLength(1)
    expect(events[1]?.state).toBe(first)
    expect(asked).toHaveLength(1)
    expect(first).toEqual({ x: { $typed: 'Float64Array', values: [2, 3, 4] }, n: 2 })
    const text = JSON.stringify(rec.run())
    expect(asked).toHaveLength(4)
    expect(JSON.stringify(rec.run())).toBe(text)
    expect(asked).toHaveLength(4)
    expect({ ...events[2] }.state).toEqual(events[2]?.state)
    expect(structuredClone(events[3])).toEqual({ ...events[3] })
    expect(Object.getOwnPropertyDescriptor(events[1], 'state')?.value).toBeDefined()
  })

  it('encodes at once under a byte budget, and when asked (OMAI_EAGER_CHECKPOINTS)', () => {
    const asked: unknown[] = []
    const rec = recorder()
    runAlgorithm(counting(asked), {
      maxSteps: 4,
      tracer: rec,
      policy: tracePolicy({ checkpoints: true, checkpointInterval: 1, maxBytes: 100_000 }),
    })
    expect(asked).toHaveLength(5)
    const env = (globalThis as { process: { env: Record<string, string | undefined> } }).process.env
    env['OMAI_EAGER_CHECKPOINTS'] = '1'
    try {
      const eager: unknown[] = []
      runAlgorithm(counting(eager), { maxSteps: 4, tracer: recorder(), policy: checkpointEvery(1) })
      expect(eager).toHaveLength(5)
    } finally {
      delete env['OMAI_EAGER_CHECKPOINTS']
    }
  })

  it('keeps what the state was at the step, whatever later steps change in place', () => {
    interface Frontier {
      readonly open: number[]
      readonly xs: Float64Array
    }
    const search: Algorithm<Frontier> = {
      name: 'search',
      config: {},
      init: () => ({ open: [], xs: new Float64Array(2) }),
      step: (s, ctx) => {
        s.open.push(ctx.t)
        s.xs[ctx.t % 2] = ctx.t + 1
        return s
      },
      serialise: (s) => ({ open: [...s.open], xs: Array.from(s.xs) }),
      deserialise: (j) => {
        const o = j as { open: number[]; xs: number[] }
        return { open: o.open, xs: Float64Array.from(o.xs) }
      },
    }
    const rec = recorder()
    runAlgorithm(search, { maxSteps: 5, tracer: rec, policy: checkpointEvery(1) })
    expect(checkpoints(rec).map((e) => (e.state as { open: number[] }).open)).toEqual([
      [],
      [0],
      [0, 1],
      [0, 1, 2],
      [0, 1, 2, 3],
      [0, 1, 2, 3, 4],
    ])
    expect(expectCheckpointsEqual(search, { maxSteps: 5 })).toBe(6)
  })

  it('encodes a state the copy refuses at once, as before', () => {
    const asked: unknown[] = []
    const mapped: Algorithm<{ readonly seen: Map<number, number> }> = {
      name: 'mapped',
      config: {},
      init: () => ({ seen: new Map() }),
      step: (s, ctx) => ({ seen: new Map(s.seen).set(ctx.t, ctx.t) }),
      serialise: (s) => {
        asked.push(s)
        return { seen: [...s.seen] }
      },
      deserialise: (j) => ({ seen: new Map((j as { seen: [number, number][] }).seen) }),
    }
    const rec = recorder()
    runAlgorithm(mapped, { maxSteps: 4, tracer: rec, policy: checkpointEvery(1) })
    expect(asked).toHaveLength(5)
    expect(checkpoints(rec).map((e) => (e.state as { seen: number[][] }).seen.length)).toEqual([0, 1, 2, 3, 4])
    expect(expectCheckpointsEqual(mapped, { maxSteps: 4 })).toBe(5)
  })

  it("takes the algorithm's snapshot when it has one, and serialises the snapshot", () => {
    const asked: unknown[] = []
    const snapshots: unknown[] = []
    const live: Algorithm<{ readonly list: number[] }> = {
      name: 'live',
      config: {},
      init: () => ({ list: [] }),
      step: (s, ctx) => {
        s.list.push(ctx.t)
        return s
      },
      // A map is not a state the generic copy takes; the snapshot is how this one is kept.
      snapshot: (s) => {
        const copy = { list: [...s.list] }
        snapshots.push(copy)
        return copy
      },
      serialise: (s) => {
        asked.push(s)
        return { list: s.list }
      },
    }
    const rec = recorder()
    runAlgorithm(live, { maxSteps: 3, tracer: rec, policy: checkpointEvery(1) })
    expect(snapshots).toHaveLength(4)
    expect(asked).toHaveLength(0)
    expect(checkpoints(rec).map((e) => e.state)).toEqual([
      { list: [] },
      { list: [0] },
      { list: [0, 1] },
      { list: [0, 1, 2] },
    ])
    expect(asked).toEqual(snapshots)
  })

  it('keeps the state itself for a persistent algorithm, and the tapes agree with a copy and with an eager one', () => {
    const asked: Vec[] = []
    const persistent = counting(asked, { persistent: true })
    const seen: Vec[] = []
    const rec = recorder()
    runAlgorithm(
      {
        ...persistent,
        step: (s, ctx) => {
          const next = persistent.step(s, ctx)
          seen.push(next)
          return next
        },
      },
      { maxSteps: 3, tracer: rec, policy: checkpointEvery(1) },
    )
    expect(asked).toHaveLength(0)
    JSON.stringify(rec.run())
    // The serialiser was given the states the steps made, not copies of them.
    expect(asked.slice(1)).toEqual(seen)
    asked.slice(1).forEach((s, i) => {
      expect(s).toBe(seen[i])
    })
    expect(expectCheckpointsEqual(counting([], { persistent: true }), { maxSteps: 6, every: 2 })).toBe(4)
  })

  it('seeks from lazily encoded checkpoints to the states an uninterrupted run had', () => {
    const alg = counting([])
    const rec = recorder()
    const result = runAlgorithm(alg, { maxSteps: 12, tracer: rec, policy: checkpointEvery(5) })
    expect(result.steps).toBe(12)
    for (const t of [0, 3, 5, 8, 12]) {
      const direct = runAlgorithm(alg, { maxSteps: t }).state
      expect(stateToJson(seek(alg, rec.run(), t, { seed: 0 }))).toEqual(stateToJson(direct))
    }
  })
})

describe('the checkpoints of library algorithms are the same lazy as eager', () => {
  const { data } = generate(blobs, { key: key(3), knobs: { n: 60, centers: 3, clusterStd: 1.2 } })

  it('k-means (Lloyd)', () => {
    const init = initialCentres(data.x, 3, 'random', key(1))
    expect(expectCheckpointsEqual(lloydAlgorithm(data.x, init), { maxSteps: 12, seed: 1 })).toBeGreaterThan(2)
  })

  it('NMF', () => {
    const x = Array.from({ length: 10 }, (_, i) => [1 + (i % 3), 2, (i % 4) / 2, 1])
    const { w, h } = nndsvda(x, 2)
    expect(expectCheckpointsEqual(nmfAlgorithm(x, w, h, { tol: 0 }), { maxSteps: 8 })).toBe(9)
  })

  it('algorithms that grow their state in place and give a snapshot (Rademacher, degrees of freedom)', () => {
    const preds = [
      [1, 1, -1, -1, 1],
      [-1, 1, 1, -1, 1],
    ]
    expect(expectCheckpointsEqual(rademacherAlgorithm(preds, { draws: 12 }), { maxSteps: 12, key: key(5) })).toBe(13)
    const fit = (y: Float64Array): Float64Array => y.map((v) => v / 2)
    expect(
      expectCheckpointsEqual(degreesOfFreedomAlgorithm(fit, [1, 2, 3, 4], 1, { draws: 8 }), {
        maxSteps: 8,
        key: key(6),
      }),
    ).toBe(9)
  })

  it('variational mode decomposition, whose state is typed arrays and carries a snapshot', () => {
    const signal: TensorLike = Array.from(
      { length: 64 },
      (_, i) => Math.cos(2 * Math.PI * 0.05 * i) + Math.cos(2 * Math.PI * 0.25 * i),
    )
    expect(expectCheckpointsEqual(vmdAlgorithm(signal, { k: 2 }), { maxSteps: 6, every: 2 })).toBe(4)
  })

  it('the teaching policy keeps the same tape too', () => {
    const rec = recorder()
    runAlgorithm(counting([]), {
      maxSteps: 4,
      tracer: rec,
      policy: { ...policies.teaching, checkpoints: true, checkpointInterval: 1 },
    })
    expect(checkpoints(rec)).toHaveLength(5)
  })
})
