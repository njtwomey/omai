import { describe, expect, it } from 'vitest'
import { defineAgentMethod, qLearning } from '../agents/index.ts'
import { gradientDescentAlgorithm } from '../optim/index.ts'
import { key } from '../random/index.ts'
import { banana, nuts } from '../sampling/index.ts'
import { add, mul, relu, square, sub, sum, type Value } from '../tensor/index.ts'
import { type Algorithm, runAlgorithm } from './algorithm.ts'
import type { Run, TraceEvent } from './events.ts'
import { policies, type TracePolicy, tracePolicy } from './policy.ts'
import { firstDifference, messages, metricSeries, tensorSeries } from './query.ts'
import { exportRun, parseRun } from './replay.ts'
import { channels } from './schema.ts'
import { recorder, startRun } from './tracer.ts'

const logged = (values: readonly number[], seed = 0): Run => {
  const rec = recorder()
  const run = startRun(rec, { name: 'x', seed, config: {}, policy: policies.debug })
  values.forEach((v, t) => {
    run.metric(t, 'loss', v)
    run.tensor(t, 'w', 'param', [v, 1])
  })
  run.end('completed', values.length, { loss: values.at(-1) ?? 0 })
  return rec.run()
}

/** A copy of a trace with one event replaced: a change planted at a known place. */
const planted = (run: Run, at: (e: TraceEvent) => boolean, change: (e: TraceEvent) => TraceEvent): Run => {
  const i = run.events.findIndex(at)
  expect(i).toBeGreaterThanOrEqual(0)
  return { ...run, events: run.events.map((e, k) => (k === i ? change(e) : e)) }
}

describe('firstDifference', () => {
  it('answers nothing for the same values, whatever the seed in the run id and after a save', () => {
    const a = logged([3, 2, Number.NaN, Number.POSITIVE_INFINITY])
    expect(firstDifference(a, logged([3, 2, Number.NaN, Number.POSITIVE_INFINITY], 7))).toBeUndefined()
    expect(firstDifference(a, parseRun(exportRun(a)))).toBeUndefined()
  })

  it('gives the first step and path, with what each side holds, beyond the tolerance', () => {
    const a = logged([3, 2, 1])
    expect(firstDifference(a, logged([3, 2.5, 0]))).toEqual({ step: 1, path: 'loss', runId: 'x:0', a: 2, b: 2.5 })
    expect(firstDifference(a, logged([3, 2 + 1e-12, 1]), { tolerance: 1e-9 })).toBeUndefined()
    expect(firstDifference(a, logged([3, 2 + 1e-12, 1]))?.step).toBe(1)
    const tensors = planted(
      a,
      (e) => e.type === 'tensor' && e.step === 2,
      (e) => ({ ...e, values: [1, 2] }) as TraceEvent,
    )
    expect(firstDifference(a, tensors)).toMatchObject({ step: 2, path: 'w', a: { values: [1, 1] } })
  })

  it('reports a record one side lacks, and the earlier end of a run', () => {
    const a = logged([3, 2, 1])
    const without = { ...a, events: a.events.filter((e) => !(e.type === 'metric' && e.step === 1)) }
    expect(firstDifference(a, without)).toEqual({ step: 1, path: 'loss', runId: 'x:0', a: 2, b: undefined })
    expect(firstDifference(without, a)).toEqual({ step: 1, path: 'loss', runId: 'x:0', a: undefined, b: 2 })
    expect(firstDifference(a, logged([3, 2]))).toMatchObject({ step: 2, path: 'loss', b: undefined })
  })

  it('finds where a solver first meets a change in its objective', () => {
    const plain = (x: Value): Value => sum(square(sub(x, 3)))
    // The same objective but where a coordinate is past 2, which the descent from 0 reaches after some steps.
    const bumped = (x: Value): Value => add(plain(x), sum(mul(square(relu(sub(x, 2))), 2)))
    const solve = (f: (x: Value) => Value): Run => {
      const rec = recorder()
      const algorithm = gradientDescentAlgorithm(f, [0, -1], { learningRate: 0.05 })
      runAlgorithm(algorithm, { seed: 0, maxSteps: 20, tracer: rec, policy: policies.debug })
      return rec.run()
    }
    const run = solve(plain)
    expect(firstDifference(run, solve(plain))).toBeUndefined()
    const reached = tensorSeries(run, 'x').find((e) => (e.values?.[0] ?? 0) > 2)?.step
    expect(reached).toBeGreaterThan(0)
    expect(firstDifference(run, solve(bumped), { tolerance: 1e-9 })).toMatchObject({ step: reached, path: 'loss' })
  })

  it('finds where an agent parts from a fork of itself on a new seed', () => {
    const method = defineAgentMethod<object, unknown, number, number>({
      name: 'tabular/cliff',
      defaults: {},
      environment: () => 'cliffWalking',
      agent: (env) => qLearning(env as never, { alpha: 0.5, gamma: 0.95, epsilon: 0.3 }) as never,
      schedule: () => ({ steps: 100, maxEpisodeSteps: 25 }),
    })
    const open = () => {
      const s = method.session({ key: key(1), logs: 'all' })
      s.advance({ steps: 60 })
      return s
    }
    const session = open()
    expect(firstDifference(session.run(), open().run())).toBeUndefined()
    const onward = session.fork(35)
    onward.advance({ steps: 25 })
    expect(firstDifference(session.run(), onward.run())).toBeUndefined()
    const branch = session.fork(35, { seed: 999 })
    branch.advance({ steps: 25 })
    const parted = firstDifference(session.run(), branch.run())
    expect(parted?.step).toBe(35)
    expect(parted?.path).toBe('act/explored')
  })

  it('finds where two runs of a sampler part, and a change planted in one of its chains', () => {
    const sample = (curvature: number, seed: number): Run => {
      const rec = recorder()
      const target = banana({ curvature, scale: 3 })
      const size = { numChains: 2, numWarmup: 20, numDraws: 20 }
      nuts(target, { key: key(seed), ...size, tracer: rec, policy: policies.debug })
      return rec.run()
    }
    const run = sample(0.1, 0)
    expect(firstDifference(run, sample(0.1, 0))).toBeUndefined()
    expect(firstDifference(run, sample(0.2, 0))?.step).toBe(0)
    expect(firstDifference(run, sample(0.1, 1))?.step).toBe(0)
    const second = run.events.filter((e) => e.type === 'run' && e.name === 'nuts')[1]
    const chain = second?.type === 'run' ? second.runId : ''
    const changed = planted(
      run,
      (e) => e.type === 'metric' && e.runId === chain && e.name === 'energy' && e.step === 11,
      (e) => ({ ...e, value: 0 }) as TraceEvent,
    )
    expect(firstDifference(run, changed)).toMatchObject({ step: 11, path: 'energy', runId: chain, b: 0 })
  })
})

describe('messages refuses a kind the run did not record', () => {
  // Counts to six and sends `even` at each even step and `six` at the last: a channel of events, like RRT's rewirings.
  const counter: Algorithm<number> = {
    name: 'counter',
    config: {},
    schema: channels({
      metrics: { value: { description: 'the count' } },
      messages: { even: { description: 'an even count' }, six: { description: 'the count reached six' } },
    }),
    init: () => 0,
    step: (s) => s + 1,
    observe: (s) => ({
      metrics: { value: s },
      messages: [
        ...(s % 2 === 0 ? [{ kind: 'even', payload: s }] : []),
        ...(s === 6 ? [{ kind: 'six', payload: s }] : []),
      ],
    }),
  }
  const runWith = (policy?: TracePolicy, steps = 6): Run => {
    const rec = recorder()
    runAlgorithm(counter, { maxSteps: steps, tracer: rec, ...(policy === undefined ? {} : { policy }) })
    return rec.run()
  }

  it('throws on a run given no policy, which keeps metrics alone, rather than reading none', () => {
    const run = runWith()
    expect(metricSeries(run, 'value').values).toEqual([0, 1, 2, 3, 4, 5, 6])
    expect(() => messages(run, 'even')).toThrow(/'even' was not recorded/)
    // every message read, of no kind in particular, is what the tape holds
    expect(messages(run)).toEqual([])
  })

  it('reads the kinds the policy keeps and refuses the others', () => {
    const run = runWith(tracePolicy({ messages: ['six'] }))
    expect(messages(run, 'six').map((m) => m.payload)).toEqual([6])
    expect(() => messages(run, 'even')).toThrow(/kept only six/)
    expect(messages(runWith(tracePolicy({ messages: true })), 'even').map((m) => m.step)).toEqual([0, 2, 4, 6])
  })

  it('reads none, without complaint, of a kind that was recorded and never sent', () => {
    // five steps: the count never reaches six
    const run = runWith(tracePolicy({ messages: true }), 5)
    expect(messages(run, 'six')).toEqual([])
  })
})
