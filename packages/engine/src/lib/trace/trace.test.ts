import { describe, expect, it } from 'vitest'
import { normal } from '../random/index.ts'
import { dict } from '../space/index.ts'
import { tensor } from '../tensor/index.ts'
import { tensor as tensorPath } from './contract.ts'
import {
  type Algorithm,
  channels,
  defineMethod,
  diffRuns,
  exportRun,
  isRun,
  iterate,
  Log,
  logObservation,
  messages,
  metricSeries,
  mountContext,
  onSchedule,
  parseRun,
  policies,
  prefixContract,
  RunSchema,
  recorder,
  resume,
  runAlgorithm,
  runTree,
  scalar,
  seek,
  session,
  startRun,
  subRun,
  subSteps,
  summary,
  tapContext,
  tensorSeries,
  traceCall,
  tracePolicy,
  validateAgainstSchema,
} from './index.ts'

// A noisy halving process: state is a number, each step draws from its step key.
const noisyHalve: Algorithm<number> = {
  name: 'noisy-halve',
  config: { factor: 0.5 },
  schema: channels({
    metrics: { x: { description: 'value' } },
    tensors: { x: { role: 'state', description: 'value as a tensor' } },
  }),
  init: () => 16,
  step: (x, ctx) => x * 0.5 + 0.01 * (normal(ctx.key, [1]).data[0] ?? 0),
  done: (x) => (Math.abs(x) < 0.1 ? 'converged' : undefined),
  observe: (x) => ({ metrics: { x }, tensors: { x: { role: 'state', value: tensor([x]) } } }),
  serialise: (x) => x,
  deserialise: (j) => j as number,
}

describe('runAlgorithm', () => {
  it('is deterministic for a seed and different across seeds', () => {
    const a = recorder()
    const b = recorder()
    const c = recorder()
    runAlgorithm(noisyHalve, { seed: 1, maxSteps: 50, tracer: a })
    runAlgorithm(noisyHalve, { seed: 1, maxSteps: 50, tracer: b })
    runAlgorithm(noisyHalve, { seed: 2, maxSteps: 50, tracer: c })
    expect(exportRun(a.run())).toEqual(exportRun(b.run()))
    expect(exportRun(a.run())).not.toEqual(exportRun(c.run()))
  })

  it('records run, metrics and end events that validate', () => {
    const rec = recorder()
    const result = runAlgorithm(noisyHalve, { seed: 0, maxSteps: 50, tracer: rec })
    expect(result.status).toBe('converged')
    const run = rec.run()
    expect(RunSchema.safeParse(run).success).toBe(true)
    expect(run.events[0]?.type).toBe('run')
    expect(run.events.at(-1)?.type).toBe('end')
    expect(metricSeries(run, 'x').steps).toEqual(Array.from({ length: result.steps + 1 }, (_, i) => i))
    expect(validateAgainstSchema(run.events, noisyHalve.schema ?? channels({}))).toEqual([])
  })

  it('follows the policy schedule and always observes the last step', () => {
    const rec = recorder()
    const result = runAlgorithm(noisyHalve, {
      seed: 0,
      maxSteps: 50,
      tracer: rec,
      policy: tracePolicy({ schedule: { every: 3 } }),
    })
    const steps = metricSeries(rec.run(), 'x').steps
    expect(steps.slice(0, -1).every((s) => s % 3 === 0)).toBe(true)
    expect(steps.at(-1)).toBe(result.steps)
  })

  it('records tensors as summaries or full values by policy', () => {
    const summaryRec = recorder()
    runAlgorithm(noisyHalve, {
      seed: 0,
      maxSteps: 3,
      tracer: summaryRec,
      policy: tracePolicy({ tensors: true, roles: ['state'] }),
    })
    const s = tensorSeries(summaryRec.run(), 'x')
    expect(s[0]?.summary?.mean).toBe(16)
    expect(s[0]?.values).toBeUndefined()
    const fullRec = recorder()
    runAlgorithm(noisyHalve, { seed: 0, maxSteps: 3, tracer: fullRec, policy: policies.debug })
    expect(tensorSeries(fullRec.run(), 'x')[0]?.values).toEqual([16])
  })

  it('nests child runs under their parent', () => {
    const inner: Algorithm<number> = { name: 'inner', config: {}, init: () => 0, step: (s) => s + 1 }
    const outer: Algorithm<number> = {
      name: 'outer',
      config: {},
      init: () => 0,
      step: (s, ctx) => s + subRun(ctx, inner, { maxSteps: 2 }).state,
    }
    const rec = recorder()
    expect(runAlgorithm(outer, { seed: 0, maxSteps: 3, tracer: rec }).state).toBe(6)
    const tree = runTree(rec.run())
    expect(tree).toHaveLength(1)
    expect(tree[0]?.children).toHaveLength(3)
    expect(tree[0]?.children[0]?.run.runId).toBe('outer:0/inner#1')
  })

  it('reads the outer run when runs inside it record the same path, and every run when the outer has none', () => {
    const schema = channels({ metrics: { x: { description: 'x' }, only: { description: 'only' } }, tensors: {} })
    const inner: Algorithm<number> = {
      name: 'inner',
      config: {},
      schema,
      init: () => 100,
      step: (s, ctx) => {
        ctx.emit('note', { from: 'inner', s })
        return s + 1
      },
      observe: (s) => ({ metrics: { x: s, only: s }, tensors: {} }),
    }
    const outer: Algorithm<number> = {
      name: 'outer',
      config: {},
      schema,
      init: () => 0,
      step: (s, ctx) => {
        subRun(ctx, inner, { maxSteps: 2 })
        if (s === 1) ctx.emit('note', { from: 'outer', s })
        return s + 1
      },
      observe: (s) => ({ metrics: { x: s }, tensors: {} }),
    }
    const rec = recorder()
    runAlgorithm(outer, { seed: 0, maxSteps: 2, tracer: rec, policy: policies.debug })
    for (const run of [rec.run(), parseRun(exportRun(rec.run()))]) {
      expect(metricSeries(run, 'x')).toEqual({ steps: [0, 1, 2], values: [0, 1, 2] })
      expect(metricSeries(run, 'x', 'outer:0/inner#2').values).toEqual([100, 101, 102])
      // Only the inner runs have it, so the read takes theirs.
      expect(metricSeries(run, 'only').values).toEqual([100, 101, 102, 100, 101, 102])
      expect(messages(run, 'note').map((e) => e.runId)).toEqual(['outer:0'])
      expect(messages(run, 'note', 'outer:0/inner#1')).toHaveLength(2)
      expect(subSteps(run, { kind: 'note' }).map((e) => e.step)).toEqual([1])
      // The outer run has the kind, at another step: this one stays empty.
      expect(subSteps(run, { kind: 'note', step: 0 })).toEqual([])
      expect(subSteps(run, { runId: 'outer:0/inner#1', step: 0 })).toHaveLength(1)
    }
  })

  it('logs what a mounted algorithm observes under its prefix, at the contract paths', () => {
    const contract = {
      'k/inertia': scalar({ from: 'inertia' }),
      centres: tensorPath({ role: 'state', from: 'c' }),
      moved: scalar(),
      off: scalar(),
    }
    const variant: Algorithm<number> = {
      name: 'variant',
      config: {},
      init: () => 4,
      step: (s) => s - 1,
      observe: (s) => ({
        metrics: { inertia: s, moved: 1, off: 2, unknown: 3 },
        tensors: { c: { role: 'state', value: [s, s, s, s], shape: [2, 2] } },
      }),
    }
    const race = defineMethod({
      name: 'race',
      config: dict({}),
      make: (): Algorithm<number> => ({
        name: 'race',
        config: {},
        init: () => 4,
        step: (s, ctx) => {
          const mounted = mountContext(ctx, 'race/a')
          const next = variant.step(s, mounted)
          logObservation(mounted, contract, variant.observe?.(next, ctx.t + 1) ?? {})
          return next
        },
      }),
      contract: prefixContract('race/a', contract),
    })
    const logs = { 'race/a/k/inertia': Log(), 'race/a/centres': Log({ detail: 'full' }), 'race/a/moved': Log() }
    const run = session(race, { steps: 2, mode: 'eager', logs }).run()
    expect(metricSeries(run, 'race/a/k/inertia')).toEqual({ steps: [0, 1], values: [3, 2] })
    expect(metricSeries(run, 'race/a/moved').values).toEqual([1, 1])
    expect(tensorSeries(run, 'race/a/centres').map((e) => e.shape)).toEqual([
      [2, 2],
      [2, 2],
    ])
    expect(metricSeries(run, 'race/a/off').values).toEqual([])
  })

  it('resumes and seeks exactly from checkpoints', () => {
    const rec = recorder()
    const full = runAlgorithm(noisyHalve, {
      seed: 5,
      maxSteps: 6,
      tracer: rec,
      policy: tracePolicy({ checkpoints: true, checkpointInterval: 2 }),
    })
    const run = rec.run()
    const checkpoint = run.events.find((e) => e.type === 'checkpoint' && e.step === 2)
    if (checkpoint === undefined || checkpoint.type !== 'checkpoint') throw new Error('missing checkpoint')
    expect(resume(noisyHalve, checkpoint, { seed: 5, maxSteps: 4 }).state).toBe(full.state)
    expect(seek(noisyHalve, run, 6, { seed: 5 })).toBe(full.state)
  })

  it('iterates states lazily', () => {
    const states = Array.from(iterate(noisyHalve, { seed: 0, maxSteps: 2 }), (x) => x.state)
    expect(states[0]).toBe(16)
    expect(states).toHaveLength(3)
  })
})

describe('runs as data', () => {
  it('round-trip through JSON and compare', () => {
    const a = recorder()
    runAlgorithm(noisyHalve, { seed: 0, maxSteps: 10, tracer: a })
    const parsed = parseRun(exportRun(a.run()))
    expect(parsed).toEqual(a.run())
    expect(diffRuns(a.run(), parsed).config).toEqual({})
    expect(summary(parsed)['noisy-halve:0']?.status).toBe('converged')
    expect(() => parseRun('{"schema":"nope"}')).toThrow(/invalid run/)
  })

  it('round-trips NaN and the infinities, wherever a run holds them', () => {
    const rec = recorder()
    const run = startRun(rec, {
      name: 'blown',
      seed: 0,
      config: { bound: Number.POSITIVE_INFINITY },
      policy: policies.debug,
    })
    run.metric(0, 'loss', Number.NaN)
    run.metric(1, 'loss', Number.NEGATIVE_INFINITY)
    run.tensor(1, 'w', 'param', [1, Number.NaN, Number.POSITIVE_INFINITY])
    // Text and the tags of `toJson` are the payload's own, and stay.
    run.message(1, 'note', { norm: Number.POSITIVE_INFINITY, word: 'nan', own: { $number: 'inf' }, gap: null })
    run.checkpoint(1, () => ({ w: [Number.NaN] }))
    run.tensor(1, 's', 'state', tensor([Number.NaN, 2]))
    const summaryOfNaN = { n: 1, mean: Number.NaN, std: 0, min: Number.NEGATIVE_INFINITY, max: Number.NaN }
    rec.emit({
      type: 'tensor',
      runId: run.runId,
      step: 1,
      name: 'big',
      role: 'param',
      shape: [1],
      summary: { ...summaryOfNaN, norm: Number.NaN, zeros: 0, histogram: { edges: [Number.NaN], counts: [0] } },
    })
    run.end('diverged', 1, { loss: Number.NaN })
    const saved = exportRun(rec.run())
    expect(isRun(rec.run())).toBe(true)
    expect(parseRun(saved)).toEqual(rec.run())
    // A value read from the text by someone else (a file holding several runs) reads the same, and is left as it was.
    const value = JSON.parse(saved) as { events: unknown[] }
    expect(parseRun(value)).toEqual(rec.run())
    expect(JSON.stringify(value)).toBe(saved)
    expect(() => parseRun(saved.replace('"$nonfinite":"nan"', '"$nonfinite":"lots"'))).toThrow()
    // A finite run is written as before.
    const plain = recorder()
    runAlgorithm(noisyHalve, { seed: 0, maxSteps: 10, tracer: plain })
    expect(exportRun(plain.run())).toBe(JSON.stringify(plain.run()))
  })

  it('traces single calls, including failures', () => {
    const rec = recorder()
    expect(() =>
      traceCall(
        'boom',
        () => {
          throw new Error('x')
        },
        { tracer: rec },
      ),
    ).toThrow('x')
    expect(rec.events.at(-1)).toMatchObject({ type: 'end', status: 'failed' })
  })

  it('schedules and taps', () => {
    expect([0, 1, 2, 3, 4].filter((s) => onSchedule({ firstAndLast: true }, s))).toEqual([0])
    const taps = tapContext(false)
    taps.tap('h', tensor([1]))
    expect(taps.entries.size).toBe(0)
  })
})
