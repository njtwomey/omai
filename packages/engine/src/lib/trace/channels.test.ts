import { describe, expect, it } from 'vitest'
import { full, isTensor, tensor, toArray } from '../tensor/index.ts'
import {
  asksFor,
  channelInfo,
  channelLogs,
  channelSchema,
  channelSources,
  channelWriter,
  observedOn,
  prefixChannels,
  readChannel,
} from './channels.ts'
import { contractSchema, Log, resolve } from './contract.ts'
import type { Run } from './events.ts'
import { defaultLogContext, gated, logContext, scheduler } from './logging.ts'
import { policies } from './policy.ts'
import { exportRun, parseRun } from './replay.ts'
import {
  type ChannelTable,
  type FlagSteps,
  onceChannel,
  type Stepped,
  stepChannel,
  stepChannels,
  valueProblem,
  valueTypes,
  withRole,
  withUnit,
} from './shapes.ts'
import { recorder, startRun } from './tracer.ts'

interface Node {
  readonly rows: ReturnType<typeof rows>
  readonly score: number
  readonly left: Node | null
}
type Split =
  | { readonly node: number; readonly leaf: true }
  | { readonly node: number; readonly leaf: false; readonly feature: number }
interface Values {
  'a/tree': Node
  'a/split': Stepped<readonly Split[]>
  'a/leaves': Stepped<ReturnType<typeof rows>>
  'a/weights': ReturnType<typeof weights>
}

const rows = (values: number[]) => tensor(values, { dtype: 'int32' })
const weights = () => full([2, 2], Number.NaN)

const table: ChannelTable<Values> = {
  'a/tree': onceChannel(
    'a tree',
    valueTypes.record({
      rows: valueTypes.int32(['n']),
      score: valueTypes.real(),
      left: valueTypes.nullable(valueTypes.self()),
    }),
  ),
  'a/split': stepChannel(
    'a node',
    valueTypes.either(
      'leaf',
      valueTypes.record({ node: valueTypes.integer(), leaf: valueTypes.flag() }),
      valueTypes.record({ node: valueTypes.integer(), leaf: valueTypes.flag(), feature: valueTypes.integer() }),
    ),
  ),
  'a/leaves': stepChannel('leaves', valueTypes.integer()),
  'a/weights': onceChannel('weights', valueTypes.float64(['n', 2])),
}

const tree: Node = { rows: rows([0, 1, 2]), score: Number.NaN, left: { rows: rows([1]), score: -0, left: null } }

/** A run of three steps that writes every channel through the writer, under a subscription. */
function record(logs: ReturnType<typeof channelLogs>, seen: string[] = []): Run {
  const resolved = resolve(channelSources(table), logs)
  const rec = recorder()
  const sched = scheduler(resolved)
  const run = startRun(gated(rec, resolved, sched), { name: 'x', seed: 0, config: {}, policy: resolved.policy })
  for (let t = 0; t < 3; t++) {
    const write = channelWriter(logContext(run, resolved, sched, t, { stop: () => {} }), table)
    write('a/leaves', () => {
      seen.push('a/leaves')
      return t + 1
    })
    write('a/split', () => (t < 2 ? { node: t, leaf: false, feature: 1 } : { node: t, leaf: true }))
    if (t === 2) {
      write('a/tree', () => {
        seen.push('a/tree')
        return tree
      })
      write('a/weights', () => weights())
    }
  }
  run.end('completed', 3)
  return { schema: 'omai.run/1', events: rec.events }
}

describe('typed channels', () => {
  it('computes and records nothing for a channel that is off', () => {
    const seen: string[] = []
    const run = record(channelLogs(table, undefined, 'test'), seen)
    expect(seen).toEqual([])
    expect(run.events.map((e) => e.type)).toEqual(['run', 'end'])
    record(channelLogs(table, { 'a/tree': true, 'a/leaves': false }, 'test'), seen)
    expect(seen).toEqual(['a/tree'])
  })

  it('reads every channel back with its type, after a trip through JSON text', () => {
    const run = record(channelLogs(table, { 'a/tree': true, 'a/split': true, 'a/leaves': true }, 'test'))
    const back = parseRun(exportRun(run))
    const got = readChannel(back, table, 'a/tree')
    expect(isTensor(got.rows) && got.rows.dtype).toBe('int32')
    expect(toArray(got.rows)).toEqual([0, 1, 2])
    expect(got.score).toBeNaN()
    expect(Object.is(got.left?.score, -0)).toBe(true)
    expect(got.left?.left).toBeNull()
    const leaves = readChannel(back, table, 'a/leaves')
    expect([toArray(leaves.steps), toArray(leaves.values)]).toEqual([
      [0, 1, 2],
      [1, 2, 3],
    ])
    expect(leaves.values.dtype).toBe('int32')
    expect(readChannel(back, table, 'a/split').values).toEqual([
      { node: 0, leaf: false, feature: 1 },
      { node: 1, leaf: false, feature: 1 },
      { node: 2, leaf: true },
    ])
  })

  it('thins a series with its Log and keeps tensors in full', () => {
    const run = record(channelLogs(table, { 'a/leaves': Log({ every: 2 }), 'a/weights': true }, 'test'))
    expect(toArray(readChannel(run, table, 'a/leaves').steps)).toEqual([0, 2])
    expect(toArray(readChannel(run, table, 'a/weights'))).toEqual([
      [Number.NaN, Number.NaN],
      [Number.NaN, Number.NaN],
    ])
  })

  it('says why a channel cannot be read', () => {
    const none = record({})
    expect(() => readChannel(none, table, 'a/tree')).toThrow(/does not hold/)
    expect(toArray(readChannel(none, table, 'a/leaves').values)).toEqual([])
    const summary = record({ 'a/weights': Log() })
    expect(() => readChannel(summary, table, 'a/weights')).toThrow(/summary/)
    const bad: Run = {
      schema: 'omai.run/1',
      events: [{ type: 'message', runId: 'x:0', step: 0, kind: 'a/tree', payload: { rows: 1 } }],
    }
    const withRun: Run = { ...bad, events: [...none.events.slice(0, 1), ...bad.events] }
    expect(() => readChannel(withRun, table, 'a/tree')).toThrow(/a\/tree at step 0.rows: expected a int32 tensor/)
    const observed = observedOn(none, table, ['a/tree'], 'off')
    expect(Object.keys(observed)).toEqual(['a/tree'])
    expect(() => observed['a/tree']).toThrow(/switched on/)
    expect(asksFor({ 'a/*': Log() }, 'a/tree')).toBe(true)
  })

  it('refuses a name the table does not have', () => {
    expect(() => channelLogs(table, { 'a/nothing': true } as never, 'test')).toThrow(/no channel 'a\/nothing'/)
  })

  it('gives the catalogue and the contract sources of a table', () => {
    expect(Object.values(channelInfo('fit', table)).map((c) => [c.name, c.phase, c.written, c.type.kind])).toEqual([
      ['a/tree', 'fit', 'once', 'record'],
      ['a/split', 'fit', 'perStep', 'either'],
      ['a/leaves', 'fit', 'perStep', 'number'],
      ['a/weights', 'fit', 'once', 'tensor'],
    ])
    const sources = channelSources(table)
    expect(Object.values(sources).map((s) => s.kind)).toEqual(['message', 'message', 'scalar', 'tensor'])
    expect(sources['a/tree'].kind === 'message' && sources['a/tree'].declared).toBe(table['a/tree'])
  })

  it('checks dtype, rank, sizes, fields and whole numbers', () => {
    const pair = valueTypes.record({ i: valueTypes.int32(['n']), d: valueTypes.float64(['n']) })
    expect(valueProblem(pair, { i: rows([1]), d: tensor([0.5]) })).toBeUndefined()
    expect(valueProblem(pair, { i: rows([1]), d: tensor([0.5, 1]) })).toMatch(/'n' is 2 here and 1/)
    expect(valueProblem(pair, { i: tensor([1]), d: tensor([0.5]) })).toMatch(/dtype int32/)
    expect(valueProblem(pair, { i: rows([1]), d: tensor([[0.5]]) })).toMatch(/rank 1/)
    expect(valueProblem(pair, { i: rows([1]) })).toMatch(/'d' is missing/)
    expect(valueProblem(pair, { i: rows([1]), d: tensor([0.5]), e: 1 })).toMatch(/'e' is not declared/)
    expect(valueProblem(valueTypes.integer(), 1.5)).toMatch(/whole/)
    expect(valueProblem(valueTypes.float64(['n', 3]), tensor([[1, 2]]))).toMatch(/size 3 on axis 1/)
  })
})

describe('lists, maps and tensors of any shape', () => {
  interface Sites {
    'site/*': Stepped<readonly Readonly<Record<string, ReturnType<typeof tensor>>>[]>
    'window/end': Stepped<readonly { readonly diagonal: readonly number[] }[]>
  }
  const table: ChannelTable<Sites> = {
    'site/*': stepChannel('the value of each site', valueTypes.map(valueTypes.float64(['...']))),
    'window/end': stepChannel('a window', valueTypes.record({ diagonal: valueTypes.list(valueTypes.real()) })),
  }

  it('checks every item of a list and every value of a map', () => {
    const list = valueTypes.list(valueTypes.integer())
    expect(valueProblem(list, [1, 2])).toBeUndefined()
    expect(valueProblem(list, [1, 2.5])).toMatch(/value\[1\]: expected a whole number/)
    expect(valueProblem(list, 3)).toMatch(/expected a list/)
    const map = valueTypes.map(valueTypes.float64(['...']))
    expect(valueProblem(map, { a: tensor(1), b: tensor([[1, 2]]) })).toBeUndefined()
    expect(valueProblem(map, { a: rows([1]) })).toMatch(/value\.a: expected dtype float64/)
    expect(valueProblem(map, [1])).toMatch(/expected a map/)
  })

  it('reads the metrics under a pattern as one map of numbers a step', () => {
    interface Diagnostics {
      'diag/*': Stepped<readonly Readonly<Record<string, number>>[]>
    }
    const diagnostics: ChannelTable<Diagnostics> = {
      'diag/*': stepChannel('what an estimator reports', valueTypes.map(valueTypes.real())),
    }
    expect(channelSources(diagnostics)['diag/*'].kind).toBe('scalar')
    const resolved = resolve(channelSources(diagnostics), channelLogs(diagnostics, 'all', 'sites'))
    const sink = recorder()
    const sched = scheduler(resolved)
    const run = startRun(gated(sink, resolved, sched), { name: 'sites', seed: 0, config: {}, policy: resolved.policy })
    const ctx = logContext(run, resolved, sched, 0, { stop: () => {} })
    ctx.log('diag/ess' as never, 2)
    ctx.log('diag/cells' as never, 3)
    run.end('completed', 1)
    const tape: Run = { schema: 'omai.run/1', events: sink.events }
    expect(readChannel(tape, diagnostics, 'diag/*').values).toEqual([{ ess: 2, cells: 3 }])
  })

  it('writes a map under a family one path per name, as it reads them back', () => {
    const resolved = resolve(channelSources(table), channelLogs(table, { 'site/*': true }, 'sites'))
    const sink = recorder()
    const sched = scheduler(resolved)
    const run = startRun(gated(sink, resolved, sched), { name: 'sites', seed: 0, config: {}, policy: resolved.policy })
    const write = channelWriter(logContext(run, resolved, sched, 0, { stop: () => {} }), table)
    write('site/*', () => ({ mu: tensor(1), z: tensor([2, 3]) }))
    write('window/end', () => expect.fail('a channel not switched on must not be computed'))
    run.end('completed', 1)
    const tape: Run = { schema: 'omai.run/1', events: sink.events }
    expect(sink.events.flatMap((e) => (e.type === 'tensor' ? [e.name] : []))).toEqual(['site/mu', 'site/z'])
    const [sites] = readChannel(tape, table, 'site/*').values
    expect(Object.keys(sites ?? {})).toEqual(['mu', 'z'])
    expect(toArray(sites?.['z'] as never)).toEqual([2, 3])
  })

  it('takes any plain data for a json value, and nothing that is not data', () => {
    const any = valueTypes.json()
    for (const value of [1, 'a', true, null, [1, [2]], { a: { b: 1 } }])
      expect(valueProblem(any, value)).toBeUndefined()
    expect(valueProblem(any, undefined)).toMatch(/expected data/)
    expect(valueProblem(valueTypes.map(any), { a: 1, b: 'x' })).toBeUndefined()
  })

  it('reads the paths under a pattern as one map a step, after a trip through JSON too', () => {
    const resolved = resolve(channelSources(table), channelLogs(table, 'all', 'sites'))
    const sink = recorder()
    const sched = scheduler(resolved)
    const run = startRun(gated(sink, resolved, sched), { name: 'sites', seed: 0, config: {}, policy: resolved.policy })
    for (const t of [0, 1]) {
      const ctx = logContext(run, resolved, sched, t, { stop: () => {} })
      ctx.log('site/mu' as never, tensor(t))
      ctx.log('site/z' as never, rows([t, 1]))
      ctx.log('window/end', { diagonal: [t, 2] })
    }
    run.end('completed', 2)
    const recorded: Run = { schema: 'omai.run/1', events: sink.events }
    for (const tape of [recorded, parseRun(exportRun(recorded))]) {
      const sites = readChannel(tape, table, 'site/*')
      expect(toArray(sites.steps)).toEqual([0, 1])
      expect(Object.keys(sites.values[1] ?? {})).toEqual(['mu', 'z'])
      expect(toArray(sites.values[1]?.['z'] as never)).toEqual([1, 1])
      expect(readChannel(tape, table, 'window/end').values).toEqual([{ diagonal: [0, 2] }, { diagonal: [1, 2] }])
    }
  })
})

describe('a flag written at each step', () => {
  const flags: ChannelTable<{ 'a/ok': FlagSteps }> = { 'a/ok': stepChannels.flag('whether the step was accepted') }

  it('is read back as a boolean tensor, the type its table declares', () => {
    const resolved = resolve(channelSources(flags), channelLogs(flags, 'all', 'x'))
    const rec = recorder()
    const sched = scheduler(resolved)
    const run = startRun(gated(rec, resolved, sched), { name: 'x', seed: 0, config: {}, policy: resolved.policy })
    for (const [t, ok] of [true, false, true].entries())
      channelWriter(logContext(run, resolved, sched, t, { stop: () => {} }), flags)('a/ok', () => ok)
    const series = readChannel({ schema: 'omai.run/1', events: rec.events }, flags, 'a/ok')
    expect(series.values.dtype).toBe('bool')
    expect(series.values.shape).toEqual([3])
    expect(toArray(series.values)).toEqual([1, 0, 1])
    expect(toArray(series.steps)).toEqual([0, 1, 2])
  })
})

describe('a channel read back as JSON from a run without a session', () => {
  // Values that, seen without the declaration, look like a metric, a tensor or a frame.
  const table: ChannelTable<{
    'a/json': Stepped<readonly unknown[]>
    'a/maybe': Stepped<readonly (number | null)[]>
    'a/sizes': Stepped<readonly (readonly number[])[]>
    'a/shape': Stepped<readonly { readonly kind: string }[]>
  }> = {
    'a/json': stepChannel('anything', valueTypes.json()),
    'a/maybe': stepChannel('a number or nothing', valueTypes.nullable(valueTypes.real())),
    'a/sizes': stepChannel('the sizes of the groups', valueTypes.list(valueTypes.integer())),
    'a/shape': stepChannel('what was drawn', valueTypes.record({ kind: valueTypes.text() })),
  }
  const written: readonly (readonly [unknown, number | null, readonly number[], { kind: string }])[] = [
    [5, 2.5, [], { kind: 'scene' }],
    [true, null, [3, 1], { kind: 'line' }],
  ]
  const write = (ctx: Parameters<typeof channelWriter>[0], t: number): void => {
    const to = channelWriter(ctx, table)
    const [json, maybe, sizes, shape] = written[t] as (typeof written)[number]
    to('a/json', () => json as never)
    to('a/maybe', () => maybe)
    to('a/sizes', () => [...sizes])
    to('a/shape', () => shape)
  }
  const check = (run: Run): void => {
    expect(run.events.filter((e) => e.type === 'metric' || e.type === 'tensor' || e.type === 'frame')).toEqual([])
    expect(readChannel(run, table, 'a/json').values).toEqual([5, true])
    expect(readChannel(run, table, 'a/maybe').values).toEqual([2.5, null])
    expect(readChannel(run, table, 'a/sizes').values).toEqual([[], [3, 1]])
    expect(readChannel(run, table, 'a/shape').values).toEqual([{ kind: 'scene' }, { kind: 'line' }])
  }

  it('records them as messages, with no contract to say so', () => {
    const rec = recorder()
    const run = startRun(rec, { name: 'x', seed: 0, config: {}, policy: policies.debug })
    for (const t of [0, 1]) write(defaultLogContext(run, t), t)
    check({ schema: 'omai.run/1', events: rec.events })
  })

  it('records them the same through a subscription to the contract', () => {
    const resolved = resolve(channelSources(table), channelLogs(table, 'all', 'x'))
    const rec = recorder()
    const sched = scheduler(resolved)
    const run = startRun(gated(rec, resolved, sched), { name: 'x', seed: 0, config: {}, policy: resolved.policy })
    for (const t of [0, 1]) write(logContext(run, resolved, sched, t, { stop: () => {} }), t)
    check({ schema: 'omai.run/1', events: rec.events })
  })
})

describe('channelSchema: the schema of a run, derived from its table', () => {
  const solver = {
    objective: stepChannels.real('the loss', 'lower', 'objective'),
    evaluations: stepChannels.integer('the evaluations so far', undefined, 'evaluations'),
    time: withUnit('s', stepChannels.real('the time')),
    weights: withRole('param', stepChannels.float64('the weights', 'features')),
    pair: stepChannel('the pair', valueTypes.record({ i: valueTypes.integer('the row') })),
  }

  it('is the schema of the contract the table gives, in the order of the table', () => {
    const schema = channelSchema(solver)
    expect(schema).toEqual({ ...contractSchema(channelSources(solver)), episodes: false, frames: false })
    expect(Object.keys(schema.metrics)).toEqual(['objective', 'evaluations', 'time'])
    expect(schema.metrics['objective']).toEqual({ description: 'the loss', direction: 'lower', quantity: 'objective' })
    expect(schema.metrics['time']).toEqual({ description: 'the time', unit: 's' })
    expect(schema.tensors['weights']).toEqual({ role: 'param', description: 'the weights', shape: ['features'] })
    expect(schema.messages['pair']).toEqual({ description: 'the pair', payload: { i: 'the row' } })
  })

  it('leaves out what a configuration does not write, and says whether it emits episodes and frames', () => {
    const schema = channelSchema(solver, { omit: ['objective', 'pair'], frames: true })
    expect(Object.keys(schema.metrics)).toEqual(['evaluations', 'time'])
    expect(schema.messages).toEqual({})
    expect([schema.episodes, schema.frames]).toEqual([false, true])
  })

  it('puts a table under a prefix with the same declarations', () => {
    const under = prefixChannels('solver', solver)
    expect(Object.keys(under)).toEqual([
      'solver/objective',
      'solver/evaluations',
      'solver/time',
      'solver/weights',
      'solver/pair',
    ])
    expect(under['solver/weights']).toBe(solver.weights)
  })
})
