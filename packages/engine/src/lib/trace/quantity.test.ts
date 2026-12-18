import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { dict } from '../space/index.ts'
import { type Algorithm, runAlgorithm } from './algorithm.ts'
import { contractSchema, scalar } from './contract.ts'
import { type Run, type RunEvent, RunSchema, TraceEventSchema } from './events.ts'
import { metricSeries, metricsOfQuantity } from './query.ts'
import { channels, type MetricQuantity, schemaToJson, type TraceSchema } from './schema.ts'
import { defineMethod, session } from './session.ts'
import { recorder } from './tracer.ts'

const schema: TraceSchema = channels({
  metrics: {
    loss: { description: 'the loss', direction: 'lower', quantity: 'objective' },
    size: { description: 'the size of the state', quantity: 'stationarity' },
    note: { description: 'a number that is none of the quantities' },
  },
})

/** Halves its state from 8 until it is below one, logging a loss, a size and a plain note. */
const halving: Algorithm<number> = {
  name: 'halving',
  config: {},
  init: () => 8,
  step: (x) => x / 2,
  done: (x) => (x < 1 ? 'converged' : undefined),
  schema,
  observe: (x) => ({ metrics: { loss: x * x, size: x, note: 0 } }),
}

const runEventOf = (run: Run): RunEvent => run.events.find((e): e is RunEvent => e.type === 'run') as RunEvent

const tape = (): Run => {
  const rec = recorder()
  runAlgorithm(halving, { seed: 0, maxSteps: 10, tracer: rec })
  return rec.run()
}

describe('the quantity of a metric', () => {
  it('reaches the run event with the schema, and the lookup finds the names from a schema, a run event or a run', () => {
    const run = tape()
    const declared = (runEventOf(run).channels as { metrics: Record<string, { quantity?: string }> }).metrics
    expect(declared['loss']?.quantity).toBe('objective')
    expect(declared['size']?.quantity).toBe('stationarity')
    expect('quantity' in (declared['note'] ?? {})).toBe(false)
    for (const source of [schema, runEventOf(run), run]) {
      expect(metricsOfQuantity(source, 'objective')).toEqual(['loss'])
      expect(metricsOfQuantity(source, 'stationarity')).toEqual(['size'])
      expect(metricsOfQuantity(source, 'evidence')).toEqual([])
    }
  })

  it('changes no value on the tape: the tagged names are the names the metrics are logged under', () => {
    const run = tape()
    const [loss] = metricsOfQuantity(run, 'objective')
    const [size] = metricsOfQuantity(run, 'stationarity')
    const sizes = metricSeries(run, size as string).values
    expect(sizes.length).toBeGreaterThan(1)
    expect(metricSeries(run, loss as string).values).toEqual(sizes.map((v) => v * v))
  })

  it('lists every name that carries the quantity, in the order they were declared', () => {
    const two = channels({
      metrics: {
        loss: { description: 'the loss', quantity: 'objective' },
        other: { description: 'something else' },
        cost: { description: 'the same objective as a cost', quantity: 'objective' },
      },
    })
    expect(metricsOfQuantity(two, 'objective')).toEqual(['loss', 'cost'])
  })

  it('comes from a contract scalar, into the schema and into the run event of a session', () => {
    const contract = {
      'count/loss': scalar({ direction: 'lower', quantity: 'objective' }),
      'count/size': scalar({ quantity: 'stationarity' }),
      'count/note': scalar(),
    }
    const fromContract = contractSchema(contract)
    expect(fromContract.metrics['count/loss']).toMatchObject({ quantity: 'objective', direction: 'lower' })
    expect('quantity' in (fromContract.metrics['count/note'] ?? {})).toBe(false)
    expect(metricsOfQuantity(fromContract, 'stationarity')).toEqual(['count/size'])

    const method = defineMethod<number, Record<string, never>>({
      name: 'count',
      config: dict({}),
      make: () => ({
        name: 'count',
        config: {},
        init: () => 0,
        step: (s, ctx) => {
          ctx.log('count/loss', 10 - s)
          ctx.log('count/size', s)
          ctx.log('count/note', 0)
          return s + 1
        },
        done: (s) => (s >= 4 ? 'converged' : undefined),
      }),
      contract,
    })
    const run = session(method, { mode: 'eager', steps: 10, logs: 'all' }).run()
    expect(metricsOfQuantity(run, 'objective')).toEqual(['count/loss'])
    expect(metricsOfQuantity(run, 'stationarity')).toEqual(['count/size'])
    expect(metricSeries(run, 'count/loss').values.length).toBeGreaterThan(0)
  })

  it('survives a trip through JSON and the event schema unchanged', () => {
    const run = tape()
    expect(RunSchema.parse(JSON.parse(JSON.stringify(run)))).toEqual(run)
    const event = runEventOf(run)
    expect(TraceEventSchema.parse(event)).toEqual(event)
  })
})

describe('tapes recorded before quantities existed', () => {
  const withoutQuantities = (run: Run): Run =>
    RunSchema.parse(JSON.parse(JSON.stringify(run).replace(/,"quantity":"[a-z]+"/g, '')))

  it('validate, and the lookup returns nothing for them', () => {
    const old = withoutQuantities(tape())
    expect(JSON.stringify(old)).not.toContain('quantity')
    expect(old.events.length).toBe(tape().events.length)
    for (const q of ['objective', 'stationarity', 'step', 'change', 'evaluations', 'evidence'] as const)
      expect(metricsOfQuantity(old, q)).toEqual([])
    expect(metricsOfQuantity(runEventOf(old), 'objective')).toEqual([])
  })

  it('a run event with no channels, or channels that are not a schema, has no names', () => {
    const base: RunEvent = { type: 'run', runId: 'r', name: 'n', seed: null, version: 'v', config: {} }
    expect(metricsOfQuantity(base, 'objective')).toEqual([])
    for (const channelsJson of [[1], 'x', { metrics: 3 }, { metrics: { loss: 1 } }, { metrics: { loss: [] } }])
      expect(metricsOfQuantity({ ...base, channels: channelsJson }, 'objective')).toEqual([])
  })
})

describe('the lookup on a run of several runs', () => {
  const event = (runId: string, name: string, parent?: string): RunEvent => ({
    type: 'run',
    runId,
    name: 'n',
    seed: null,
    version: 'v',
    config: {},
    ...(parent === undefined ? {} : { parent }),
    channels: schemaToJson(channels({ metrics: { [name]: { description: 'd', quantity: 'objective' } } })),
  })
  const several: Run = {
    schema: 'omai.run/1',
    events: [event('outer', 'loss'), event('outer/inner', 'cost', 'outer'), event('other', 'loss')],
  }

  it('reads the runs a caller started, or the one asked for', () => {
    expect(metricsOfQuantity(several, 'objective')).toEqual(['loss'])
    expect(metricsOfQuantity(several, 'objective', 'outer/inner')).toEqual(['cost'])
    expect(metricsOfQuantity(several, 'objective', 'outer')).toEqual(['loss'])
    expect(metricsOfQuantity(several, 'objective', 'nobody')).toEqual([])
  })
})

describe('the closed set', () => {
  // Every member of the type is a key here, so adding a quantity fails to compile until it is listed, and the test
  // below then fails until the vocabulary in docs/observability/README.md names it.
  const set: Record<MetricQuantity, true> = {
    objective: true,
    stationarity: true,
    step: true,
    change: true,
    evaluations: true,
    evidence: true,
    gap: true,
    residual: true,
    invariant: true,
    progress: true,
  }

  it('is the vocabulary the observability checklist names', () => {
    const readme = readFileSync(new URL('../../../../../docs/observability/README.md', import.meta.url), 'utf8')
    const start = readme.indexOf('### 2.8 ')
    expect(start).toBeGreaterThan(0)
    const next = readme.indexOf('\n## ', start)
    const section = readme.slice(start, next < 0 ? undefined : next)
    for (const q of Object.keys(set)) expect(section).toContain(`\`${q}\``)
  })
})
