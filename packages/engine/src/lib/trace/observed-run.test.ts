import { describe, expect, it } from 'vitest'
import { type Algorithm, runAlgorithm } from './algorithm.ts'
import { channelSources } from './channels.ts'
import { Log } from './contract.ts'
import { observedRun } from './observed-run.ts'
import { policies, tracePolicy } from './policy.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  type Stepped,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from './shapes.ts'
import { type Recorder, recorder } from './tracer.ts'

interface Count {
  readonly n: CountSteps
  readonly x: TensorSteps
}

const table: ChannelTable<Count> = {
  n: stepChannels.integer('the count'),
  x: stepChannels.float64('the count and its square', 'two'),
}

const count: Algorithm<number, keyof Count> = {
  name: 'count',
  config: {},
  init: () => 0,
  step: (s, ctx) => {
    ctx.log('n', s)
    ctx.log('x', [s, s * s])
    return s + 1
  },
}

const stepsOf = (series: Stepped<unknown>): number[] => Array.from(series.steps.data)

describe('observedRun', () => {
  it('thins a series as its Log says', () => {
    const out = observedRun(count, table, { n: Log({ every: 2 }), x: Log({ keep: 'last' }) }, { maxSteps: 5 })
    expect([stepsOf(out.observed.n), stepsOf(out.observed.x)]).toEqual([[0, 2, 4], [4]])
    expect(Array.from(out.observed.x.values[0]?.data ?? [])).toEqual([4, 16])
  })

  it('throws on a chosen channel that the policy of the caller leaves out', () => {
    // The standard policy takes parameters and gradients; a tensor logged in a bare run is an output.
    const out = observedRun(count, table, 'all', { maxSteps: 3, tracer: recorder(), policy: policies.standard })
    // In a bare run the policy's schedule (every 10 here) is for `observe`; what `ctx.log` writes is kept at every step.
    expect(stepsOf(out.observed.n)).toEqual([0, 1, 2])
    expect(() => out.observed.x).toThrow(/does not record it/)
    const none = observedRun(count, table, 'all', { maxSteps: 3, policy: tracePolicy({ metrics: false }) })
    expect(() => none.observed.n).toThrow(/does not record it/)
  })

  it('throws on a name the table does not have, when the types were passed by', () => {
    expect(() => observedRun(count, table, { m: true } as never, { maxSteps: 1 })).toThrow(/no channel 'm'/)
  })

  it('takes a channel with a name under a pattern', () => {
    type Sites = { readonly 'site/*': Stepped<readonly Readonly<Record<string, number>>[]> }
    const sites: ChannelTable<Sites> = { 'site/*': stepChannel('one per site', valueTypes.map(valueTypes.real())) }
    const two: Algorithm<number, keyof Sites> = {
      name: 'two',
      config: {},
      init: () => 0,
      step: (s, ctx) => {
        ctx.log('site/a', s)
        ctx.log('site/b', -s)
        return s + 1
      },
    }
    expect(channelSources(sites)['site/*'].kind).toBe('scalar')
    const out = observedRun(two, sites, 'all', { maxSteps: 2 })
    expect(out.observed['site/*'].values).toEqual([
      { a: 0, b: -0 },
      { a: 1, b: -1 },
    ])
  })

  it('writes what is reported once at the end, only when it is chosen or asked for', () => {
    type Total = { readonly n: CountSteps; readonly total: number; readonly other: number }
    const channels: ChannelTable<Total> = {
      n: stepChannels.integer('the count'),
      total: onceChannel('the sum of the counts', valueTypes.integer()),
      other: onceChannel('a second report', valueTypes.integer()),
    }
    let computed = 0
    const summing: Algorithm<number, keyof Total> = {
      name: 'summing',
      config: {},
      init: () => 0,
      step: (s, ctx) => {
        ctx.log('n', s)
        return s + 1
      },
      conclude: (s, ctx) => {
        if (ctx.wants('total')) computed++
        ctx.log('total', (s * (s - 1)) / 2)
        ctx.log('other', -1)
      },
    }
    const names = (tape: Recorder) => tape.events.flatMap((e) => (e.type === 'metric' ? [e.name] : []))
    const tape = recorder()
    const out = observedRun(summing, channels, { total: true }, { maxSteps: 4, tracer: tape })
    expect([out.observed.total, computed]).toEqual([6, 1])
    expect(names(tape)).toContain('total')
    expect(names(tape)).not.toContain('other')
    expect(tape.events.at(-1)?.type).toBe('end')
    // Not chosen: `conclude` is asked and finds nothing wanted.
    expect(observedRun(summing, channels, { n: true }, { maxSteps: 4 }).observed.n.values.shape).toEqual([4])
    expect(computed).toBe(1)
    // Nothing chosen: it is not called, and a bare run calls it only when asked to.
    const bare = recorder()
    observedRun(summing, channels, {}, { maxSteps: 4, tracer: bare })
    expect(names(bare)).not.toContain('total')
    const asked = recorder()
    runAlgorithm(summing, { maxSteps: 4, tracer: asked, conclude: (path) => path === 'other' })
    expect(names(asked)).toContain('other')
    expect(names(asked)).not.toContain('total')
  })

  it('ends and returns as runAlgorithm does', () => {
    const out = observedRun(count, table, 'all', { maxSteps: 4, seed: 7 })
    const plain = runAlgorithm(count, { maxSteps: 4, seed: 7 })
    expect([out.state, out.steps, out.status, out.runId]).toEqual([plain.state, plain.steps, plain.status, plain.runId])
  })
})
