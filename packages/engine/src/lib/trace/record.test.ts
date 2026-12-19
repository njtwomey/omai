import { describe, expect, it } from 'vitest'
import { dict } from '../space/index.ts'
import type { Algorithm } from './algorithm.ts'
import { runAlgorithm } from './algorithm.ts'
import { policies, tracePolicy } from './policy.ts'
import { runTree } from './query.ts'
import { channelRun, openRun } from './record.ts'
import { defineMethod, session } from './session.ts'
import { type ChannelTable, type RealSteps, stepChannels } from './shapes.ts'
import { recorder, startRun } from './tracer.ts'

const count: Algorithm<number> = { name: 'count', config: {}, init: () => 0, step: (s) => s + 1 }

describe('openRun', () => {
  it('opens a child of the caller’s run, a run on a tracer, or a silent run', () => {
    const rec = recorder()
    const outer = startRun(rec, { name: 'outer', seed: 0, config: {} })
    expect(openRun({ parent: outer }, { name: 'part', seed: null, config: {} }).runId).toBe('outer:0/part#1')
    expect(openRun({ tracer: rec }, { name: 'own', seed: 1, config: {} }).runId).toBe('own:1')
    expect(openRun({}, { name: 'quiet', seed: null, config: {} }).enabled).toBe(false)
  })
})

describe('channelRun', () => {
  const table: ChannelTable<{ 'fit/mean': RealSteps }> = { 'fit/mean': stepChannels.real('the mean') }

  it('always has its run and end, whatever is subscribed', () => {
    const run = channelRun('m/fit', table, 'off').end()
    expect(run.events.map((e) => e.type)).toEqual(['run', 'end'])
  })

  it('writes what is subscribed and ends with the status it is given', () => {
    const tape = channelRun('m/fit', table, 'all')
    tape.at(0)('fit/mean', () => 2)
    const run = tape.end('converged', 1, 'closed form')
    expect(run.events.at(-1)).toMatchObject({ type: 'end', status: 'converged', reason: 'closed form' })
  })

  it('ends failed with the error’s words', () => {
    const run = channelRun('m/fit', table, 'off').fail(new Error('no data'))
    expect(run.events.at(-1)).toMatchObject({ type: 'end', status: 'failed', reason: 'no data' })
  })

  it('under a parent: its own tape is a root run, the parent’s holds it as a child, renamed under the parent', () => {
    const rec = recorder()
    const outer = startRun(rec, { name: 'outer', seed: 0, config: {}, policy: policies.debug })
    const tape = channelRun('m/fit', table, 'all', { parent: outer })
    tape.at(0)('fit/mean', () => 2)
    runAlgorithm(count, { maxSteps: 2, parent: tape.handle })
    const own = tape.end()
    expect(own.events[0]).toMatchObject({ type: 'run', runId: 'm/fit:none' })
    expect('parent' in (own.events[0] as object)).toBe(false)
    const tree = runTree(rec.run())
    expect(tree.map((n) => n.run.runId)).toEqual(['outer:0'])
    const fit = tree[0]?.children[0]
    expect(fit?.run.runId).toBe('outer:0/m/fit#1')
    expect(fit?.children.map((c) => c.run.runId)).toEqual(['outer:0/m/fit#1/count#1'])
  })

  it('reaches no parent whose policy keeps no inner runs', () => {
    const rec = recorder()
    const outer = startRun(rec, { name: 'outer', seed: 0, config: {}, policy: tracePolicy({ inner: 'off' }) })
    channelRun('m/fit', table, 'all', { parent: outer }).end()
    expect(rec.events.map((e) => e.runId)).toEqual(['outer:0'])
  })
})

describe('a session under a parent', () => {
  const method = defineMethod({ name: 'count', config: dict({}), make: () => count, contract: {} })

  it('nests its run under the caller’s, keeps its own tape a root run, and drops its checkpoints there', () => {
    const rec = recorder()
    const outer = startRun(rec, { name: 'outer', seed: 0, config: {}, policy: policies.debug })
    const s = session(method, { steps: 3, mode: 'eager', parent: outer })
    expect(s.run().events.some((e) => e.type === 'checkpoint')).toBe(true)
    expect(rec.events.some((e) => e.type === 'checkpoint')).toBe(false)
    const [root] = runTree(rec.run())
    expect(root?.children.map((c) => [c.run.name, c.end?.status])).toEqual([['count', 'completed']])
    expect(runTree(s.run()).map((n) => n.run.parent)).toEqual([undefined])
  })

  it('does not nest its forks', () => {
    const rec = recorder()
    const outer = startRun(rec, { name: 'outer', seed: 0, config: {}, policy: policies.debug })
    const s = session(method, { steps: 3, mode: 'eager', parent: outer })
    s.fork(1).advance()
    expect(rec.events.filter((e) => e.type === 'run').length).toBe(2)
  })
})
