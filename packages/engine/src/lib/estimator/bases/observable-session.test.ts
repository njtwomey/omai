/** A live session's model at a step says why it answers: `observed` up to that step, `query`, and it can be stopped. */

import { describe, expect, it } from 'vitest'
import { multinomial } from '../../linear/index.ts'
import { mlpClassifier } from '../../networks/mlp.ts'
import { key, normal } from '../../random/index.ts'
import { toArray, toFlat } from '../../tensor/index.ts'
import type { Config, Run, Session } from '../../trace/index.ts'
import { decisionTreeClassifier } from '../../trees/index.ts'
import { tapeUpTo } from './observed.ts'
import { extendSession, type SessionForkOptions } from './session-verbs.ts'

const x = toArray(normal(key(1), [40, 3])) as number[][]
const y = x.map(([a = 0, b = 0]) => (a + b > 0 ? 1 : 0))
const data = { x, y }
const rows = x.slice(0, 3)

describe('the tape up to a step', () => {
  const run = (events: readonly object[]): Run => ({ schema: 'omai.run/1', events: events as Run['events'] })
  const metric = (step: number): object => ({ type: 'metric', runId: 'r', step, name: 'm', value: step })
  const episode = (n: number): object => ({
    type: 'episode',
    runId: 'r',
    episode: n,
    return: 0,
    length: 1,
    terminated: true,
  })
  const tape = run([
    { type: 'run', runId: 'r', name: 'x', seed: 0, version: '0', config: {} },
    metric(0),
    metric(1),
    episode(0),
    metric(2),
    episode(1),
    { type: 'end', runId: 'r', status: 'completed', steps: 3, summary: {} },
  ])
  const shown = (t: number): string[] =>
    tapeUpTo(tape, t).events.map((e) =>
      e.type === 'metric' ? `metric ${e.step}` : e.type === 'episode' ? `episode ${e.episode}` : e.type,
    )

  it('drops the episodes and the end of a later step, and keeps the header', () => {
    expect(shown(1)).toEqual(['run', 'metric 0', 'metric 1', 'episode 0'])
    expect(shown(2)).toEqual(['run', 'metric 0', 'metric 1', 'episode 0', 'metric 2', 'episode 1'])
  })

  it('keeps the end of a run that had ended by then', () => {
    expect(shown(3)).toEqual(['run', 'metric 0', 'metric 1', 'episode 0', 'metric 2', 'episode 1', 'end'])
  })

  it('has no end in the tape of a session at an earlier step', () => {
    const s = multinomial({ alpha: 0.1 }).session(data, { key: key(2), mode: 'eager' })
    expect(s.run().events.at(-1)?.type).toBe('end')
    const before = tapeUpTo(s.run(), 1).events
    expect(before.some((e) => e.type === 'end')).toBe(false)
    expect(before.every((e) => !('step' in e) || e.step <= 1)).toBe(true)
  })
})

describe('a fork of a wrapped session', () => {
  it('hands what it was asked to the session it wraps, and wraps the fork', () => {
    const asked: unknown[] = []
    const inner: unknown = {
      fork: (_t: number, options: unknown): unknown => {
        asked.push(options)
        return inner
      },
    }
    const wrapped = extendSession(inner as Session<number, Config, string>, () => ({ extra: true }))
    const options: SessionForkOptions<number> = { seed: 4, inner: 'off', edit: (state) => state + 1 }
    const fork = wrapped.fork(2, options)
    expect(asked).toEqual([options])
    expect(asked[0]).toBe(options)
    expect(fork.extra).toBe(true)
  })
})

describe('the model at step t', () => {
  const model = multinomial({ alpha: 0.1 }).withObservables({
    fit: { 'solver/objective': true, 'solver/coefficients': true },
  })

  it('has the fit channels as they stood at that step', () => {
    const s = model.session(data, { key: key(2), mode: 'eager' })
    const whole = model.fit(data, { key: key(2) }).observed['solver/objective']
    const early = s.fittedAt(2).observed['solver/objective']
    expect(toFlat(early.steps).every((t) => t <= 2)).toBe(true)
    expect(toFlat(early.values)).toEqual(toFlat(whole.values).slice(0, toFlat(early.values).length))
    expect(toFlat(s.fittedAt(s.t).observed['solver/objective'].values)).toEqual(toFlat(whole.values))
  })

  it('answers queries with its predict channels switched on', () => {
    const s = multinomial({ alpha: 0.1 })
      .withObservables({ predict: { 'query/contributions': true } })
      .session(data, { key: key(2), mode: 'eager' })
    const then = s.fittedAt(1)
    const q = then.query(rows)
    expect(q.observed['query/contributions'].shape).toEqual([3, 3, 2])
    expect(toFlat(q.predicted)).toEqual(toFlat(then.predict(rows)))
    expect(then.withObservables({ predict: 'all' }).query(rows).observed['query/contributions']).toEqual(
      q.observed['query/contributions'],
    )
  })

  it('does so on a trainer, and on a fork from the fork’s tape', () => {
    const net = mlpClassifier({ hidden: [4], epochs: 4, batchSize: 20 }).withObservables({
      fit: { 'train/loss': true },
      predict: { 'query/activations': true },
    })
    const s = net.session(data, { key: key(2), mode: 'eager' })
    const then = s.fittedAt(3)
    expect(toFlat(then.observed['train/loss'].steps)).toEqual([0, 1, 2, 3])
    expect(then.query(rows).observed['query/activations'].values.shape).toEqual([3, 4])
    const fork = s.fork(2)
    fork.advance()
    expect(toFlat(fork.fittedAt(4).observed['train/loss'].steps)).toEqual([2, 3, 4])
  })

  it('records nothing more when nothing is switched on', () => {
    const s = multinomial({ alpha: 0.1 }).session(data, { key: key(2), mode: 'eager' })
    expect(Object.keys(s.fittedAt(1).observed)).toEqual([])
  })

  it('can be stopped, which writes what a stopped run reports', () => {
    const s = decisionTreeClassifier()
      .withObservables({ fit: { 'tree/search': true } })
      .session(data, { key: key(2) })
    s.advance({ steps: 1 })
    s.stop?.()
    expect(s.status).toBe('stopped')
    expect(toFlat(s.fittedAt(s.t).observed['tree/search'].rows).length).toBeGreaterThan(0)
  })
})
