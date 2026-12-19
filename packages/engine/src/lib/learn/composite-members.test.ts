/**
 * Composites keep their members' observables: a model given `withObservables` brings what it switched on into every fit a
 * composite makes of it (a fold, a candidate, a step of a pipeline, a model of an ensemble); a model without it brings its
 * run and end only; and `members: 'off'` on the composite keeps nothing of them.
 */

import { describe, expect, it } from 'vitest'
import { baggingClassifier, stackingClassifier } from '../ensembles/index.ts'
import { mlpClassifier } from '../networks/index.ts'
import { key } from '../random/index.ts'
import { type Recorder, recorder, type TraceEvent } from '../trace/index.ts'
import { pipeline } from './compose.ts'
import { crossValidate } from './model-selection/cross-validation.ts'
import { gridSearchCV } from './model-selection/search.ts'
import { standardScaler } from './preprocessing/index.ts'

const data = {
  x: [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
    [0.1, 0.2],
    [0.9, 0.8],
    [0.2, 0.9],
    [0.8, 0.1],
    [0.5, 0.5],
    [0.3, 0.3],
    [0.7, 0.7],
    [0.4, 0.6],
  ],
  y: [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1],
}
const plain = mlpClassifier({ hidden: [4], epochs: 2, batchSize: 6 })
const watched = plain.withObservables({ fit: { 'train/loss': true } })

/** What each run of the member's name holds, by event type (`metric:<name>`), in the order the runs began. */
function memberRuns(events: readonly TraceEvent[], name = 'mlp-classifier'): Record<string, number>[] {
  const ids = events.flatMap((e) => (e.type === 'run' && e.name === name ? [e.runId] : []))
  return ids.map((id) => {
    const out: Record<string, number> = {}
    for (const e of events) {
      if (e.runId !== id) continue
      const t = e.type === 'metric' ? `metric:${e.name}` : e.type
      out[t] = (out[t] ?? 0) + 1
    }
    return out
  })
}

/** Every composite, run under a caller's tape: a function of the member that returns the tape's events. */
const composites: Readonly<Record<string, (member: typeof plain) => readonly TraceEvent[]>> = {
  crossValidate: (member) => {
    const rec = recorder()
    crossValidate(member, data, { cv: 2, key: key(0), tracer: rec })
    return rec.events
  },
  gridSearchCV: (member) => {
    const rec = recorder()
    gridSearchCV(member, { learningRate: [0.01, 0.1] }, data, { cv: 2, key: key(0), tracer: rec, refit: false })
    return rec.events
  },
  pipeline: (member) =>
    pipeline([
      ['scale', standardScaler()],
      ['net', member],
    ]).fit(data, { key: key(0) }).run.events,
  bagging: (member) => baggingClassifier({ estimator: member, nEstimators: 2 }).fit(data, { key: key(0) }).run.events,
  stacking: (member) =>
    stackingClassifier({ estimators: [['net', member]], cv: 2 }).fit(data, { key: key(0) }).run.events,
}

describe('the members of a composite', () => {
  it.each(Object.entries(composites))('of %s carry the curves their model switched on', (_name, run) => {
    const runs = memberRuns(run(watched))
    expect(runs.length).toBeGreaterThan(0)
    for (const r of runs) expect(r['metric:train/loss'] ?? 0).toBeGreaterThan(0)
  })

  it.each(Object.entries(composites))('of %s carry their run and end only, by default', (_name, run) => {
    const runs = memberRuns(run(plain))
    expect(runs.length).toBeGreaterThan(0)
    for (const r of runs) expect(r).toEqual({ run: 1, end: 1 })
  })

  it("are off the composite's tape with members: 'off', and its own records stay", () => {
    const rec: Recorder = recorder()
    const r = crossValidate(watched, data, { cv: 2, key: key(0), tracer: rec, members: 'off' })
    expect(memberRuns(rec.events)).toEqual([])
    expect(rec.events.filter((e) => e.type === 'metric' && e.name === 'cv/testScore').length).toBe(2)
    expect(r.testScores['score']?.length).toBe(2)
    const bag = baggingClassifier({ estimator: watched, nEstimators: 2 }).fit(data, { key: key(0), members: 'off' })
    expect(memberRuns(bag.run.events)).toEqual([])
  })
})
