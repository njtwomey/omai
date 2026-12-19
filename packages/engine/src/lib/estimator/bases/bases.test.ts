// The estimator bases build the algorithm of a fit once (the contract and the session read the same instance). Whatever the base, a
// fit, a fit with every path logged, a live session (stepped, read at an earlier step, forked, and without a past) and the fitted
// value at a step must tell one story: the same parameters at the end, the same state at a step however it is reached, a fork
// that goes on as its parent does.

import { describe, expect, it } from 'vitest'
import { classificationSet, regressionSet } from '../../../testing/supervised.ts'
import { qLearning } from '../../agents/index.ts'
import type { Json } from '../../base/index.ts'
import { kMeans } from '../../cluster/index.ts'
import { randomForestClassifier } from '../../ensembles/index.ts'
import { gam } from '../../gam/index.ts'
import { gpRegression } from '../../gp/index.ts'
import { defineAgentMethod } from '../../learn/bases/agent.ts'
import { race, sweep } from '../../learn/bases/sweep.ts'
import { mlpClassifier } from '../../learn/mlp.ts'
import { key } from '../../random/index.ts'
import { choice, dict, real } from '../../space/index.ts'
import { svc } from '../../svm/index.ts'
import { Log, runAlgorithm, session, stateToJson } from '../../trace/index.ts'
import { decisionTreeClassifier } from '../../trees/index.ts'
import type { FitOptions, FittedFacts, LearnData, Verbs } from '../estimator.ts'
import type { IterativeEstimator, IterativeSession } from './iterative.ts'

/** The JSON of a value with typed arrays as arrays, the sign of zero kept and non-finite numbers as strings. */
function exact(x: unknown): string {
  return JSON.stringify(x, (_k, v: unknown) => {
    if (ArrayBuffer.isView(v) && !(v instanceof DataView))
      return { $typed: v.constructor.name, values: Array.from(v as unknown as ArrayLike<number>) }
    if (typeof v === 'number') {
      if (Object.is(v, -0)) return '-0'
      if (!Number.isFinite(v)) return String(v)
    }
    return v
  })
}

/** A state as the engine encodes it, which reaches tensors, typed arrays and keys. */
const encoded = (state: unknown): string => exact(stateToJson(state))

/** The relations of the table for an estimator of the iterative or trainer base. */
function checkBase<H extends object, S, P extends Json, V extends Verbs & FittedFacts, K extends string>(
  est: Pick<IterativeEstimator<H, S, P, V, K>, 'fit' | 'session'>,
  data: LearnData,
  seed: number,
): void {
  const k = key(seed)
  const options: FitOptions = { key: k }
  const fitted = est.fit(data, options)
  const all = est.fit(data, { key: k, logs: 'all' } as FitOptions)
  expect(exact(all.params), 'logging every path leaves the fit alone').toBe(exact(fitted.params))
  const live: IterativeSession<S, P, V, never> = est.session(data, { key: k, logs: 'all' } as never) as never
  live.advance({ steps: 4 })
  const at2 = encoded(live.stateAt(2))
  live.advance()
  expect(encoded(live.stateAt(2)), 'an earlier step reads the same after the run has moved on').toBe(at2)
  expect(exact(live.fittedAt(live.t).params), 'the session run to its end is the fit').toBe(exact(fitted.params))
  const mid = Math.max(1, Math.floor(live.t / 2))
  const early = exact(live.fittedAt(mid).params)
  expect(exact(live.fittedAt(mid).params)).toBe(early)
  const from = Math.max(1, Math.floor(live.t / 3))
  const fork = live.fork(from)
  expect(encoded(fork.state), 'a fork starts from the state of its step').toBe(encoded(live.stateAt(from)))
  fork.advance({ steps: 3 })
  expect(encoded(fork.state), 'a fork goes on as its parent did').toBe(
    encoded(live.stateAt(Math.min(from + 3, live.t))),
  )
  const bare = est.session(data, { key: k, mode: 'eager', past: false } as never) as unknown as IterativeSession<
    S,
    P,
    V,
    never
  >
  expect(exact(bare.fittedAt(bare.t).params), 'a session without a past ends at the fit').toBe(exact(fitted.params))
  const seek = Math.min(3, bare.t)
  expect(encoded(bare.stateAt(seek)), 'and replays the state of a step').toBe(encoded(live.stateAt(seek)))
}

const moons = classificationSet('moons', { n: 36, noise: 0.3 }, 1)
const sine = regressionSet('sineCurve', { n: 30 }, 2)
const blobs: LearnData = { x: classificationSet('blobs', { n: 40 }, 3).x }

/** Q-learning on the grid world through the agent base: a train, a live session read at a step, and a fork. */
const grid = defineAgentMethod<
  { readonly alpha: number },
  ReturnType<ReturnType<typeof qLearning>['init']>,
  number,
  number
>({
  name: 'q-learning/grid-world',
  defaults: { alpha: 0.3 },
  hyperSpace: (h) => dict({ alpha: real(0.01, 1, { default: h.alpha, log: true }) }),
  environment: () => ({ id: 'gridWorld', options: { slip: 0.1 } }),
  agent: (env, h) => qLearning(env, { alpha: h.alpha, gamma: 0.95, epsilon: 0.2 }),
  schedule: () => ({ episodes: 24, maxEpisodeSteps: 30, evalEvery: 8, evalEpisodes: 3 }),
  grid: () => ({ shape: [3, 4], actionNames: ['up', 'right', 'down', 'left'] }),
})

describe('the bases build once and change nothing', () => {
  it.each([
    ['svc', () => checkBase(svc, moons, 1)],
    ['kMeans', () => checkBase(kMeans.with({ nClusters: 3, nInit: 1 }), blobs, 2)],
    ['gam', () => checkBase(gam, sine, 3)],
    ['gpRegression', () => checkBase(gpRegression, sine, 4)],
    ['decisionTree', () => checkBase(decisionTreeClassifier(), moons, 5)],
    ['randomForest', () => checkBase(randomForestClassifier({ nEstimators: 5 }), moons, 6)],
    ['mlp', () => checkBase(mlpClassifier({ hidden: [6], epochs: 3, batchSize: 12 }), moons, 7)],
  ])('%s: fit, live session, seek, fork and replay tell one story', (_name, check) => {
    check()
  })

  it('the agent base: a live session read at a step and forked goes on as it did', () => {
    const k = key(8)
    const logs = { 'episode/return': Log(), 'agent/tdError': Log({ every: 5 }), 'eval/return': Log() }
    const live = grid.session({ key: k, logs })
    live.advance({ steps: 40 })
    const at20 = encoded(live.agentAt(20))
    const fork = live.fork(25)
    fork.advance({ steps: 20 })
    live.advance({ steps: 5 })
    expect(encoded(live.agentAt(20))).toBe(at20)
    expect(encoded(fork.state)).toBe(encoded(live.stateAt(45)))
    const trained = grid.train({ key: k })
    expect(trained.lengths.length).toBeGreaterThan(0)
  })

  it('a sweep and a race run the same inner method as several sessions', () => {
    const inner = kMeans.method(blobs)
    const study = sweep({
      method: inner,
      vary: dict({ nClusters: choice([2, 3, 4]) }),
      metrics: ['solver/inertia'],
      steps: 12,
    })
    const done = runAlgorithm(study, { key: key(9), maxSteps: 3 })
    expect(done.steps).toBe(3)
    const again = runAlgorithm(study, { key: key(9), maxSteps: 3 })
    expect(encoded(again.state)).toBe(encoded(done.state))
    const racing = race(inner, { two: { nClusters: 2 }, four: { nClusters: 4 } })
    const live = session(racing, { key: key(10), steps: 12, logs: 'all' })
    live.advance()
    expect(live.t).toBeGreaterThan(0)
    const other = session(racing, { key: key(10), steps: 12, logs: 'all' })
    other.advance()
    expect(encoded(live.stateAt(2))).toBe(encoded(other.stateAt(2)))
  })
})
