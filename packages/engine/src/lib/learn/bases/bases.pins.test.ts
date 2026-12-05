/**
 * The estimator bases build the algorithm of a fit once (the contract and the session read the same instance). That
 * changes nothing a fit returns. This table pins it: every case is run through the same steps (a fit, a fit with every
 * path logged, a live session stepped and read, a seek, the fitted value at an early step, a fork, and a session without
 * a past replayed) and each result (the fitted parameters, the tapes, the states, the exposition records) is reduced to
 * the SHA-256 of its JSON, with the sign of zero and non-finite numbers kept. The digests were taken from the code
 * before the change, so a changed bit anywhere shows as a different digest.
 */

import { createHash } from 'node:crypto'
import { describe, expect, it } from 'vitest'
import { bitExact } from '../../../testing/pins.ts'
import { classificationSet, regressionSet } from '../../../testing/supervised.ts'
import { qLearning } from '../../agents/index.ts'
import type { Json } from '../../base/index.ts'
import { kMeans } from '../../cluster/index.ts'
import { randomForestClassifier } from '../../ensembles/index.ts'
import { gam } from '../../gam/index.ts'
import { gpRegression } from '../../gp/index.ts'
import { key } from '../../random/index.ts'
import { choice, dict, real } from '../../space/index.ts'
import { svc } from '../../svm/index.ts'
import { Log, runAlgorithm, session, stateToJson } from '../../trace/index.ts'
import { decisionTreeClassifier } from '../../trees/index.ts'
import type { FitOptions, FittedFacts, LearnData, Verbs } from '../estimator.ts'
import { mlpClassifier } from '../mlp.ts'
import { defineAgentMethod } from './agent.ts'
import type { IterativeEstimator, IterativeSession } from './iterative.ts'
import { race, sweep } from './sweep.ts'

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

const digest = (x: unknown): string => createHash('sha256').update(exact(x)).digest('hex').slice(0, 24)

/** A state as the engine encodes it, which reaches tensors, typed arrays and keys. */
const encoded = (state: unknown): string => digest(stateToJson(state))

type Pins = Readonly<Record<string, string>>

/** Every step of the table for an estimator of the iterative or trainer base. */
function observe<H extends object, S, P extends Json, V extends Verbs & FittedFacts, K extends string>(
  est: Pick<IterativeEstimator<H, S, P, V, K>, 'fit' | 'session'>,
  data: LearnData,
  seed: number,
): Pins {
  const k = key(seed)
  const out: Record<string, string> = {}
  const options: FitOptions = { key: k }
  const fitted = est.fit(data, options)
  out['fit'] = digest({ params: fitted.params, run: fitted.run, exposition: fitted.exposition })
  const all = est.fit(data, { key: k, logs: 'all' } as FitOptions)
  out['fit/all'] = digest({ params: all.params, run: all.run })
  const live: IterativeSession<S, P, V, never> = est.session(data, { key: k, logs: 'all' } as never) as never
  live.advance({ steps: 4 })
  out['live/4'] = digest({ t: live.t, run: live.run(), state: encoded(live.state) })
  out['live/seek'] = encoded(live.stateAt(2))
  live.advance()
  const mid = Math.max(1, Math.floor(live.t / 2))
  out['live/end'] = digest({
    t: live.t,
    status: live.status,
    run: live.run(),
    state: encoded(live.state),
    fitted: live.fittedAt(live.t).params,
    early: live.fittedAt(mid).params,
    seek: encoded(live.stateAt(mid)),
  })
  const fork = live.fork(Math.max(1, Math.floor(live.t / 3)))
  fork.advance({ steps: 3 })
  out['fork'] = digest({ t: fork.t, run: fork.run(), state: encoded(fork.state) })
  const bare = est.session(data, { key: k, mode: 'eager', past: false } as never) as unknown as IterativeSession<
    S,
    P,
    V,
    never
  >
  out['replay'] = digest({
    run: bare.run(),
    seek: encoded(bare.stateAt(Math.min(3, bare.t))),
    fitted: bare.fittedAt(bare.t).params,
  })
  return out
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

function observeAgent(seed: number): Pins {
  const k = key(seed)
  const out: Record<string, string> = {}
  const trained = grid.train({ key: k })
  out['train'] = digest({
    status: trained.status,
    returns: trained.returns,
    lengths: trained.lengths,
    run: trained.run,
  })
  const logs = { 'episode/return': Log(), 'agent/tdError': Log({ every: 5 }), 'eval/return': Log() }
  const live = grid.session({ key: k, logs })
  live.advance({ steps: 40 })
  out['live/40'] = digest({ t: live.t, run: live.run(), state: encoded(live.state) })
  out['live/agentAt'] = encoded(live.agentAt(20))
  const fork = live.fork(25)
  fork.advance({ steps: 20 })
  out['fork'] = digest({ t: fork.t, run: fork.run(), state: encoded(fork.state) })
  return out
}

/** A sweep and a race over the method of an estimator, which run the same inner method as several sessions. */
function observeStudies(): Pins {
  const out: Record<string, string> = {}
  const inner = kMeans.method(blobs)
  const study = sweep({
    method: inner,
    vary: dict({ nClusters: choice([2, 3, 4]) }),
    metrics: ['solver/inertia'],
    steps: 12,
  })
  const done = runAlgorithm(study, { key: key(9), maxSteps: 3 })
  out['sweep'] = digest({ state: encoded(done.state), steps: done.steps })
  const racing = race(inner, { two: { nClusters: 2 }, four: { nClusters: 4 } })
  const live = session(racing, { key: key(10), steps: 12, logs: 'all' })
  live.advance()
  out['race'] = digest({ t: live.t, run: live.run(), state: encoded(live.state) })
  return out
}

// gam, gpRegression and mlp were retaken after the pairwise order of the tensor sums (TB-22, docs/perf/pairwise-summation.md): with the
// old kernels restored all nine cases pass with the hashes taken from the code before the change, so only the last bits of the sums moved.
const EXPECTED: Record<string, Pins> = {
  svc: {
    fit: 'be30809cf975bd7383a120e8',
    'fit/all': '437e6a30a06aec67b7c64205',
    'live/4': '8d060f67fa313dc8fc5ca3a5',
    'live/seek': 'aba2a652e390c82e4f77fb64',
    'live/end': '0a06b028d72a5a20582ecd61',
    fork: '0218024db675f2372ff78500',
    replay: 'b7ae139196eca49483fadf78',
  },
  kMeans: {
    fit: '6e4a043785c8501c5f58071c',
    'fit/all': '7926b862e74d6fa621f8eb47',
    'live/4': 'e73e1ea0543b6e09b73e39fe',
    'live/seek': '3751aee56e35c75b78f06292',
    'live/end': '883ddc948d61882e3d6a2bba',
    fork: '116bc224ce061a8b8a1f1f88',
    replay: 'ec8fc45a858cf156159cb69f',
  },
  gam: {
    fit: '9943f3b46c7baa0d06a329b4',
    'fit/all': 'b0be49840ac04849ab78d42a',
    'live/4': '1090a1e263c8e46316acb5e1',
    'live/seek': 'ead16b30bfbd7124d1fe6135',
    'live/end': '6797f5dfad3a35bb696efe00',
    fork: '628b3088586cc5ad5085825c',
    replay: 'cc5b1e1d50cffa34187112c8',
  },
  gpRegression: {
    fit: 'e2442b4b05c276d49d27c702',
    'fit/all': '423e097813fdb6cf3412facb',
    'live/4': 'bde945c9b8bc1ea5e4f13fd1',
    'live/seek': '26c3b512e71afa44e8915df3',
    'live/end': '1e2b3b9b7177ea180ccc00ce',
    fork: '12defbdfaf27ea0c4c34a8ac',
    replay: '1a2234608508812a288af3fc',
  },
  decisionTree: {
    fit: '9b28662367b4b6bff459e64d',
    'fit/all': 'e296ff18ebe4691000bb7589',
    'live/4': '43bfa23a5fe4234128f9deb5',
    'live/seek': '5de704263111f0892c1713f5',
    'live/end': '2a6bd08d973bf4fc7dad101d',
    fork: '53ba0b3f8d50e4a744794fe8',
    replay: '2965fb9ba96a60c400782dd4',
  },
  randomForest: {
    fit: 'be34ae9df6b28e0ececcdf48',
    'fit/all': '5b6188d7860fc6befd00acda',
    'live/4': '0459dce3eaab997d0ff8a67f',
    'live/seek': 'fc68400bcbeebcd95ec7e2b3',
    'live/end': '394ed50a8617360a749e12b4',
    fork: '44f33ecffe132a7e52d79d50',
    replay: '5c7c3767c9e1f32a2548b3e1',
  },
  mlp: {
    fit: '156fe9f02537f1b13adc2ebd',
    'fit/all': '7724b7e4258146101776cfbb',
    'live/4': '6ea99ff0e83471edc9b79ae8',
    'live/seek': '866c6741826af6caa3b085db',
    'live/end': 'd7f927f9761d58eb97296a64',
    fork: '65b200cdbfb1b50a9c88fe95',
    replay: '9904122fb2469435103b5a27',
  },
  agent: {
    train: 'ca6275a92417bbaf274d0b59',
    'live/40': '7c1bf7b81fb35c9ffab2acc7',
    'live/agentAt': '98da99bd9e9184a1486d5bbf',
    fork: 'f0341a9b24d353a299ee8ff3',
  },
  studies: {
    sweep: '47e49e84b25cd70fcdfc1031',
    race: 'd1ff2f800ec1a1861fae49f0',
  },
}

const cases: Record<string, () => Pins> = {
  svc: () => observe(svc, moons, 1),
  kMeans: () => observe(kMeans.with({ nClusters: 3, nInit: 3 }), blobs, 2),
  gam: () => observe(gam, sine, 3),
  gpRegression: () => observe(gpRegression, sine, 4),
  decisionTree: () => observe(decisionTreeClassifier(), moons, 5),
  randomForest: () => observe(randomForestClassifier({ nEstimators: 5 }), moons, 6),
  mlp: () => observe(mlpClassifier({ hidden: [6], epochs: 3, batchSize: 12 }), moons, 7),
  agent: () => observeAgent(8),
  studies: () => observeStudies(),
}

describe.skipIf(!bitExact)('the bases build once and change nothing', () => {
  for (const [name, run] of Object.entries(cases)) {
    it(name, () => {
      expect(run()).toEqual(EXPECTED[name])
    })
  }
})
