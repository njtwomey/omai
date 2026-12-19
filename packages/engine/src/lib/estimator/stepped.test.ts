import { describe, expect, it } from 'vitest'
import { huberWeight, mEstimatorScatterEstimator, tylerScatterEstimator } from '../covariance/index.ts'
import { normal } from '../dists/index.ts'
import { hyperbolicEmbedding, node2vec } from '../embedding/index.ts'
import { adjacencyMatrix, graph } from '../graph/index.ts'
import { fRegression, selectKBest } from '../learn/feature-selection.ts'
import { sequentialFeatureSelector, stabilitySelection } from '../learn/feature-selection-wrappers.ts'
import { nceEstimator, rankingNceEstimator } from '../learn/noise-contrastive.ts'
import { iterativeImputer } from '../learn/preprocessing/imputation.ts'
import { attributeClassifier } from '../learn/zero-shot.ts'
import { linearModel } from '../linear/index.ts'
import { key } from '../random/index.ts'
import { randomSurvivalForest } from '../survival/index.ts'
import { add, arange, cos, div, equal, mod, mul, neg, sin, square, stack, type Value, where } from '../tensor/index.ts'
import { recorder, runAlgorithm, startRun, tracePolicy } from '../trace/index.ts'
import { steppedEstimator } from './stepped.ts'

const i = arange(30)
const columns = [div(i, 10), sin(mul(i, 7)), div(mod(mul(i, 13), 7), 3), cos(mul(i, 3))]
const regression = { x: stack(columns, 1), y: add(div(i, 10), mul(cos(mul(i, 3)), 0.5)) }
const holes = stack(
  columns.map((c, j) => where(equal(mod(add(mul(i, 3), j), 11), 0), Number.NaN, c)),
  1,
)
const survival = { x: regression.x, time: add(mod(mul(i, 7), 13), 1), event: where(equal(mod(i, 3), 0), 0, 1) }
const series = { x: mul(sin(mul(i, 2.3)), 1.2) }
const noise = {
  logModel: (theta: Value, v: Parameters<typeof square>[0]): Value => mul(neg(square(v)), mul(theta, 0.5)),
  theta0: [1],
  noise: normal(0, 2),
}
const classes = {
  x: [
    [0, 0],
    [0.1, 0],
    [3, 0],
    [3.1, 0.2],
    [0, 3],
    [0.2, 3.1],
  ],
  y: [0, 0, 1, 1, 2, 2],
}
const attributes = [
  [0, 0],
  [1, 0],
  [0, 1],
]
const ring = adjacencyMatrix(
  graph([
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 0],
  ]),
)
const isA = [
  [1, 0],
  [2, 0],
  [3, 1],
  [4, 1],
  [5, 2],
  [6, 2],
]

interface Both {
  fit(data: never, options?: { key?: ReturnType<typeof key> }): { readonly params: unknown }
  session(
    data: never,
    options?: { key?: ReturnType<typeof key> },
  ): {
    readonly t: number
    advance(): unknown
    fork(t: number): { readonly t: number; advance(): unknown; fittedAt(t: number): { readonly params: unknown } }
    fittedAt(t: number): { readonly params: unknown }
  }
}

interface Recording {
  readonly channels: { readonly fit: Readonly<Record<string, unknown>> }
  withObservables(choices: { readonly fit: 'all' }): Recording
  session(data: never): { advance(): unknown; run(): { readonly events: readonly object[] } }
}

const table: readonly (readonly [string, unknown, unknown])[] = [
  ['tylerScatterEstimator', tylerScatterEstimator(), regression],
  ['mEstimatorScatterEstimator', mEstimatorScatterEstimator({ weight: huberWeight(2) }), regression],
  ['node2vec', node2vec({ dimension: 3, walksPerNode: 2, length: 6, window: 2, epochs: 2 }), { x: ring }],
  ['hyperbolicEmbedding', hyperbolicEmbedding({ dimension: 2, epochs: 4, rate: 0.1, negatives: 2 }), { x: isA }],
  ['nceEstimator', nceEstimator(noise), series],
  ['rankingNceEstimator', rankingNceEstimator(noise), series],
  [
    'attributeClassifier',
    attributeClassifier({ attributes, estimator: linearModel({ family: 'binomial', alpha: 0.01 }) }),
    classes,
  ],
  [
    'sequentialFeatureSelector',
    sequentialFeatureSelector({ estimator: linearModel(), nFeaturesToSelect: 2, cv: 3 }),
    regression,
  ],
  [
    'stabilitySelection',
    stabilitySelection({ estimator: selectKBest({ scoreFunc: fRegression, k: 2 }), nSubsamples: 5 }),
    regression,
  ],
  ['iterativeImputer', iterativeImputer({ imputationOrder: 'random', nNearestFeatures: 2 }), { x: holes }],
  ['randomSurvivalForest', randomSurvivalForest({ trees: 4, minLeaf: 3 }), survival],
]

const json = (v: unknown): string => JSON.stringify(v)

describe('the sessions of the methods that had none', () => {
  it.each(table)('%s: a session ends where fit ends, and so does a fork from its middle', (_name, estimator, data) => {
    const e = estimator as Both
    for (const options of [{}, { key: key(7) }]) {
      const fitted = json(e.fit(data as never, options).params)
      const session = e.session(data as never, options)
      session.advance()
      expect(session.t).toBeGreaterThan(0)
      expect(json(session.fittedAt(session.t).params)).toBe(fitted)
      const fork = session.fork(Math.floor(session.t / 2))
      fork.advance()
      expect(json(fork.fittedAt(fork.t).params)).toBe(fitted)
    }
  })
})

describe('the channels of a session', () => {
  it.each(table)(
    '%s: nothing switched on records no channel, and all on records the fit channels',
    (_name, estimator, data) => {
      const e = estimator as unknown as Recording
      const names = Object.keys(e.channels.fit).filter((n) => n !== 'timing')
      const recorded = (model: Recording): string[] => {
        const session = model.session(data as never)
        session.advance()
        const paths = new Set(session.run().events.flatMap((ev) => ('name' in ev ? [ev.name] : [])))
        return names.filter((n) => paths.has(n) || paths.has(n.replace(/^solver\//, '')))
      }
      expect(recorded(e)).toEqual([])
      expect(recorded(e.withObservables({ fit: 'all' }))).toEqual(names)
    },
  )
})

describe('steppedEstimator', () => {
  it('keeps the inner runs of a step off the session tape, so that a fork finds its own checkpoints', () => {
    const inner = {
      name: 'inner',
      config: {},
      init: () => 1000,
      step: (s: number) => s + 1,
      done: (s: number) => (s >= 1003 ? ('completed' as const) : undefined),
      serialise: (s: number) => s,
      deserialise: (j: unknown) => j as number,
    }
    const outer = steppedEstimator(
      {
        name: 'counting',
        kind: 'transformer' as const,
        defaults: {},
        update: {},
        space: {} as never,
        inputs: {},
        params: {} as never,
        channels: { fit: {}, predict: {} },
        fit: (): never => {
          throw new Error('unused')
        },
        revive: (n: number) => ({ n }),
      } as never,
      {
        open: () => ({
          algorithm: {
            name: 'counting',
            config: {},
            init: () => 0,
            step: (n: number, ctx) => {
              runAlgorithm(inner, {
                parent: ctx.run,
                key: key(1),
                maxSteps: 10,
                policy: tracePolicy({ checkpoints: true, checkpointInterval: 1 }),
              })
              return n + 1
            },
            done: (n: number) => (n >= 4 ? ('completed' as const) : undefined),
          },
          params: (n: number) => n,
          observe: () => ({}),
        }),
      },
    )
    const rec = recorder()
    const session = outer.session({ x: [[0]] } as never, {
      parent: startRun(rec, { name: 'caller', seed: null, config: {} }),
    })
    session.advance()
    expect(session.stateAt(2)).toBe(2)
    const fork = session.fork(1)
    fork.advance()
    expect(fork.t).toBe(4)
  })
})
