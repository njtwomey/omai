/** The two Gaussian mixtures, held to the channels they list (`testing/channels.ts`). */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import { key, normal } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import * as mixture from './index.ts'

const x = (toArray(normal(key(1), [40, 2])) as number[][]).map(([a, b], i) => [
  (a as number) + (i % 2) * 6,
  b as number,
])
const queries = [
  [0, 0],
  [6, 0],
  [3, 1],
]

const ROWS: readonly ChannelRow[] = [
  {
    name: 'bayesianGaussianMixture',
    make: () => mixture.bayesianGaussianMixture.with({ nComponents: 3 }),
    data: { x },
    queries,
  },
  {
    name: 'clusterThenLabelClassifier',
    make: () => mixture.clusterThenLabelClassifier,
    data: { x, y: x.map((_, i) => (i < 30 ? i % 2 : -1)) },
    queries,
  },
  {
    name: 'dirichletProcessMixture',
    make: () => mixture.dirichletProcessMixture.with({ sweeps: 5 }),
    data: { x },
    queries,
  },
  { name: 'gaussianMixture', make: () => mixture.gaussianMixture.with({ nComponents: 2 }), data: { x }, queries },
  {
    name: 'mixtureDiscriminant',
    make: () => mixture.mixtureDiscriminant.with({ subclasses: 2 }),
    data: { x, y: x.map((_, i) => i % 2) },
    queries,
  },
  {
    name: 'semiSupervisedMixture',
    make: () => mixture.semiSupervisedMixture,
    data: { x, y: x.map((_, i) => (i < 30 ? i % 2 : -1)) },
    queries,
  },
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = mixture as unknown as Readonly<Record<string, unknown>>
  const estimators = indexedMethods('mixture').filter(
    (name) => typeof (made[name] as { readonly fit?: unknown } | undefined)?.fit === 'function',
  )
  expect(ROWS.map((r) => r.name)).toEqual(estimators)
})

describe('what a mixture records', () => {
  it('is the log joint that the responsibilities and the log density come from', () => {
    const all = { predict: 'all' } as const
    const fits = [
      mixture.gaussianMixture
        .with({ nComponents: 2 })
        .withObservables(all)
        .fit({ x }, { key: key(3) }),
      mixture.bayesianGaussianMixture
        .with({ nComponents: 2 })
        .withObservables(all)
        .fit({ x }, { key: key(3) }),
    ]
    for (const fitted of fits) {
      const q = fitted.query(queries)
      const joint = mixture.normaliseLogDensities(toArray(q.observed['query/logJoint'] as Tensor) as number[][])
      expect(joint.resp.flat()).toEqual(toFlat(q.proba))
      expect(joint.logNorm).toEqual(toFlat(q.logDensity))
    }
  })

  it('is one value per step of the objective, ending where the fit did', () => {
    const fitted = mixture.gaussianMixture
      .with({ nComponents: 2 })
      .withObservables({ fit: { 'solver/logLikelihood': true, 'solver/weights': true } })
      .fit({ x }, { key: key(3) })
    const { values, steps } = fitted.observed['solver/weights']
    expect(toFlat(values.at(-1) as Tensor)).toEqual(fitted.params.weights)
    expect(toFlat(steps).length).toBe(values.length)
  })
})
