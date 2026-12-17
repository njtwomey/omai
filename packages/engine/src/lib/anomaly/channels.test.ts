/**
 * Every outlier detector, held to the channels it lists (`testing/channels.ts`): one row per model, with the sums that
 * what each feature adds must satisfy.
 */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels, type Sum } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import { key, normal } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import * as anomaly from './index.ts'

const x = toArray(normal(key(1), [24, 3])) as number[][]
const queries = toArray(normal(key(2), [5, 3])) as number[][]
const answers = { predicted: 'predict', scores: 'scoreSamples' }

const sum = (score: string): readonly Sum[] => [{ contributions: 'query/contributions', score, intercept: () => 0 }]

const row = (name: string, make: () => unknown, sums: readonly Sum[] = []): ChannelRow => ({
  name,
  make,
  data: { x },
  queries,
  answers,
  sums,
})

const ROWS: readonly ChannelRow[] = [
  row('autoencoderDetector', () => anomaly.autoencoderDetector({ code: 2, epochs: 3 }), sum('scores')),
  row('connectivityOutlierFactor', () => anomaly.connectivityOutlierFactor({ nNeighbors: 4 })),
  row('copod', () => anomaly.copod(), sum('scores')),
  row('deepSvdd', () => anomaly.deepSvdd({ epochs: 3, batchSize: 12 })),
  row('ecod', () => anomaly.ecod(), sum('scores')),
  row('extendedIsolationForest', () => anomaly.extendedIsolationForest({ nEstimators: 8 })),
  row('halfSpaceTrees', () => anomaly.halfSpaceTrees({ trees: 5, height: 4, window: 12 })),
  row('hbos', () => anomaly.hbos(), sum('scores')),
  row('isolationForest', () => anomaly.isolationForest({ nEstimators: 8 })),
  row('knnDetector', () => anomaly.knnDetector({ nNeighbors: 3 })),
  row('localOutlierFactor', () => anomaly.localOutlierFactor({ nNeighbors: 4 })),
  row('pcaDetector', () => anomaly.pcaDetector({ nComponents: 2 }), sum('query/q')),
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = anomaly as unknown as Readonly<Record<string, unknown>>
  const estimators = indexedMethods('anomaly').filter((name) => made[name] !== undefined && !name.endsWith('Algorithm'))
  expect([...new Set(ROWS.map((r) => r.name))].sort()).toEqual(estimators)
})

describe('what lies behind an outlier score', () => {
  it('has the neighbours the detector finds', () => {
    const fitted = anomaly.knnDetector({ nNeighbors: 3 }).withObservables({ predict: 'all' }).fit({ x })
    const q = fitted.query(queries)
    const hits = fitted.kneighbors(queries)
    expect(toArray(q.observed['query/neighbours'] as Tensor<'int32'>)).toEqual(hits.map((h) => [...h.indices]))
    expect(toArray(q.observed['query/distances'] as Tensor)).toEqual(hits.map((h) => [...h.distances]))
  })

  it('has the score of the isolation forest from the mean of the path lengths', () => {
    const fitted = anomaly.isolationForest({ nEstimators: 8 }).withObservables({ predict: 'all' }).fit({ x })
    const q = fitted.query(queries)
    const paths = toArray(q.observed['query/paths'] as Tensor) as number[][]
    const mean = paths.map((r) => r.reduce((s, v) => s + v, 0) / r.length)
    expect(toFlat(q.observed['query/meanPath'] as Tensor)).toEqual(mean)
  })

  it('scores the rows of an ECOD query as training rows when told, and predicts as `predict` does', () => {
    const fitted = anomaly.ecod().withObservables({ predict: 'all' }).fit({ x })
    const q = fitted.query(x, { inSample: true })
    expect(toFlat(q.scores)).toEqual(toFlat(fitted.scoreSamples(x, { inSample: true })))
    expect(toFlat(q.predicted)).toEqual(toFlat(fitted.predict(x)))
    const parts = toArray(q.observed['query/contributions'] as Tensor) as number[][]
    const summed = parts.map((r) => r.reduce((s, v) => s + v, 0))
    expect(summed).toEqual(toFlat(q.scores).map((v) => expect.closeTo(v, 12)))
    const terms = fitted.dimensionalScores(queries)
    expect(toArray(terms.left)).toEqual(toArray(fitted.query(queries).observed['query/left'] as Tensor))
  })
})
