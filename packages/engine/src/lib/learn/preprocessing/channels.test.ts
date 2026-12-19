/** The preprocessing transformers, held to the channels they list (`testing/channels.ts`). */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels } from '../../../testing/channels.ts'
import { indexedMethods } from '../../../testing/observables.ts'
import { key, normal, randint } from '../../random/index.ts'
import { type Tensor, toArray, toFlat } from '../../tensor/index.ts'
import { exportRun, parseRun, policies, readChannel, recorder, type Stepped, startRun } from '../../trace/index.ts'
import * as preprocessing from './index.ts'

const x = toArray(normal(key(1), [30, 3])) as number[][]
const queries = toArray(normal(key(2), [5, 3])) as number[][]
/** The same rows with every eleventh entry missing. */
const holed = x.map((row, i) => row.map((v, j) => ((i * 3 + j) % 11 === 0 ? Number.NaN : v)))
const holedQueries = [
  [Number.NaN, 0.5, -1],
  [0, Number.NaN, Number.NaN],
  [1, 2, 3],
]
const categories = toArray(randint(key(3), [30, 3], 0, 4)) as number[][]
const categoryQueries = categories.slice(0, 5)
const y = categories.map((row) => (row[0] as number) % 2)
const labels = categories.map((row) => row[1] as number)
const labelQueries = labels.slice(0, 5)

const row = (
  name: keyof typeof preprocessing,
  make: () => unknown,
  data: ChannelRow['data'] = { x },
  asked: readonly (readonly number[])[] = queries,
): ChannelRow => ({ name, make, data, queries: asked })

const ROWS: readonly ChannelRow[] = [
  row('labelBinarizer', () => preprocessing.labelBinarizer(), { x: labels }, labelQueries as unknown as number[][]),
  row('oneHotEncoder', () => preprocessing.oneHotEncoder(), { x: categories }, categoryQueries),
  row('ordinalEncoder', () => preprocessing.ordinalEncoder(), { x: categories }, categoryQueries),
  row('targetEncoder', () => preprocessing.targetEncoder(), { x: categories, y }, categoryQueries),
  row('weightOfEvidenceEncoder', () => preprocessing.weightOfEvidenceEncoder(), { x: categories, y }, categoryQueries),
  row('leaveOneOutEncoder', () => preprocessing.leaveOneOutEncoder(), { x: categories, y }, categoryQueries),
  row('quantileEncoder', () => preprocessing.quantileEncoder(), { x: categories, y }, categoryQueries),
  row('datePartsEncoder', () => preprocessing.datePartsEncoder(), { x: holed }, holedQueries),
  row('cyclicalEncoder', () => preprocessing.cyclicalEncoder(), { x: holed }, holedQueries),
  row('kBinsDiscretizer', () => preprocessing.kBinsDiscretizer()),
  row('splineFeatures', () => preprocessing.splineFeatures()),
  row('iterativeImputer', () => preprocessing.iterativeImputer(), { x: holed }, holedQueries),
  row('knnImputer', () => preprocessing.knnImputer({ nNeighbors: 3 }), { x: holed }, holedQueries),
  row('missingIndicator', () => preprocessing.missingIndicator(), { x: holed }, holedQueries),
  row('simpleImputer', () => preprocessing.simpleImputer(), { x: holed }, holedQueries),
  row('minMaxScaler', () => preprocessing.minMaxScaler({ clip: true }), { x: holed }, holedQueries),
  row('normalizer', () => preprocessing.normalizer()),
  row('powerTransformer', () => preprocessing.powerTransformer(), { x: holed }, holedQueries),
  row('quantileTransformer', () => preprocessing.quantileTransformer({ nQuantiles: 9 }), { x: holed }, holedQueries),
  row('robustScaler', () => preprocessing.robustScaler(), { x: holed }, holedQueries),
  row('standardScaler', () => preprocessing.standardScaler(), { x: holed }, holedQueries),
  row('whitening', () => preprocessing.whitening()),
]

describeChannels(ROWS)

/** The indexed transformers with nothing between the input and the answer. */
const SILENT = {
  binarizer: () => preprocessing.binarizer(),
  functionTransformer: () => preprocessing.functionTransformer(),
  interactionFeatures: () => preprocessing.interactionFeatures(),
  labelEncoder: () => preprocessing.labelEncoder(),
  maxAbsScaler: () => preprocessing.maxAbsScaler(),
  polynomialFeatures: () => preprocessing.polynomialFeatures(),
}

it('has a row for every indexed transformer with channels, or lists it as silent', () => {
  // The resamplers are indexed as estimators too; `resampler.test.ts` holds them to their channels.
  const transformers = indexedMethods('learn').filter(
    (name) => name in preprocessing && !/smote|neighbours/i.test(name),
  )
  expect([...ROWS.map((r) => r.name), ...Object.keys(SILENT)].sort()).toEqual(transformers.sort())
})

it.each(Object.entries(SILENT))('%s lists no channel of its own', (_name, make) => {
  const { fit, predict } = make().channels
  expect([...Object.keys(fit), ...Object.keys(predict)].filter((name) => name !== 'timing')).toEqual([])
})

/** What a query of a model reports with everything on, with its answer. */
function asked<Q extends { readonly observed: object; readonly transformed: Tensor }>(
  model: { withObservables(c: { predict: 'all' }): { fit(d: ChannelRow['data']): { query(x: number[][]): Q } } },
  data: ChannelRow['data'],
  rows: number[][],
): { readonly transformed: number[][]; readonly observed: Readonly<Record<string, unknown>> } {
  const q = model.withObservables({ predict: 'all' }).fit(data).query(rows)
  return { transformed: toArray(q.transformed) as number[][], observed: q.observed as Record<string, unknown> }
}

const valuesOf = (record: unknown): number[][] => toArray((record as { values: Tensor }).values) as number[][]

describe('what a query of a transformer reports', () => {
  it('keeps a missing value missing, on a saved tape too', () => {
    const fitted = preprocessing.standardScaler().withObservables({ predict: 'all' }).fit({ x: holed })
    const q = fitted.query(holedQueries)
    const saved = parseRun(exportRun(q.run))
    const read = readChannel(saved, preprocessing.standardScaler().channels.predict as never, 'query/centred' as never)
    expect(valuesOf(read)[0]?.[0]).toBeNaN()
    expect(valuesOf(read)).toEqual(valuesOf(q.observed['query/centred']))
  })

  it('is the value each answer is scaled from', () => {
    const scaled = preprocessing.standardScaler().withObservables({ predict: 'all' }).fit({ x })
    const q = scaled.query(queries)
    expect(
      valuesOf(q.observed['query/centred']).map((r) => r.map((v, j) => v / (scaled.params.scale[j] as number))),
    ).toEqual(toArray(q.transformed))
    const clipped = asked(preprocessing.minMaxScaler({ clip: true }), { x }, [[9, -9, 0]])
    const unclipped = valuesOf(clipped.observed['query/unclipped'])
    expect(unclipped[0]?.map((v) => Math.min(Math.max(v, 0), 1))).toEqual(clipped.transformed[0])
    expect(unclipped[0]?.[0]).toBeGreaterThan(1)
    const unit = asked(preprocessing.normalizer(), { x }, [[3, 4, 0]])
    expect(toFlat(unit.observed['query/norms'] as Tensor)).toEqual([5])
  })

  it('is the category, the bin or the donors behind each code and fill', () => {
    const coded = asked(
      preprocessing.ordinalEncoder({ handleUnknown: 'use_encoded_value', unknownValue: -5 }),
      { x: [[2], [7], [9]] },
      [[9], [3]],
    )
    expect([toFlat(coded.observed['query/codes'] as Tensor), coded.transformed]).toEqual([
      [2, -1],
      [[2], [-5]],
    ])
    const binned = asked(preprocessing.kBinsDiscretizer({ encode: 'onehot', nBins: 2 }), { x: [[0], [1], [2], [3]] }, [
      [3],
    ])
    expect([toFlat(binned.observed['query/bins'] as Tensor), binned.transformed]).toEqual([[1], [[0, 1]]])
    const rows = [
      [0, 0],
      [1, 10],
      [2, 20],
      [9, 90],
    ]
    const filled = asked(preprocessing.knnImputer({ nNeighbors: 2 }), { x: rows }, [[1.2, Number.NaN]])
    expect(toArray(filled.observed['query/neighbours'] as Tensor)).toEqual([
      [
        [-1, -1],
        [1, 2],
      ],
    ])
    expect(filled.transformed).toEqual([[1.2, 15]])
    expect(toArray(filled.observed['query/missing'] as Tensor)).toEqual([[0, 1]])
  })
})

describe('what a fit of the iterative imputer reports', () => {
  it('is the change of each round, as the run inside the fit says', () => {
    const model = preprocessing.iterativeImputer()
    const fitted = model.withObservables({ fit: 'all' }).fit({ x: holed })
    const change = fitted.observed['change'] as Stepped<Tensor>
    const tracer = recorder()
    model.fit(
      { x: holed },
      { parent: startRun(tracer, { name: 'caller', seed: null, config: {} }), inner: policies.debug },
    )
    const traced = tracer.events.flatMap((e) => (e.type === 'metric' && e.name === 'change' ? [e.value] : []))
    expect(toFlat(change.values)).toEqual(traced)
    expect(traced.length).toBe(fitted.params.nIter)
  })
})
