/**
 * Every decomposition estimator, held to the channels it lists (`testing/channels.ts`): one row per model, with the sums
 * its contributions must satisfy, and what the other query channels must say about the answers.
 */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels, type Sum } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import type { LearnData } from '../estimator/index.ts'
import { key, normal } from '../random/index.ts'
import { abs, add, eye, floor, matmul, mul, swapaxes, tensor, toArray, toFlat } from '../tensor/index.ts'
import * as decomposition from './index.ts'

const x = toArray(normal(key(1), [30, 4])) as number[][]
const noise = toArray(normal(key(4), [30])) as number[]
const queries = toArray(normal(key(2), [5, 4])) as number[][]
const values: LearnData = { x }
const one: LearnData = {
  x,
  y: x.map((r, i) => 1 + 2 * (r[0] as number) - (r[1] as number) + 0.3 * (noise[i] as number)),
}
const two: LearnData = { x, y: x.map((r, i) => [(r[0] as number) + 0.2 * (noise[i] as number), r[2] as number]) }
const positive: LearnData = { x: toArray(add(abs(x), 0.1)) as number[][] }
const positiveQueries = toArray(add(abs(queries), 0.1)) as number[][]
const counts: LearnData = { x: toArray(floor(mul(abs(x), 5))) as number[][] }
const countQueries = toArray(floor(mul(abs(queries), 5))) as number[][]
const atoms = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 0.6, 0.8],
]

const row = (name: string, make: () => unknown, more: Partial<ChannelRow> = {}): ChannelRow => ({
  name,
  make,
  data: values,
  queries,
  ...more,
})

/** What the features added to each score adds up to the scores. */
const SCORES: Sum = { contributions: 'query/contributions', score: 'transformed', intercept: () => 0 }
const scores = { sums: [SCORES] }
/** A regressor through scores: the prediction from the features and the intercept, and the scores from the features. */
const regression = (intercept: Sum['intercept']): { sums: readonly Sum[] } => ({
  sums: [
    { contributions: 'query/contributions', score: 'predicted', intercept },
    { contributions: 'query/scoreContributions', score: 'transformed', intercept: () => 0 },
  ],
})

const ROWS: readonly ChannelRow[] = [
  row('cca', () => decomposition.cca, { data: two, ...scores }),
  row('dictionaryLearning', () => decomposition.dictionaryLearning.with({ nComponents: 3, maxIter: 5 })),
  row('factorAnalysis', () => decomposition.factorAnalysis),
  row('generalisedContrastiveLearning', () => decomposition.generalisedContrastiveLearning.with({ steps: 5 }), {
    data: one,
    same: { features: 'query/features' },
  }),
  row('permutationContrastiveLearning', () => decomposition.permutationContrastiveLearning.with({ steps: 5 }), {
    same: { features: 'query/features' },
  }),
  row('timeContrastiveLearning', () => decomposition.timeContrastiveLearning.with({ steps: 5 }), {
    data: { x, y: x.map((_, i) => Math.floor(i / 10)) },
    same: { features: 'query/features' },
  }),
  row('fastIca', () => decomposition.fastIca, scores),
  row('incrementalPca', () => decomposition.incrementalPca.with({ batchSize: 10 }), scores),
  row('latentDirichletAllocation', () => decomposition.latentDirichletAllocation.with({ nComponents: 3, maxIter: 3 }), {
    data: counts,
    queries: countQueries,
  }),
  row('miniBatchDictionaryLearning', () =>
    decomposition.miniBatchDictionaryLearning.with({ nComponents: 3, batchSize: 10, maxIter: 3 }),
  ),
  row('miniBatchNmf', () => decomposition.miniBatchNmf.with({ batchSize: 10, maxIter: 5 }), {
    data: positive,
    queries: positiveQueries,
  }),
  row('nmf', () => decomposition.nmf.with({ maxIter: 20 }), { data: positive, queries: positiveQueries }),
  row('ojaPca', () => decomposition.ojaPca, scores),
  row('pca', () => decomposition.pca.with({ nComponents: 2, whiten: true }), scores),
  row('pcr', () => decomposition.pcr({ nComponents: 2, scale: true }), {
    data: one,
    ...regression((p) => p['intercept'] as number),
  }),
  row('plsCanonical', () => decomposition.plsCanonical, { data: two, ...scores }),
  row('plsRegression', () => decomposition.plsRegression, {
    data: two,
    ...regression((p) => p['yMean'] as number[]),
  }),
  row('plsSvd', () => decomposition.plsSvd(), { data: two, ...scores }),
  row('probabilisticPca', () => decomposition.probabilisticPca.with({ nComponents: 2 })),
  row('randomProjection', () => decomposition.randomProjection(), scores),
  row('regularisedCca', () => decomposition.regularisedCca(), { data: two, ...scores }),
  row('reducedRankRegression', () => decomposition.reducedRankRegression(), {
    data: two,
    ...regression((p) => p['intercept'] as number[]),
  }),
  row('robustPca', () => decomposition.robustPca, scores),
  row('sparseCoder', () => decomposition.sparseCoder({ dictionary: atoms, transformNonzeroCoefs: 2 })),
  row('sparsePca', () => decomposition.sparsePca),
  row('truncatedSvd', () => decomposition.truncatedSvd, scores),
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = decomposition as unknown as Readonly<Record<string, unknown>>
  // `convolutionalDictionaryMethod` is a method with a demo of its own: it has no data to fit and no query.
  const estimators = indexedMethods('decomposition').filter(
    (name) => made[name] !== undefined && !name.endsWith('Algorithm') && name !== 'convolutionalDictionaryMethod',
  )
  expect(ROWS.map((r) => r.name).sort()).toEqual(estimators)
})

const close = (actual: readonly number[], expected: readonly number[]): void => {
  expect(actual.length).toBe(expected.length)
  for (const [i, v] of actual.entries()) expect(v).toBeCloseTo(expected[i] as number, 10)
}

describe('what lies behind the scores', () => {
  it('holds for a regressor of one target', () => {
    const fitted = decomposition.plsRegression.withObservables({ predict: 'all' }).fit(one)
    const q = fitted.query(queries)
    const c = toArray(q.observed['query/contributions']) as number[][][]
    close(
      c.map((features) => features.reduce((a, v) => a + (v[0] as number), fitted.params.yMean[0] as number)),
      toFlat(q.predicted),
    )
  })

  it('shares the projections of a sparse PCA out over its overlapping components', () => {
    const fitted = decomposition.sparsePca.withObservables({ predict: 'all' }).fit(values)
    const q = fitted.query(queries)
    const c = tensor(fitted.params.components)
    const gram = add(matmul(c, swapaxes(c, 0, 1)), mul(eye(2), 0.01))
    close(toFlat(matmul(q.transformed, gram)), toFlat(q.observed['query/projections']))
  })

  it('rebuilds a row from the codes of a dictionary', () => {
    const coder = decomposition.sparseCoder({ dictionary: atoms, splitSign: true })
    const fitted = coder.withObservables({ predict: 'all' }).fit(values)
    const q = fitted.query(queries)
    close(toFlat(q.observed['query/reconstruction']), toFlat(fitted.inverseTransform(q.transformed)))
  })

  it('rebuilds a row from the weights of a factorisation and counts the updates', () => {
    const fitted = decomposition.miniBatchNmf.with({ batchSize: 10, maxIter: 5 }).fit(positive, { key: key(3) })
    const q = fitted.withObservables({ predict: 'all' }).query(positiveQueries)
    close(toFlat(q.observed['query/reconstruction']), toFlat(fitted.inverseTransform(q.transformed)))
    expect(q.observed['query/iterations']).toBeGreaterThan(0)
    expect(q.observed['query/iterations']).toBeLessThanOrEqual(fitted.params.transformMaxIter)
  })

  it('gives the Dirichlet parameters of a document, and its proportions unless told not to', () => {
    const fitted = decomposition.latentDirichletAllocation
      .with({ nComponents: 3, maxIter: 3 })
      .withObservables({ predict: 'all' })
      .fit(counts, { key: key(3) })
    const q = fitted.query(countQueries)
    const gamma = toArray(q.observed['query/gamma']) as number[][]
    close(
      toFlat(q.transformed),
      gamma.flatMap((r) => r.map((v) => v / r.reduce((a, b) => a + b, 0))),
    )
    const raw = fitted.query(countQueries, { normalize: false })
    expect(toFlat(raw.transformed)).toEqual(toFlat(fitted.transform(countQueries, { normalize: false })))
    expect(toFlat(raw.transformed)).toEqual(toFlat(q.observed['query/gamma']))
  })

  it('gives the log density its Mahalanobis distance implies', () => {
    const fitted = decomposition.probabilisticPca
      .with({ nComponents: 2 })
      .withObservables({ predict: 'all' })
      .fit(values)
    const q = fitted.query(queries)
    const m = toFlat(q.observed['query/mahalanobis'])
    const density = toFlat(q.logDensity)
    // The two differ by the same constant of the model on every row.
    const constant = density.map((v, i) => v + 0.5 * (m[i] as number))
    close(
      constant,
      constant.map(() => constant[0] as number),
    )
  })

  it('splits a row into its low-rank and sparse parts', () => {
    const fitted = decomposition.robustPca.fit(values)
    const q = fitted.query(queries)
    close(toFlat(add(q.lowRank, q.sparsePart)), queries.flat())
  })
})
