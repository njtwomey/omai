// The compile-time behaviour of observables on the converted estimators: what is switched on is there with its type, what
// is not is not, and a wrong name does not compile.

import { describe, expectTypeOf, it } from 'vitest'
import type { Tensor } from '../../tensor/index.ts'
import type { Stepped } from '../../trace/index.ts'
import {
  decisionTreeClassifier,
  decisionTreeRegressor,
  type SplitSearchNode,
  type TreePathTests,
  type TreeSplit,
} from '../../trees/index.ts'
import {
  kNeighboursClassifier,
  kNeighboursRegressor,
  type Neighbours,
  type RadiusNeighbours,
  radiusNeighboursClassifier,
} from '../neighbours.ts'

const data = { x: [[0], [1]], y: [0, 1] }
const x = [[0.5]]

describe('observables', () => {
  it('types what is switched on, and only that', () => {
    const model = decisionTreeClassifier({ maxDepth: 3 })
      .withObservables({ fit: { 'tree/search': true, 'tree/split': true }, predict: { 'query/path': true } })
      .fit(data)
    expectTypeOf(model.observed['tree/search']).toEqualTypeOf<SplitSearchNode>()
    expectTypeOf(model.observed['tree/split']).toEqualTypeOf<Stepped<readonly TreeSplit[]>>()
    // @ts-expect-error not switched on
    model.observed['tree/leaves']

    const q = model.query(x)
    expectTypeOf(q.observed['query/path']).toEqualTypeOf<TreePathTests>()
    // @ts-expect-error not switched on
    q.observed['query/leaf']
    // @ts-expect-error a fit channel is not on a query
    q.observed['tree/search']
    expectTypeOf(q.proba).toEqualTypeOf<Tensor>()
  })

  it('has nothing observed by default', () => {
    const model = decisionTreeClassifier().fit(data)
    // @ts-expect-error nothing was switched on
    model.observed['tree/search']
    // @ts-expect-error nothing was switched on
    model.query(x).observed['query/path']
  })

  it('refuses a name that is not declared, or of the other phase', () => {
    // @ts-expect-error misspelled
    decisionTreeClassifier().withObservables({ fit: { 'tree/serach': true } })
    // @ts-expect-error a query channel is not a fit channel
    decisionTreeClassifier().withObservables({ fit: { 'query/path': true } })
    // @ts-expect-error a fit channel is not a query channel
    kNeighboursClassifier().withObservables({ predict: { 'solver/rows': true } })
    // @ts-expect-error a regressor has no votes
    kNeighboursRegressor().withObservables({ predict: { 'query/votes': true } })
    // @ts-expect-error a regression tree's score is eval/r2
    decisionTreeRegressor().withObservables({ fit: { 'eval/accuracy': true } })
  })

  it('has no probabilities on a regressor', () => {
    // @ts-expect-error a regressor answers predicted only
    decisionTreeRegressor().fit(data).query(x).proba
    // @ts-expect-error a regressor answers predicted only
    kNeighboursRegressor().fit(data).query(x).proba
  })

  it('switches query channels after the fit, keeps them across with(), and takes all', () => {
    const later = decisionTreeClassifier()
      .fit(data)
      .withObservables({ predict: { 'query/leaf': true } })
    expectTypeOf(later.query(x).observed['query/leaf']).toEqualTypeOf<Tensor<'int32'>>()

    const kept = kNeighboursClassifier()
      .withObservables({ predict: { 'query/neighbours': true } })
      .with({ nNeighbors: 1 })
      .fit(data)
    expectTypeOf(kept.query(x).observed['query/neighbours']).toEqualTypeOf<Neighbours>()

    const all = radiusNeighboursClassifier({ radius: 1 }).withObservables({ predict: 'all' }).fit(data)
    expectTypeOf(all.query(x).observed['query/neighbours']).toEqualTypeOf<RadiusNeighbours>()
    expectTypeOf(all.query(x).observed['query/votes']).toEqualTypeOf<Tensor<'float64'>>()
  })

  it('types a choice made at run time as possibly absent', () => {
    const flag = Math.max(1, 2) > 1
    const q = kNeighboursClassifier()
      .withObservables({ predict: { 'query/votes': flag } })
      .fit(data)
      .query(x)
    expectTypeOf(q.observed['query/votes']).toEqualTypeOf<Tensor<'float64'> | undefined>()
  })
})
