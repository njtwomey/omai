// The compile-time behaviour of observables on the converted estimators: what is switched on is there with its type, what
// is not is not, and a wrong name does not compile.

import { describe, expectTypeOf, it } from 'vitest'
import {
  kNeighboursClassifier,
  kNeighboursRegressor,
  type Neighbours,
  type RadiusNeighbours,
  radiusNeighboursClassifier,
} from '../../learn/neighbours.ts'
import type { Tensor } from '../../tensor/index.ts'
import { Log, type Stepped, type TimingSpan } from '../../trace/index.ts'
import {
  decisionTreeClassifier,
  decisionTreeRegressor,
  type SplitSearchNode,
  type TreePathTests,
  type TreeSplit,
} from '../../trees/index.ts'
import type { FitKey, PredictKey } from './observable.ts'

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

  it('lists the channels by name, and a wrong name does not compile', () => {
    const model = decisionTreeClassifier()
    expectTypeOf(model.channels.fit['tree/search'].name).toEqualTypeOf<'tree/search'>()
    expectTypeOf(model.channels.fit['tree/search'].written).toEqualTypeOf<'once'>()
    expectTypeOf(model.channels.fit['tree/split'].written).toEqualTypeOf<'perStep'>()
    expectTypeOf(model.channels.predict['query/leaf'].written).toEqualTypeOf<'once'>()
    // @ts-expect-error misspelled
    model.channels.fit['tree/serach']
    // @ts-expect-error a query channel is not listed under fit
    model.channels.fit['query/leaf']
    // @ts-expect-error a fit channel is not listed under predict
    model.channels.predict['tree/search']
    // @ts-expect-error a regressor has no votes
    kNeighboursRegressor().channels.predict['query/votes']
  })

  it('has the keys of each phase as a union of literals', () => {
    const knn = kNeighboursClassifier()
    expectTypeOf<FitKey<typeof knn>>().toEqualTypeOf<'solver/rows' | 'timing'>()
    expectTypeOf<PredictKey<typeof knn>>().toEqualTypeOf<'query/neighbours' | 'query/votes' | 'timing'>()
    // The keys are the model's, whatever is switched on.
    expectTypeOf<PredictKey<ReturnType<typeof knn.withObservables<object, { 'query/votes': true }>>>>().toEqualTypeOf<
      PredictKey<typeof knn>
    >()
    // @ts-expect-error misspelled
    const wrong: FitKey<typeof knn> = 'solver/rosw'
    // @ts-expect-error a query key is not a fit key
    const other: FitKey<typeof knn> = 'query/votes'
    expectTypeOf([wrong, other]).not.toBeNever()
  })

  it('types observed[key] for a key held in a variable', () => {
    const q = kNeighboursClassifier().withObservables({ predict: 'all' }).fit(data).query(x)
    const model = kNeighboursClassifier()
    const key: PredictKey<typeof model> = 'query/votes'
    expectTypeOf(q.observed[key]).toEqualTypeOf<Tensor<'float64'>>()
    // 'all' leaves timing off, so a key that may be 'timing' does not read from it.
    const read = (name: Exclude<PredictKey<typeof model>, 'timing'>): Tensor<'float64'> | Neighbours => q.observed[name]
    expectTypeOf(read).returns.toEqualTypeOf<Tensor<'float64'> | Neighbours>()
    const some = kNeighboursClassifier()
      .withObservables({ predict: { 'query/votes': true } })
      .fit(data)
      .query(x)
    const off: PredictKey<typeof model> = 'query/neighbours'
    // @ts-expect-error that key is not switched on here
    some.observed[off]
    const anything: string = key
    // @ts-expect-error any string is not a key
    some.observed[anything]
  })

  it('switches timing on only with a clock', () => {
    const clock = (): number => 0
    const model = decisionTreeClassifier().withObservables({
      fit: { timing: { clock } },
      predict: { timing: { clock } },
    })
    const fitted = model.fit(data)
    expectTypeOf(fitted.observed.timing).toEqualTypeOf<Stepped<readonly TimingSpan[]>>()
    expectTypeOf(fitted.query(x).observed.timing).toEqualTypeOf<Stepped<readonly TimingSpan[]>>()
    decisionTreeClassifier().withObservables({ fit: { timing: { clock, every: 10 }, 'tree/split': true } })
    decisionTreeClassifier().withObservables({ fit: { timing: false } })
    // @ts-expect-error no clock
    decisionTreeClassifier().withObservables({ fit: { timing: true } })
    // @ts-expect-error no clock
    decisionTreeClassifier().withObservables({ predict: { timing: {} } })
    // @ts-expect-error a Log carries no clock
    decisionTreeClassifier().withObservables({ fit: { timing: Log() } })
    // @ts-expect-error 'all' has no clock, so it leaves timing off
    decisionTreeClassifier().withObservables({ predict: 'all' }).fit(data).query(x).observed.timing
    // @ts-expect-error not switched on
    decisionTreeClassifier().fit(data).observed.timing
  })

  it('refuses an undeclared path in the logs of a fit and of a session', () => {
    const tree = decisionTreeClassifier()
    tree.fit(data, { logs: { 'tree/split': Log(), 'fit/iteration/end': Log(), 'eval/accuracy': Log() } })
    tree.session(data, { logs: { 'tree/*': Log() } })
    tree.with({ maxDepth: 2 }).session(data, { logs: 'all' })
    // @ts-expect-error misspelled
    tree.fit(data, { logs: { 'tree/splti': Log() } })
    // @ts-expect-error misspelled
    tree.session(data, { logs: { 'tree/splti': Log() } })
    // @ts-expect-error no such solver path
    kNeighboursClassifier().fit(data, { logs: { 'solver/rosw': Log() } })
    // @ts-expect-error timing is switched on with its clock, not through logs
    tree.fit(data, { logs: { timing: Log() } })
  })
})
