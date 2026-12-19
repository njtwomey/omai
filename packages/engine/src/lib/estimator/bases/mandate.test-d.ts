/**
 * The mandate of typed channels, as the compiler holds it: a model without them is not an estimator, no base makes one
 * without a channel table, a model taken as an argument must have them, and an empty set names no channel.
 */

import { describe, expectTypeOf, it } from 'vitest'
import { type ActiveLearningOptions, activeLearning } from '../../learn/active-learning.ts'
import { columnTransformer, featureUnion, pipeline } from '../../learn/compose.ts'
import { dummyRegressor } from '../../learn/dummy.ts'
import { selectKBest, varianceThreshold } from '../../learn/feature-selection.ts'
import { crossValidate } from '../../learn/model-selection/cross-validation.ts'
import { gridSearchCV } from '../../learn/model-selection/search.ts'
import { oneVsRest } from '../../learn/multiclass.ts'
import { standardScaler } from '../../learn/preprocessing/index.ts'
import { smote } from '../../learn/preprocessing/resampling.ts'
import { deepEnsemble } from '../../learn/uncertainty.ts'
import { echoStateNetwork } from '../../networks/reservoir.ts'
import type { Reservoir } from '../../nn/index.ts'
import type { Tensor } from '../../tensor/index.ts'
import { decisionTreeClassifier, type SplitSearchNode } from '../../trees/index.ts'
import { bareEstimator } from '../_estimator.ts'
import { cloneEstimator, type Estimator, type Fitted } from '../estimator.ts'
import { defineEstimator, NOTHING_TO_OBSERVE } from './defined.ts'

const spec = {
  name: 'constant',
  kind: 'regressor',
  fit: () => ({ value: 1 }),
  methods: () => ({}),
} as const

describe('an estimator without channels', () => {
  it('is not an Estimator', () => {
    const bare = bareEstimator(spec, {})
    // @ts-expect-error no channels and no withObservables
    const model: Estimator = bare
    expectTypeOf(model).not.toBeAny()
  })

  it('cannot be made: the base requires the declaration', () => {
    // @ts-expect-error `channels` is required
    defineEstimator(spec, {})
    const made = defineEstimator({ ...spec, channels: NOTHING_TO_OBSERVE }, {})
    expectTypeOf(made).toExtend<Estimator>()
  })

  it('cannot be hidden in an empty declaration: a table with a channel in it is refused', () => {
    const hidden = { fit: { loss: { written: 'once' } }, predict: {} }
    // @ts-expect-error the declaration of `defineEstimator` is empty
    defineEstimator({ ...spec, channels: hidden }, {})
  })
})

describe('a model given to a wrapper', () => {
  const data = { x: [[0]], y: [1] }

  it('must have channels', () => {
    const bare = bareEstimator(spec, {})
    // @ts-expect-error no channels and no withObservables
    pipeline([['model', bare]])
    // @ts-expect-error nor cross-validation
    crossValidate(bare, data)
    // @ts-expect-error nor a search
    gridSearchCV(bare, {}, data)
    // @ts-expect-error nor a meta-estimator
    oneVsRest({ estimator: bare })
  })

  it('keeps its channels, with their types, on every model the wrapper fitted', () => {
    const esn = echoStateNetwork({ reservoir: {} as Reservoir }).withObservables({ fit: { 'solver/weights': true } })
    const states: Tensor<'float64'>[] = []
    states.push(pipeline([['esn', esn]]).fit(data).namedSteps.esn.observed['solver/weights'])
    states.push(columnTransformer([['esn', esn, [0]]]).fit(data).namedTransformers.esn.observed['solver/weights'])
    states.push(
      featureUnion({ transformers: [['esn', esn]] }).fit(data).namedTransformers.esn.observed['solver/weights'],
    )
    for (const fitted of crossValidate(esn, data, { returnEstimator: true }).estimators ?? [])
      states.push(fitted.observed['solver/weights'])
    const searched = gridSearchCV(esn, {}, data).bestEstimator
    if (searched !== undefined) states.push(searched.observed['solver/weights'])
    for (const member of deepEnsemble(esn, data).members) states.push(member.observed['solver/weights'])
    states.push(activeLearning(esn, {} as ActiveLearningOptions).fitted.observed['solver/weights'])
    expectTypeOf(states).toEqualTypeOf<Tensor<'float64'>[]>()
  })

  it('keeps them when the model is an iterative one, whose sessions have a plainer fitted value', () => {
    const tree = decisionTreeClassifier().withObservables({ fit: { 'tree/search': true } })
    const searches: (SplitSearchNode | undefined)[] = []
    for (const fitted of crossValidate(tree, data, { returnEstimator: true }).estimators ?? [])
      searches.push(fitted.observed['tree/search'])
    searches.push(gridSearchCV(tree, {}, data).bestEstimator?.observed['tree/search'])
    searches.push(activeLearning(tree, {} as ActiveLearningOptions).fitted.observed['tree/search'])
    expectTypeOf(searches).toEqualTypeOf<(SplitSearchNode | undefined)[]>()
  })

  it('keeps them on a copy', () => {
    const esn = echoStateNetwork({ reservoir: {} as Reservoir })
    cloneEstimator(esn, { ridge: 1 }).withObservables({ fit: { 'solver/states': true } })
    // @ts-expect-error still not a channel of it
    cloneEstimator(esn).withObservables({ fit: { 'solver/loss': true } })
  })

  it('takes only its own names, and only those switched on are read', () => {
    const esn = echoStateNetwork({ reservoir: {} as Reservoir })
    const fitted = pipeline([['esn', esn]]).fit(data).namedSteps.esn
    // @ts-expect-error not switched on
    fitted.observed['solver/weights']
    const mixed = pipeline([
      ['skip', 'passthrough'],
      ['esn', esn],
    ]).fit(data)
    // @ts-expect-error a passthrough has no fitted model
    mixed.namedSteps.skip
  })
})

describe('an empty channel set', () => {
  it('names no channel', () => {
    // @ts-expect-error the baseline reports nothing
    dummyRegressor().withObservables({ fit: { 'solver/loss': true } })
    // @ts-expect-error nor when it predicts
    dummyRegressor().withObservables({ predict: { 'query/score': true } })
    // @ts-expect-error a selector neither
    selectKBest().withObservables({ fit: { scores: true } })
    // @ts-expect-error nor a closed-form filter
    varianceThreshold().withObservables({ predict: { support: true } })
    // @ts-expect-error nor a union of transformers
    featureUnion({ transformers: [['z', standardScaler()]] }).withObservables({ fit: { parts: true } })
    // @ts-expect-error nor a resampler with nothing between the data and the rows
    smote().withObservables({ fit: { neighbours: true } })
  })

  it('keeps the standard channel and the verbs', () => {
    const model = dummyRegressor().withObservables({ fit: 'all', predict: 'all' })
    const fitted = model.fit({ x: [[0]], y: [1] })
    expectTypeOf(fitted).toExtend<Fitted>()
    expectTypeOf(fitted.query([[0]]).predicted).toEqualTypeOf<Tensor>()
  })
})
