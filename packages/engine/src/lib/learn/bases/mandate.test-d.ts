/**
 * The mandate of typed channels, as the compiler holds it: a model without them is not an estimator, no base makes one
 * without a channel table, a model taken as an argument must have them, and an empty set names no channel.
 */

import { describe, expectTypeOf, it } from 'vitest'
import type { Tensor } from '../../tensor/index.ts'
import { bareEstimator } from '../_estimator.ts'
import { featureUnion } from '../compose.ts'
import { dummyRegressor } from '../dummy.ts'
import type { Estimator, Fitted } from '../estimator.ts'
import { selectKBest, varianceThreshold } from '../feature-selection.ts'
import { standardScaler } from '../preprocessing/index.ts'
import { smote } from '../preprocessing/resampling.ts'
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
    featureUnion([['z', standardScaler()]]).withObservables({ fit: { parts: true } })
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
