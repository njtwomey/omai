/**
 * The model a wrapper holds reads as itself, with its channels, on the wrapper's hyperparameters.
 */

import { describe, expectTypeOf, it } from 'vitest'
import { baggingClassifier, stackingClassifier } from '../ensembles/index.ts'
import { cloneEstimator, type Estimator } from '../estimator/estimator.ts'
import { ransacRegressor } from '../linear/index.ts'
import { decisionTreeClassifier, type SplitSearchNode } from '../trees/index.ts'
import { dummyClassifier, dummyRegressor } from './dummy.ts'
import { selectFromModel } from './feature-selection.ts'
import { rfe, sequentialFeatureSelector } from './feature-selection-wrappers.ts'
import { oneVsRest } from './multiclass.ts'
import { multiOutputClassifier } from './multioutput.ts'
import { selfTraining } from './semi-supervised.ts'

describe('a wrapper’s model', () => {
  const tree = decisionTreeClassifier().withObservables({ fit: { 'tree/search': true } })
  const data = {} as { x: number[][]; y: number[] }

  it('keeps its type under hyper', () => {
    expectTypeOf(oneVsRest({ estimator: tree }).hyper.estimator).toEqualTypeOf<typeof tree>()
    expectTypeOf(multiOutputClassifier({ estimator: tree }).hyper.estimator).toEqualTypeOf<typeof tree>()
    expectTypeOf(rfe({ estimator: tree }).hyper.estimator).toEqualTypeOf<typeof tree>()
    expectTypeOf(selectFromModel({ estimator: tree }).hyper.estimator).toEqualTypeOf<typeof tree>()
    expectTypeOf(selfTraining({ estimator: tree }).hyper.estimator).toEqualTypeOf<typeof tree>()
    expectTypeOf(baggingClassifier({ estimator: tree }).hyper.estimator).toEqualTypeOf<typeof tree>()
    const found = oneVsRest({ estimator: tree }).hyper.estimator.fit(data).observed['tree/search']
    expectTypeOf(found).toEqualTypeOf<SplitSearchNode>()
    // @ts-expect-error not a channel of the tree
    oneVsRest({ estimator: tree }).hyper.estimator.withObservables({ fit: { 'solver/loss': true } })
  })

  it('keeps each named base and the final one', () => {
    const dummy = dummyClassifier()
    const stack = stackingClassifier({ estimators: [['tree', tree]], final: dummy })
    expectTypeOf(stack.hyper.estimators).toEqualTypeOf<readonly [readonly ['tree', typeof tree]]>()
    expectTypeOf(stack.hyper.final).toEqualTypeOf<typeof dummy>()
  })

  it('leaves the other hyperparameters as they were', () => {
    expectTypeOf(oneVsRest({ estimator: tree }).hyper).toHaveProperty('estimator')
    expectTypeOf(rfe({ estimator: tree }).hyper.nFeaturesToSelect).toEqualTypeOf<number | undefined>()
    expectTypeOf(sequentialFeatureSelector({ estimator: tree }).hyper.cv).not.toBeUnknown()
    expectTypeOf(baggingClassifier({ estimator: tree }).hyper.nEstimators).toEqualTypeOf<number>()
  })

  it('is any estimator when the wrapper chose it, or after a change', () => {
    expectTypeOf(baggingClassifier().hyper.estimator).toEqualTypeOf<Estimator>()
    expectTypeOf(ransacRegressor().hyper.estimator).toEqualTypeOf<Estimator>()
    expectTypeOf(ransacRegressor({ estimator: dummyRegressor() }).hyper.estimator).toExtend<Estimator>()
    expectTypeOf(oneVsRest({ estimator: tree }).with({}).hyper.estimator).toEqualTypeOf<Estimator>()
    // cloneEstimator keeps the type it is given: a change of the model there is not seen by the compiler
    expectTypeOf(cloneEstimator(oneVsRest({ estimator: tree })).hyper.estimator).toEqualTypeOf<typeof tree>()
  })
})
