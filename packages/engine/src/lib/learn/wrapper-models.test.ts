import { describe, expect, it } from 'vitest'
import { adaBoostClassifier, baggingClassifier, baggingRegressor, stackingClassifier } from '../ensembles/index.ts'
import { holding } from '../estimator/estimator.ts'
import { ransacRegressor } from '../linear/index.ts'
import { decisionTreeClassifier } from '../trees/index.ts'
import { dummyClassifier, dummyRegressor } from './dummy.ts'
import { oneVsRest } from './multiclass.ts'

describe('holding', () => {
  it('gives the wrapper back when it holds the model, and refuses another', () => {
    const base = dummyClassifier()
    const wrapper = oneVsRest({ estimator: base })
    expect(holding(wrapper, 'estimator', base)).toBe(wrapper)
    expect(() => holding(wrapper, 'estimator', dummyClassifier())).toThrow('is not the model given')
  })

  it('is met by the wrappers that fill in a model of their own', () => {
    const tree = decisionTreeClassifier({ maxDepth: 1 })
    expect(baggingClassifier({ estimator: tree }).hyper.estimator).toBe(tree)
    expect(adaBoostClassifier({ estimator: tree }).hyper.estimator).toBe(tree)
    expect(baggingClassifier().hyper.estimator).toBeDefined()
    expect(baggingRegressor().hyper.estimator).toBeDefined()
    expect(ransacRegressor().hyper.estimator).toBeDefined()
    const base = dummyRegressor()
    expect(ransacRegressor({ estimator: base }).hyper.estimator).toBe(base)
    const final = dummyClassifier()
    const stack = stackingClassifier({ estimators: [['tree', tree]], final })
    expect(stack.hyper.final).toBe(final)
    expect(stack.hyper.estimators[0]?.[1]).toBe(tree)
  })
})
