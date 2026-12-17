import { describe, expect, it } from 'vitest'
import { decisionTreeClassifier } from '../trees/index.ts'
import { gridReduction } from './in-processing.ts'

const x = [[0], [1], [2], [3], [0.5], [1.5], [2.5], [3.5]]
const data = { x, labels: [0, 0, 1, 1, 0, 1, 1, 1], groups: [0, 0, 0, 0, 1, 1, 1, 1] }

describe('the members of a reduction', () => {
  it('report what the estimator has switched on, and the constant reports nothing', () => {
    const tree = decisionTreeClassifier({ maxDepth: 2 }).withObservables({ fit: { 'tree/search': true } })
    const points = gridReduction(tree, data, { gridSize: 5 })
    for (const { fitted } of points) {
      if (fitted.estimator === 'constant') expect(fitted.observed).toBeUndefined()
      else expect(fitted.observed?.['tree/search']).toBeDefined()
    }
    expect(points.some((p) => p.fitted.estimator !== 'constant')).toBe(true)
  })
})
