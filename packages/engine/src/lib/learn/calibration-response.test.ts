import { describe, expect, it } from 'vitest'
import { gaussianNB } from '../../testing/learn.ts'
import { toFlat } from '../tensor/index.ts'
import { calibratedClassifierCV } from './calibration.ts'
import { stratifiedKFold } from './model-selection/splitters.ts'
import { naiveBayes } from './naive-bayes.ts'

// What the calibrators are fitted to is an option (review P2-15): naiveBayes has a decision function where
// scikit-learn's GaussianNB has none, so with response 'proba' the calibrated naive Bayes is scikit-learn's. The
// reference is the golden-tested GaussianNB of the test helpers, which has only predictProba.
const x = [
  [0.1, 1.2],
  [0.5, 0.7],
  [1.1, 0.3],
  [1.9, 2.2],
  [2.4, 1.1],
  [3.1, 2.9],
  [0.3, 2.5],
  [2.2, 0.1],
  [1.5, 1.6],
  [2.8, 0.9],
  [0.9, 1.9],
  [3.3, 3.1],
  [1.2, 2.8],
  [2.6, 2.4],
  [0.4, 0.2],
  [3.0, 1.5],
]
const y = [0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
const q = [
  [1, 1],
  [2, 2],
  [0, 3],
  [3, 0],
]

describe('calibratedClassifierCV response', () => {
  it("over naive Bayes with response 'proba' calibrates the probabilities, as scikit-learn does", () => {
    const reference = toFlat(
      calibratedClassifierCV({ estimator: gaussianNB(), cv: stratifiedKFold(4) })
        .fit({ x, y })
        .predictProba(q),
    )
    const byProba = toFlat(
      calibratedClassifierCV({ estimator: naiveBayes(), cv: stratifiedKFold(4), response: 'proba' })
        .fit({ x, y })
        .predictProba(q),
    )
    for (const [i, v] of byProba.entries()) expect(v).toBeCloseTo(reference[i] ?? Number.NaN, 8)
  })

  it("'auto' keeps the decision function when there is one, which gives other numbers", () => {
    const auto = toFlat(
      calibratedClassifierCV({ estimator: naiveBayes(), cv: stratifiedKFold(4) })
        .fit({ x, y })
        .predictProba(q),
    )
    const byProba = toFlat(
      calibratedClassifierCV({ estimator: naiveBayes(), cv: stratifiedKFold(4), response: 'proba' })
        .fit({ x, y })
        .predictProba(q),
    )
    expect(Math.abs((auto[0] ?? 0) - (byProba[0] ?? 0))).toBeGreaterThan(1e-3)
  })

  it('refuses an unknown option, naming it', () => {
    expect(() => calibratedClassifierCV({ estimator: naiveBayes(), respones: 'proba' } as never)).toThrow(/respones/)
  })
})
