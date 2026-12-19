// One construction shape (code review P2-D2, P2-07): wrappers take their model under `estimator` in one options
// object, selectors take options, and resamplers carry `hyper` and `with` as every estimator does.
import { describe, expect, it } from 'vitest'
import { toFlat } from '../tensor/index.ts'
import { fRegression, selectKBest, varianceThreshold } from './feature-selection.ts'
import { stabilitySelection } from './feature-selection-wrappers.ts'
import { oneVsRest } from './multiclass.ts'
import { classifierChain } from './multilabel.ts'
import { kNeighboursClassifier } from './neighbours.ts'
import { coTeaching } from './noisy-labels.ts'
import { smoteTomek } from './preprocessing/combined.ts'
import { nearMiss, smote } from './preprocessing/resampling.ts'
import { selfTraining } from './semi-supervised.ts'

describe('one construction shape', () => {
  it('wrappers hold their model under estimator and change knobs through with', () => {
    const base = kNeighboursClassifier({ nNeighbors: 1 })
    expect(oneVsRest({ estimator: base }).hyper.estimator).toBe(base)
    expect(selfTraining({ estimator: base, threshold: 0.9 }).hyper.estimator).toBe(base)
    expect(selfTraining({ estimator: base }).with({ threshold: 0.6 }).hyper.threshold).toBe(0.6)
    expect(coTeaching({ estimator: base }).hyper.estimator).toBe(base)
    expect(classifierChain({ estimator: base }).hyper.estimator).toBe(base)
    const sel = selectKBest({ scoreFunc: fRegression, k: 1 })
    expect(stabilitySelection({ estimator: sel }).hyper.estimator).toBe(sel)
  })

  it('varianceThreshold takes its threshold as an option and with changes it', () => {
    const x = [
      [1, 0],
      [1, 2],
      [2, 4],
    ]
    expect(varianceThreshold({ threshold: 2 }).fit({ x }).support).toEqual([false, true])
    expect(varianceThreshold().with({ threshold: 2 }).fit({ x }).support).toEqual([false, true])
    expect(varianceThreshold().fit({ x }).support).toEqual([true, true])
  })

  it('resamplers carry hyper and with, and with keeps the chosen channels', () => {
    const x = [[0], [0.1], [0.2], [0.3], [0.4], [0.5], [5], [5.1], [5.2]]
    const y = [0, 0, 0, 0, 0, 0, 1, 1, 1]
    const s = smote({ kNeighbors: 1 })
    expect(s.hyper).toEqual({ kNeighbors: 1 })
    expect(s.with({ kNeighbors: 2 }).hyper).toEqual({ kNeighbors: 2 })
    const counts = toFlat(s.with({ kNeighbors: 2 }).fitResample({ x, y }).y).filter((v) => v === 1)
    expect(counts).toHaveLength(6)
    expect(nearMiss().with({ version: 2 }).hyper).toEqual({ version: 2 })
    expect(smoteTomek().hyper).toEqual({})
    const watched = nearMiss().with({ version: 3 }).withObservables({ fit: 'all' })
    expect(Object.keys(watched.fitResample({ x, y }).observed).length).toBeGreaterThan(0)
  })
})
