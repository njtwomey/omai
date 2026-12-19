// The unlabelled marker outside `learn/semi-supervised.ts`: every semi-supervised estimator reads its `unlabelled`
// option through `unlabelledMask`, so -1 can be a class (with NaN or another value marking the unlabelled rows) and the
// fit is the same as with the classes renamed.

import { describe, expect, it } from 'vitest'
import { clusterThenLabel, clusterThenLabelClassifier, semiSupervisedMixture } from '../mixture/index.ts'
import { gcnClassifier, semiSupervisedClassifier } from '../networks/index.ts'
import { cast, toFlat } from '../tensor/index.ts'
import { unlabelledMask } from './semi-supervised.ts'

const x = [[0], [1], [2], [3], [10], [11], [12], [13]]
// Classes 0 and 1, unlabelled rows -1 (the default marker).
const usual = [0, -1, 0, -1, 1, -1, 1, -1]
// The same problem with classes -1 and 1, unlabelled rows NaN or 99.
const rename = (marker: number): number[] => usual.map((v) => (v === -1 ? marker : v === 0 ? -1 : v))
const back = (labels: readonly number[]): number[] => labels.map((v) => (v === -1 ? 0 : v))

const graph = [
  [0, 1, 1, 0, 0, 0],
  [1, 0, 1, 0, 0, 0],
  [1, 1, 0, 1, 0, 0],
  [0, 0, 1, 0, 1, 1],
  [0, 0, 0, 1, 0, 1],
  [0, 0, 0, 1, 1, 0],
]

describe('unlabelledMask', () => {
  it('marks the marker and NaN, and only NaN when NaN is the marker', () => {
    expect(toFlat(cast(unlabelledMask([0, -1, Number.NaN, 2]), 'int32'))).toEqual([0, 1, 1, 0])
    expect(toFlat(cast(unlabelledMask([0, -1, Number.NaN, 2], Number.NaN), 'int32'))).toEqual([0, 0, 1, 0])
    expect(toFlat(cast(unlabelledMask([0, 99, -1], 99), 'int32'))).toEqual([0, 1, 0])
  })
})

describe('the unlabelled option of the semi-supervised estimators outside learn', () => {
  for (const marker of [Number.NaN, 99]) {
    it(`semiSupervisedMixture takes -1 as a class with unlabelled: ${marker}`, () => {
      const base = semiSupervisedMixture({ covarianceType: 'diag' }).fit({ x, y: usual })
      const other = semiSupervisedMixture({ covarianceType: 'diag', unlabelled: marker }).fit({ x, y: rename(marker) })
      expect(back(other.transduction)).toEqual(base.transduction)
      expect(other.transduction).toContain(-1)
    })

    it(`clusterThenLabelClassifier takes -1 as a class with unlabelled: ${marker}`, () => {
      const base = clusterThenLabelClassifier().fit({ x, y: usual })
      const other = clusterThenLabelClassifier({ unlabelled: marker }).fit({ x, y: rename(marker) })
      expect(back(other.transduction)).toEqual(base.transduction)
    })

    it(`clusterThenLabel takes -1 as a class with unlabelled: ${marker}`, () => {
      const resp = [
        [1, 0],
        [0, 1],
        [0.9, 0.1],
        [0.1, 0.9],
      ]
      const named = clusterThenLabel(resp, [-1, 1, marker, marker], { unlabelled: marker })
      expect(toFlat(named.clusterClass)).toEqual([-1, 1])
      expect(toFlat(named.proba([[0.25, 0.75]]))).toEqual([0.25, 0.75])
    })

    it(`semiSupervisedClassifier takes -1 as a class with unlabelled: ${marker}`, () => {
      const base = semiSupervisedClassifier({ steps: 60 }).fit({ x, y: usual })
      const other = semiSupervisedClassifier({ steps: 60, unlabelled: marker }).fit({ x, y: rename(marker) })
      expect(back(other.transduction)).toEqual(base.transduction)
    })

    it(`gcnClassifier takes -1 as a class with unlabelled: ${marker}`, () => {
      const y = [0, -1, -1, -1, -1, 1]
      const base = gcnClassifier({ steps: 30 }).fit({ x: graph, y })
      const renamed = y.map((v) => (v === -1 ? marker : v === 0 ? -1 : v))
      const other = gcnClassifier({ steps: 30, unlabelled: marker }).fit({ x: graph, y: renamed })
      expect(back(other.transduction)).toEqual(base.transduction)
    })
  }

  it('reads -1 as the unlabelled marker by default', () => {
    expect(semiSupervisedMixture().fit({ x, y: usual }).transduction).toEqual([0, 0, 0, 0, 1, 1, 1, 1])
  })
})
