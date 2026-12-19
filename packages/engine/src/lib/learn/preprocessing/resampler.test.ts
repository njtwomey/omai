/**
 * Every resampler declares what it can report: switched on, each declared channel is written, and the rows are those of
 * the resampler with nothing switched on.
 */

import { describe, expect, it } from 'vitest'
import type { Resampler } from '../../estimator/bases/resampler.ts'
import { key } from '../../random/index.ts'
import { svc } from '../../svm/index.ts'
import { add, arange, equal, mod, mul, stack, toFlat, where } from '../../tensor/index.ts'
import { chainResamplers, smoteEnn, smoteTomek } from './combined.ts'
import { kMeansSmote, smoten, smotenc, svmSmote } from './oversampling.ts'
import {
  adasyn,
  borderlineSmote,
  nearMiss,
  randomOverSampler,
  randomUnderSampler,
  smote,
  tomekLinks,
} from './resampling.ts'
import {
  allKnn,
  clusterCentroids,
  condensedNearestNeighbour,
  editedNearestNeighbours,
  instanceHardnessThreshold,
  neighbourhoodCleaningRule,
  oneSidedSelection,
  repeatedEditedNearestNeighbours,
} from './undersampling.ts'

const i = arange(48)
const y = where(equal(mod(i, 4), 0), 1, 0)
const x = stack([add(mul(mod(i, 7), 0.5), mul(y, 1.5)), add(mul(mod(i, 5), 0.5), mul(y, 1.5)), mod(i, 3)], 1)
const data = { x, y }

const silent: readonly Resampler[] = [
  randomUnderSampler(),
  randomOverSampler(),
  smote({ kNeighbors: 2 }),
  tomekLinks(),
  editedNearestNeighbours(),
  condensedNearestNeighbour(),
  clusterCentroids(),
  smoten({ kNeighbors: 2 }),
  smotenc({ categorical: [2], kNeighbors: 2 }),
]

const reporting: readonly Resampler[] = [
  borderlineSmote({ kNeighbors: 2 }),
  adasyn({ kNeighbors: 2 }),
  nearMiss(),
  repeatedEditedNearestNeighbours(),
  allKnn(),
  oneSidedSelection(),
  neighbourhoodCleaningRule(),
  instanceHardnessThreshold({ cv: 3 }),
  svmSmote({ svm: svc.with({ kernel: 'rbf' }), kNeighbors: 2 }),
  kMeansSmote({ nClusters: 2, kNeighbors: 2 }),
  chainResamplers('two', [smote({ kNeighbors: 2 }), tomekLinks()]),
  smoteEnn({ smote: smote({ kNeighbors: 2 }) }),
  smoteTomek({ smote: smote({ kNeighbors: 2 }) }),
]

const own = (r: Resampler): string[] => Object.keys(r.channels.fit).filter((name) => name !== 'timing')

describe('the channels of the resamplers', () => {
  it('are declared and empty where the result says all there is', () => {
    expect(silent.map(own)).toEqual(silent.map(() => []))
  })

  it.each(reporting.map((r) => [r.name, r] as const))('%s writes every channel it declares', (_name, r) => {
    const names = own(r)
    expect(names.length).toBeGreaterThan(0)
    const plain = r.fitResample(data, { key: key(3) })
    const seen = r.withObservables({ fit: 'all' }).fitResample(data, { key: key(3) })
    expect(toFlat(seen.x)).toEqual(toFlat(plain.x))
    expect(toFlat(seen.y)).toEqual(toFlat(plain.y))
    const { run } = seen as typeof seen & { readonly run: { readonly events: readonly { readonly name?: string }[] } }
    const written = new Set(run.events.map((e) => e.name))
    expect(names.filter((name) => !written.has(name))).toEqual([])
  })
})
