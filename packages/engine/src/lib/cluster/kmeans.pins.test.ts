// Mini-batch k-means fitted before the batch was gathered as one block and the labels were computed on demand, pinned bit for
// bit: a hash of every state of the algorithm and of its tape, and of the fitted parameters of the estimator (restarts
// included, which compare the states' inertia). The pins were taken from the code before the change.
import { describe, expect, it } from 'vitest'
import { hashOf, tapePin, trajectoryPin } from '../../testing/pins.ts'
import { key, normal } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { stateToJson } from '../trace/index.ts'
import { miniBatchKMeans, miniBatchKMeansAlgorithm } from './kmeans.ts'

const PINS: Record<string, string> = {
  'mbk/batch-20/states': '25 completed fc04559e53148492',
  'mbk/batch-20/tape': '25 completed b00c54fd6c94c0e7',
  'mbk/batch-1/states': '25 completed 65ab89313b5af62f',
  'mbk/batch-1/tape': '25 completed ec19a68c861ff652',
  'mbk/batch-as-large-as-the-data/states': '25 completed c7887649443fd4af',
  'mbk/batch-as-large-as-the-data/tape': '25 completed c1c0177b9d5c724f',
  'mbk/batch-larger-than-the-data/states': '25 completed c7887649443fd4af',
  'mbk/batch-larger-than-the-data/tape': '25 completed c1c0177b9d5c724f',
  'mbk/batch-7.9/states': '25 completed ea66e0572e23513b',
  'mbk/batch-7.9/tape': '25 completed d581a016d2671dba',
  'mbk/fit': '46fd433656b65eb0',
  'mbk/predict': 'fd89c67d0be49723',
  'mbk/score': '-56.241896679915314',
  'mbk/fit-once': 'dd512cbfd4082acf',
  'mbk/session/state': 'ddc7323686cc01a2',
  'mbk/session/tape': 'eb3eb4f58e60c439',
  'mbk/session/fitted': 'e8c6a64b21ef5075',
}

/** Compare a pin with the value taken from the code before the speed fix (an unset pin fails and prints its value). */
function expectPin(name: string, actual: string): void {
  const want = PINS[name]
  if (want === undefined) throw new Error(`PIN ${name} ${actual}`)
  expect(actual, name).toBe(want)
}

/** Three blobs of normal points, the first two overlapping. */
function blobs(seed: number, n: number): number[][] {
  const g = toFlat(normal(key(seed), [n, 3]))
  return Array.from({ length: n }, (_, i) => {
    const c = i % 3
    return [3 * c + 0.9 * (g[3 * i] ?? 0), (c === 1 ? 2 : -1) + 0.9 * (g[3 * i + 1] ?? 0), 0.5 * (g[3 * i + 2] ?? 0)]
  })
}

const X = blobs(3, 90)
const init = [
  [0, 0, 0],
  [3, 2, 0],
  [6, -1, 0],
]

describe('mini-batch k-means, pinned', () => {
  it.each([
    ['batch 20', 20],
    ['batch 1', 1],
    ['batch as large as the data', 90],
    ['batch larger than the data', 500],
    ['batch 7.9', 7.9],
  ])('the algorithm, %s: every state and its tape', (name, batch) => {
    const tag = name.replaceAll(' ', '-')
    expectPin(`mbk/${tag}/states`, trajectoryPin(miniBatchKMeansAlgorithm(X, init, batch), 25))
    expectPin(`mbk/${tag}/tape`, tapePin(miniBatchKMeansAlgorithm(X, init, batch), 25))
  })

  it('the estimator: parameters, predictions and the best of three restarts', () => {
    const est = miniBatchKMeans.with({ nClusters: 3, batchSize: 16, maxIter: 20, nInit: 3 })
    const f = est.fit({ x: X }, { key: key(2) })
    expectPin('mbk/fit', hashOf(JSON.stringify(stateToJson(f.params))))
    expectPin('mbk/predict', hashOf(JSON.stringify(Array.from(toFlat(f.predict(blobs(9, 30)))))))
    expectPin('mbk/score', String(f.score?.({ x: blobs(9, 30) })))
    const once = miniBatchKMeans.with({ nClusters: 4, batchSize: 10, maxIter: 12 }).fit({ x: X }, { key: key(5) })
    expectPin('mbk/fit-once', hashOf(JSON.stringify(stateToJson(once.params))))
  })

  it('a session: the last state, the tape and the fitted value', () => {
    const s = miniBatchKMeans
      .with({ nClusters: 3, batchSize: 16, maxIter: 12 })
      .session({ x: X }, { key: key(4), mode: 'eager' })
    s.advance({ steps: 12 })
    expectPin('mbk/session/state', hashOf(JSON.stringify(stateToJson(s.stateAt(12)))))
    expectPin('mbk/session/tape', hashOf(JSON.stringify(stateToJson(s.run().events))))
    expectPin('mbk/session/fitted', hashOf(JSON.stringify(stateToJson(s.fittedAt(12).params))))
  })
})
