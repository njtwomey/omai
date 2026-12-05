// The density clusterers fitted before the k-th smallest of a distance row was found by a bounded selection instead of a full
// sort, pinned bit for bit: a hash of every state of OPTICS and HDBSCAN, of their tapes, and of the fitted parameters. The
// data have many equal distances (a grid, repeated points), the case where a selection can break ties differently. The pins
// were taken from the code before the change.
import { describe, expect, it } from 'vitest'
import { hashOf, tapePin, trajectoryPin } from '../../testing/pins.ts'
import { distanceMatrix } from '../distances/index.ts'
import type { Fitted } from '../learn/estimator.ts'
import { key, normal } from '../random/index.ts'
import { fromStorage, toFlat } from '../tensor/index.ts'
import { stateToJson } from '../trace/index.ts'
import {
  estimateBandwidth,
  hdbscan,
  hdbscanAlgorithm,
  hdbscanEstimator,
  optics,
  opticsAlgorithm,
  opticsOrdering,
} from './density.ts'

const PINS: Record<string, string> = {
  'optics/minSamples4/states': '56 completed d371cdaef256042c',
  'optics/minSamples4/tape': '56 completed 58f40db17ff081b5',
  'optics/maxEps/states': '56 completed c2755adfea91793b',
  'optics/all/states': '56 completed 5452afd20d124582',
  'optics/one/states': '56 completed a46118161dfc6916',
  'optics/ordering': 'cafdd4069dd302f4',
  'optics/fit': '89bd9be1adbaba9f',
  'optics/precomputed': '0b43ec0bfdb0b26f',
  'hdbscan/mcs4/states': '106 converged ea462290224f39a8',
  'hdbscan/mcs4/tape': '106 converged 0268dac23b4abae2',
  'hdbscan/samples7/states': '107 converged 7254e79710538ec7',
  'hdbscan/samples1/states': '117 converged d3fd41213e19961f',
  'hdbscan/result': '07dedd152080419b',
  'hdbscan/fit': 'e4e2fbbd73340407',
  'bandwidth/0.05': '0.5570854897394671',
  'bandwidth/0.1': '1.1223061465807478',
  'bandwidth/0.3': '2.1474921819097177',
  'bandwidth/0.5': '2.971016374570035',
  'bandwidth/0.9': '4.845743629218986',
  'bandwidth/1': '6.3266150038024405',
  'optics/session/plain/at-5': '804ef2977cc193cd',
  'optics/session/plain/at-12': 'bb6b21940a6a3ea0',
  'optics/session/plain/at-5-later': '804ef2977cc193cd',
  'optics/session/plain/at-30': 'afff4ce7c93e2f17',
  'optics/session/plain/head': '89bd9be1adbaba9f',
  'optics/session/plain/head-again': '89bd9be1adbaba9f',
  'optics/session/plain/fit': '89bd9be1adbaba9f',
  'optics/session/maxEps/at-5': '1999eccc2dfc3b92',
  'optics/session/maxEps/at-12': 'e5fb4f3d22ebffb9',
  'optics/session/maxEps/at-5-later': '1999eccc2dfc3b92',
  'optics/session/maxEps/at-30': '45e892a7a1463ed5',
  'optics/session/maxEps/head': '76b8fa3af7d911de',
  'optics/session/maxEps/head-again': '76b8fa3af7d911de',
  'optics/session/maxEps/fit': '76b8fa3af7d911de',
  'optics/session/manhattan/at-5': '8d9105e73bee3529',
  'optics/session/manhattan/at-12': '1227e2922847da80',
  'optics/session/manhattan/at-5-later': '8d9105e73bee3529',
  'optics/session/manhattan/at-30': 'bccfa00a0a85c822',
  'optics/session/manhattan/head': 'b68414b94773b66f',
  'optics/session/manhattan/head-again': 'b68414b94773b66f',
  'optics/session/manhattan/fit': 'b68414b94773b66f',
}

/** Compare a pin with the value taken from the code before the speed fix (an unset pin fails and prints its value). */
function expectPin(name: string, actual: string): void {
  const want = PINS[name]
  if (want === undefined) throw new Error(`PIN ${name} ${actual}`)
  expect(actual, name).toBe(want)
}

/** A grid of integer points with repeated rows (many equal distances) and a scatter of normal points. */
function points(seed: number): number[][] {
  const grid = Array.from({ length: 36 }, (_, i) => [i % 6, Math.floor(i / 6)])
  const repeats = [grid[0], grid[0], grid[7], grid[7], grid[7], grid[20]] as number[][]
  const g = toFlat(normal(key(seed), [14, 2]))
  const scatter = Array.from({ length: 14 }, (_, i) => [2.5 + 2 * (g[2 * i] ?? 0), 2.5 + 2 * (g[2 * i + 1] ?? 0)])
  return [...grid, ...repeats, ...scatter]
}

const X = points(7)
const n = X.length

const fit = (f: Fitted): string => hashOf(JSON.stringify(stateToJson(f.params)))

describe('OPTICS, pinned', () => {
  it('the algorithm: every state and its tape', () => {
    expectPin('optics/minSamples4/states', trajectoryPin(opticsAlgorithm(X, { minSamples: 4 }), n))
    expectPin('optics/minSamples4/tape', tapePin(opticsAlgorithm(X, { minSamples: 4 }), n))
    expectPin('optics/maxEps/states', trajectoryPin(opticsAlgorithm(X, { minSamples: 3, maxEps: 1.5 }), n))
    expectPin('optics/all/states', trajectoryPin(opticsAlgorithm(X, { minSamples: n }), n))
    expectPin('optics/one/states', trajectoryPin(opticsAlgorithm(X, { minSamples: 1 }), n))
  })

  it('the ordering, the estimator and a precomputed matrix', () => {
    const o = opticsOrdering(X, { minSamples: 5 })
    expectPin('optics/ordering', hashOf(JSON.stringify(stateToJson(o))))
    expectPin('optics/fit', fit(optics.with({ minSamples: 4, eps: 1.2 }).fit({ x: X })))
    const { data } = distanceMatrix(X, 'manhattan')
    const dist = fromStorage(data, [n, n], 'float64')
    const p = opticsOrdering(dist, { minSamples: 6, metric: 'precomputed' })
    expectPin('optics/precomputed', hashOf(JSON.stringify(stateToJson(p))))
  })
})

describe('HDBSCAN and the mean-shift bandwidth, pinned', () => {
  it('the algorithm: every state and its tape', () => {
    expectPin('hdbscan/mcs4/states', trajectoryPin(hdbscanAlgorithm(X, { minClusterSize: 4 }), 3 * n + 5))
    expectPin('hdbscan/mcs4/tape', tapePin(hdbscanAlgorithm(X, { minClusterSize: 4 }), 3 * n + 5))
    expectPin('hdbscan/samples7/states', trajectoryPin(hdbscanAlgorithm(X, { minSamples: 7 }), 3 * n + 5))
    expectPin(
      'hdbscan/samples1/states',
      trajectoryPin(hdbscanAlgorithm(X, { minClusterSize: 3, minSamples: 1 }), 3 * n + 5),
    )
  })

  it('the result function and the estimator', () => {
    expectPin('hdbscan/result', hashOf(JSON.stringify(stateToJson(hdbscan(X, { minClusterSize: 5 })))))
    expectPin('hdbscan/fit', fit(hdbscanEstimator.with({ minClusterSize: 4 }).fit({ x: X })))
  })

  it.each([0.05, 0.1, 0.3, 0.5, 0.9, 1])('the mean-shift bandwidth at quantile %s', (q) => {
    expectPin(`bandwidth/${q}`, String(estimateBandwidth(X, q)))
  })
})

describe('the OPTICS estimator read through a session, pinned', () => {
  it('fitted values at earlier and later steps, and a fit with a bounded radius', () => {
    const base = { minSamples: 4, eps: 1.2 }
    for (const [name, hyper] of [
      ['plain', base],
      ['maxEps', { ...base, maxEps: 1.5 }],
      ['manhattan', { ...base, metric: 'manhattan' as const, eps: 1.6 }],
    ] as const) {
      const s = optics.with(hyper).session({ x: X }, { key: key(0), logs: 'all' })
      s.advance({ steps: 12 })
      const at = (t: number): string => hashOf(JSON.stringify(stateToJson(s.fittedAt(t).params)))
      expectPin(`optics/session/${name}/at-5`, at(5))
      expectPin(`optics/session/${name}/at-12`, at(12))
      s.advance({ steps: 60 })
      expectPin(`optics/session/${name}/at-5-later`, at(5))
      expectPin(`optics/session/${name}/at-30`, at(30))
      expectPin(`optics/session/${name}/head`, at(s.t))
      expectPin(`optics/session/${name}/head-again`, at(s.t))
      expectPin(`optics/session/${name}/fit`, fit(optics.with(hyper).fit({ x: X })))
    }
  })
})
