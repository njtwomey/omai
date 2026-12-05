// Agglomerative clustering before the working matrix was updated in place and the closest pair was read from cached row minima,
// pinned bit for bit: a hash of every state of the algorithm for every linkage (on data with many equal distances: a grid, repeated
// points, integer positions), of its tapes (with a checkpoint at every step, which is where a state that a later step changed
// in place would show), of the linkage matrices and of the estimator's parameters, states and checkpoints in a session. The pins
// were taken from the code before the change.
import { describe, expect, it } from 'vitest'
import { hashOf, tapePin, trajectoryPin } from '../../testing/pins.ts'
import { distanceMatrix } from '../distances/index.ts'
import { key, normal } from '../random/index.ts'
import { fromStorage, toFlat } from '../tensor/index.ts'
import { checkpointEvery, policies, recorder, runAlgorithm, stateToJson } from '../trace/index.ts'
import { agglomerativeAlgorithm, agglomerativeClustering, type Linkage, linkageMatrix } from './hierarchical.ts'

const PINS: Record<string, string> = {
  'single/states': '55 completed 8e9d8510668cb994',
  'single/matrix': '9d9f7eda019fc918',
  'single/line/states': '23 completed a27bae6cb2b4722a',
  'single/line/matrix': '53c1831180a9871f',
  'complete/states': '55 completed 5044915d15764a11',
  'complete/matrix': 'df9d6c4afc8a1c14',
  'complete/line/states': '23 completed a1eda8ee9c9644b6',
  'complete/line/matrix': '072dd68f7462037d',
  'average/states': '55 completed f067249dfbcb84cd',
  'average/matrix': '91d54076ac6775f4',
  'average/line/states': '23 completed 07cef99e6508dc28',
  'average/line/matrix': '9c26bd0b75b00697',
  'weighted/states': '55 completed 88f3cbee5ea62038',
  'weighted/matrix': 'f40cd1db3f501911',
  'weighted/line/states': '23 completed ad78cd6aecee80d2',
  'weighted/line/matrix': '9b4eaa7a445a7dcc',
  'ward/states': '55 completed 6f09e06bd7ce34ad',
  'ward/matrix': '027d21536de6bb43',
  'ward/line/states': '23 completed 27c8a13b543c5d33',
  'ward/line/matrix': '2d3d1f6bdd5f6341',
  'centroid/states': '55 completed 42cd4af4071cd4a8',
  'centroid/matrix': 'bf2ca9bef0b6fa52',
  'centroid/line/states': '23 completed f5ca86aa8500f0ec',
  'centroid/line/matrix': 'ecfde88ec67377f2',
  'median/states': '55 completed 9c2a5e2edf00afda',
  'median/matrix': 'd787fe1981dbffef',
  'median/line/states': '23 completed ad78cd6aecee80d2',
  'median/line/matrix': '9b4eaa7a445a7dcc',
  'ward/tape': '55 completed 31fa3d3e05640b50',
  'ward/checkpoints': '55 completed 50dde1149b61cb3e',
  'ward/line/checkpoints': '23 completed 9a88c7380a55c766',
  'single/tape': '55 completed bf4586d236a3b8be',
  'single/checkpoints': '55 completed e21ad1d3e3eb4ba1',
  'single/line/checkpoints': '23 completed cbaa35309cdbb5ac',
  'median/tape': '55 completed 4461f8ff62835fa3',
  'median/checkpoints': '55 completed 6cf4737685adbcb6',
  'median/line/checkpoints': '23 completed 7b7b0185a8b3f455',
  manhattan: '55 completed 14cec292df309d1a',
  precomputed: '55 completed 0ff5b78f681bc98b',
  two: '1 completed 29189e76afbe6754',
  early: '11 completed 1a04e34f1c3b6617',
  'fit/ward': 'a52cc6d40653b044',
  'fit/single-threshold': '9256dc5fd309402b',
  'session/head': '2756c40137b273f1',
  'session/stateAt-7-then-later': '5aee3e5af8d3bdb8',
  'session/stateAt-7-again': '5aee3e5af8d3bdb8',
  'session/stateAt-20': '4f1fa1de908d71e6',
  'session/fittedAt-12': 'c46fcd18606868a8',
  'session/tape': '5e42acf4e6911c64',
}

/** Compare a pin with the value taken from the code before the speed fix (an unset pin fails and prints its value). */
function expectPin(name: string, actual: string): void {
  const want = PINS[name]
  if (want === undefined) throw new Error(`PIN ${name} ${actual}`)
  expect(actual, name).toBe(want)
}

const LINKAGES: readonly Linkage[] = ['single', 'complete', 'average', 'weighted', 'ward', 'centroid', 'median']

/** A grid of integer points with repeated rows (many equal distances) and a scatter of normal points. */
function points(seed: number): number[][] {
  const grid = Array.from({ length: 36 }, (_, i) => [i % 6, Math.floor(i / 6)])
  const repeats = [grid[0], grid[0], grid[7], grid[7], grid[7], grid[20]] as number[][]
  const g = toFlat(normal(key(seed), [14, 2]))
  const scatter = Array.from({ length: 14 }, (_, i) => [2.5 + 2 * (g[2 * i] ?? 0), 2.5 + 2 * (g[2 * i + 1] ?? 0)])
  return [...grid, ...repeats, ...scatter]
}

/** Integer positions on a line with repeats: runs of equal distances, and zero distances between the copies. */
const LINE: number[][] = [0, 1, 1, 2, 4, 4, 4, 5, 7, 8, 8, 9, 11, 12, 12, 12, 13, 15, 16, 16, 17, 19, 20, 20].map(
  (v) => [v],
)

const X = points(7)
const n = X.length

/** The tape with a checkpoint after every step, as one hash. */
function checkpointedTape(alg: ReturnType<typeof agglomerativeAlgorithm>, steps: number): string {
  const rec = recorder()
  const r = runAlgorithm(alg, { maxSteps: steps, tracer: rec, policy: checkpointEvery(1, policies.teaching) })
  return `${r.steps} ${r.status} ${hashOf(JSON.stringify(rec.run().events))}`
}

describe('agglomerative clustering, pinned', () => {
  it.each(LINKAGES)('%s linkage: every state, the linkage matrix and the data with equal distances', (linkage) => {
    expectPin(`${linkage}/states`, trajectoryPin(agglomerativeAlgorithm(X, { linkage }), n))
    expectPin(`${linkage}/matrix`, hashOf(JSON.stringify(linkageMatrix(X, linkage))))
    expectPin(`${linkage}/line/states`, trajectoryPin(agglomerativeAlgorithm(LINE, { linkage }), LINE.length))
    expectPin(`${linkage}/line/matrix`, hashOf(JSON.stringify(linkageMatrix(LINE, linkage))))
  })

  it.each(['ward', 'single', 'median'] as const)(
    '%s linkage: the tape under the teaching policy and with checkpoints',
    (linkage) => {
      expectPin(`${linkage}/tape`, tapePin(agglomerativeAlgorithm(X, { linkage }), n))
      expectPin(`${linkage}/checkpoints`, checkpointedTape(agglomerativeAlgorithm(X, { linkage }), n))
      expectPin(`${linkage}/line/checkpoints`, checkpointedTape(agglomerativeAlgorithm(LINE, { linkage }), LINE.length))
    },
  )

  it('other metrics, a precomputed matrix, two points, and a run that stops early', () => {
    expectPin('manhattan', trajectoryPin(agglomerativeAlgorithm(X, { linkage: 'average', metric: 'manhattan' }), n))
    const { data } = distanceMatrix(X, 'chebyshev')
    const dist = fromStorage(data, [n, n], 'float64')
    expectPin(
      'precomputed',
      trajectoryPin(agglomerativeAlgorithm(dist, { linkage: 'complete', metric: 'precomputed' }), n),
    )
    expectPin('two', trajectoryPin(agglomerativeAlgorithm([[0], [3]], { linkage: 'ward' }), 5))
    expectPin('early', trajectoryPin(agglomerativeAlgorithm(X, { linkage: 'ward' }), 11))
  })

  it('the estimator: the fit, a cut by height, and a session read at earlier steps after it has moved on', () => {
    const fit = (h: Parameters<typeof agglomerativeClustering.with>[0]): string =>
      hashOf(JSON.stringify(stateToJson(agglomerativeClustering.with(h).fit({ x: X }).params)))
    expectPin('fit/ward', fit({ nClusters: 4, linkage: 'ward' }))
    expectPin('fit/single-threshold', fit({ linkage: 'single', distanceThreshold: 1.2 }))
    const s = agglomerativeClustering
      .with({ nClusters: 3, linkage: 'average' })
      .session({ x: X }, { key: key(0), logs: 'all' })
    s.advance({ steps: 20 })
    const early = hashOf(JSON.stringify(stateToJson(s.stateAt(7))))
    s.advance({ steps: 30 })
    expectPin('session/head', hashOf(JSON.stringify(stateToJson(s.state))))
    expectPin('session/stateAt-7-then-later', early)
    expectPin('session/stateAt-7-again', hashOf(JSON.stringify(stateToJson(s.stateAt(7)))))
    expectPin('session/stateAt-20', hashOf(JSON.stringify(stateToJson(s.stateAt(20)))))
    expectPin('session/fittedAt-12', hashOf(JSON.stringify(stateToJson(s.fittedAt(12).params))))
    expectPin('session/tape', hashOf(JSON.stringify(s.run().events)))
  })
})
