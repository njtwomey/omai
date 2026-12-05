// Spectral clustering and the spectral start of kernel k-means before their eigenproblem was shared by the restarts of the k-means
// and by the replays of a session, pinned bit for bit: the embedding, every state and the tape of the algorithm, the fitted
// parameters and the tape of a fit (four starts of the k-means on one embedding), a session read at earlier steps, and the
// relaxation labels of kernel k-means with their fits. Every pin is also asked a second time, which is where a memo
// would answer. The pins were taken from the code before the change.
import { describe, expect, it } from 'vitest'
import { bitExact, hashOf, tapePin, trajectoryPin } from '../../testing/pins.ts'
import { key, normal } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { stateToJson } from '../trace/index.ts'
import { kernelKMeans, spectralRelaxation } from './kmeans-variants.ts'
import { spectralClustering, spectralClusteringAlgorithm, spectralClusteringEmbedding } from './spectral.ts'

const PINS: Record<string, string> = {
  'embedding/rbf': '72b49ef8dc20024a',
  'embedding/nn': 'cc2205b54e644f3f',
  'embedding/default': 'f8fdf3a8b2937784',
  'algorithm/rings/states': '4 converged f3476f485941d3e4',
  'algorithm/rings/tape': '4 converged d511455a328ab48e',
  'algorithm/blobs/states': '4 converged 83e1d41f805869b9',
  'fit/rings/params': 'bce30d66eaad6be4',
  'fit/rings/tape': 'c559be81ade5e04b',
  'fit/blobs/params': 'b1d2b69dcde2f7dd',
  'fit/blobs/tape': '19d950dbe9b9b1b7',
  'session/stateAt-1': 'f7fcc24fbc7e231d',
  'session/stateAt-1-again': 'f7fcc24fbc7e231d',
  'session/fittedAt-2': 'bce30d66eaad6be4',
  'session/head': 'bce30d66eaad6be4',
  'session/tape': '8447884c521417ae',
  'relaxation/rings': '1dfdce8597d531e3',
  'relaxation/rings-other-key': '1dfdce8597d531e3',
  'relaxation/blobs': '0d135a8153df0bdf',
  'kernel/rings/params': '3aaf4c0bb8217e4f',
  'kernel/rings/tape': '055487925644273e',
  'kernel/blobs/params': 'a8a7d239da990079',
  'kernel/rings/plain-params': '742d5cd9e42917fb',
}

/** Compare a pin with the value taken from the code before the speed fix (an unset pin fails and prints its value). */
function expectPin(name: string, actual: string): void {
  const want = PINS[name]
  if (want === undefined) throw new Error(`PIN ${name} ${actual}`)
  expect(actual, name).toBe(want)
}

/** Three blobs of normal points. */
function blobs(seed: number, n: number): number[][] {
  const g = toFlat(normal(key(seed), [n, 2]))
  return Array.from({ length: n }, (_, i) => {
    const c = i % 3
    return [1.2 * c + 0.8 * (g[2 * i] ?? 0), (c === 1 ? 1 : -0.5) + 0.8 * (g[2 * i + 1] ?? 0)]
  })
}

/** Two rings (radius 1 and 3) with a little noise, which k-means cannot separate and spectral clustering can. */
function rings(seed: number, n: number): number[][] {
  const g = toFlat(normal(key(seed), [n, 2]))
  return Array.from({ length: n }, (_, i) => {
    const r = i % 2 === 0 ? 1 : 3
    const a = (2 * Math.PI * Math.floor(i / 2)) / (n / 2)
    return [r * Math.cos(a) + 0.05 * (g[2 * i] ?? 0), r * Math.sin(a) + 0.05 * (g[2 * i + 1] ?? 0)]
  })
}

const B = blobs(3, 45)
const R = rings(5, 60)
const fitPin = (f: { params: unknown }): string => hashOf(JSON.stringify(stateToJson(f.params as never)))
const tape = (f: { run: { events: unknown } }): string => hashOf(JSON.stringify(f.run.events))

describe.skipIf(!bitExact)('spectral clustering, pinned', () => {
  it('the embedding, asked twice', () => {
    for (let round = 0; round < 2; round++) {
      expectPin(
        'embedding/rbf',
        hashOf(JSON.stringify(spectralClusteringEmbedding(B, { nClusters: 3, affinity: 'rbf', gamma: 0.5 }))),
      )
      expectPin(
        'embedding/nn',
        hashOf(
          JSON.stringify(
            spectralClusteringEmbedding(R, { nClusters: 2, affinity: 'nearest_neighbors', nNeighbors: 8 }),
          ),
        ),
      )
      expectPin('embedding/default', hashOf(JSON.stringify(spectralClusteringEmbedding(B, { nClusters: 2 }))))
    }
  })

  it('the algorithm: every state and its tape, asked twice', () => {
    for (let round = 0; round < 2; round++) {
      const a = spectralClusteringAlgorithm(R, { nClusters: 2, affinity: 'nearest_neighbors', nNeighbors: 8 }, key(1))
      expectPin('algorithm/rings/states', trajectoryPin(a, 30))
      expectPin(
        'algorithm/rings/tape',
        tapePin(
          spectralClusteringAlgorithm(R, { nClusters: 2, affinity: 'nearest_neighbors', nNeighbors: 8 }, key(1)),
          30,
        ),
      )
      expectPin(
        'algorithm/blobs/states',
        trajectoryPin(spectralClusteringAlgorithm(B, { nClusters: 3, gamma: 0.5 }, key(2)), 30),
      )
    }
  })

  it('the estimator: parameters and tape of a fit with four starts, and a session read at earlier steps', () => {
    for (let round = 0; round < 2; round++) {
      const f = spectralClustering
        .with({ nClusters: 2, affinity: 'nearest_neighbors', nNeighbors: 8 })
        .fit({ x: R }, { key: key(4) })
      expectPin('fit/rings/params', fitPin(f))
      expectPin('fit/rings/tape', tape(f))
      const g = spectralClustering.with({ nClusters: 3, gamma: 0.5, nInit: 2 }).fit({ x: B }, { key: key(9) })
      expectPin('fit/blobs/params', fitPin(g))
      expectPin('fit/blobs/tape', tape(g))
    }
    const s = spectralClustering
      .with({ nClusters: 2, affinity: 'nearest_neighbors', nNeighbors: 8 })
      .session({ x: R }, { key: key(6), logs: 'all' })
    s.advance({ steps: 2 })
    const early = hashOf(JSON.stringify(stateToJson(s.stateAt(1))))
    s.advance({ steps: 30 })
    expectPin('session/stateAt-1', early)
    expectPin('session/stateAt-1-again', hashOf(JSON.stringify(stateToJson(s.stateAt(1)))))
    expectPin('session/fittedAt-2', fitPin(s.fittedAt(2)))
    expectPin('session/head', fitPin(s.fittedAt(s.t)))
    expectPin('session/tape', hashOf(JSON.stringify(s.run().events)))
  })
})

describe.skipIf(!bitExact)('the spectral start of kernel k-means, pinned', () => {
  const gram = (x: number[][], gamma: number): number[] => {
    const n = x.length
    return Array.from({ length: n * n }, (_, p) => {
      const a = x[Math.floor(p / n)] as number[]
      const b = x[p % n] as number[]
      return Math.exp(-gamma * ((a[0] ?? 0) - (b[0] ?? 0)) ** 2 - gamma * ((a[1] ?? 0) - (b[1] ?? 0)) ** 2)
    })
  }

  it('the relaxation labels, asked twice', () => {
    for (let round = 0; round < 2; round++) {
      expectPin('relaxation/rings', hashOf(JSON.stringify(spectralRelaxation(gram(R, 0.5), 60, 2, key(0)))))
      expectPin('relaxation/rings-other-key', hashOf(JSON.stringify(spectralRelaxation(gram(R, 0.5), 60, 2, key(7)))))
      expectPin('relaxation/blobs', hashOf(JSON.stringify(spectralRelaxation(gram(B, 0.3), 45, 3, key(0)))))
    }
  })

  it('the estimator with the spectral start: parameters and tape of fits with three starts', () => {
    for (let round = 0; round < 2; round++) {
      const f = kernelKMeans.with({ nClusters: 2, gamma: 0.5, init: 'spectral' }).fit({ x: R }, { key: key(2) })
      expectPin('kernel/rings/params', fitPin(f))
      expectPin('kernel/rings/tape', tape(f))
      const g = kernelKMeans
        .with({ nClusters: 3, gamma: 0.3, init: 'spectral', nInit: 2 })
        .fit({ x: B }, { key: key(8) })
      expectPin('kernel/blobs/params', fitPin(g))
      const h = kernelKMeans.with({ nClusters: 2, gamma: 0.5 }).fit({ x: R }, { key: key(2) })
      expectPin('kernel/rings/plain-params', fitPin(h))
    }
  })
})
