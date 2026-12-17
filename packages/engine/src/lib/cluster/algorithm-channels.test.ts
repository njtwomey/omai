import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { toRows } from '../base/index.ts'
import { key } from '../random/index.ts'
import { add, arange, cos, mod, mul, sin, stack, take, tensor, toFlat } from '../tensor/index.ts'
import { spectralBiclusteringChannels, spectralCoclusteringChannels } from './bicluster-algorithms.ts'
import { bistochasticNormalizeChannels } from './bicluster-normalise.ts'
import { copKMeansChannels } from './constrained.ts'
import { dbscanChannels, hdbscanChannels, meanShiftChannels, opticsChannels } from './density.ts'
import { affinityPropagationChannels } from './exemplar.ts'
import { fuzzyCMeansChannels } from './fuzzy.ts'
import { agglomerativeChannels, birchChannels } from './hierarchical.ts'
import * as C from './index.ts'
import { lloydChannels } from './kmeans.ts'
import { bisectingKMeansChannels, elkanChannels, kernelKMeansChannels } from './kmeans-variants.ts'
import { claraChannels, pamChannels } from './medoids.ts'
import { spectralClusteringChannels } from './spectral.ts'

const xi = arange(12)
const xblob = mod(xi, 3)
const xblobs = stack([add(mul(xblob, 6), mul(sin(mul(xi, 5)), 0.6)), add(mul(xblob, 4), mul(cos(mul(xi, 3)), 0.6))], 1)
const exRows = () => [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11].map((r) => [...toFlat(xblobs)].slice(2 * r, 2 * r + 2))
const exStart = () => [exRows()[0] as number[], exRows()[1] as number[], exRows()[2] as number[]]
const exBlocks = () =>
  [0, 1, 2, 3, 4, 5, 6, 7].map((r) =>
    [0, 1, 2, 3, 4, 5].map((c) => (r < 4 === c < 3 ? 5 + ((r + c) % 2) : 1 + (r % 2))),
  )
const exGram = () =>
  exRows().flatMap((a) =>
    exRows().map((b) =>
      Math.exp(-0.1 * (((a[0] as number) - (b[0] as number)) ** 2 + ((a[1] as number) - (b[1] as number)) ** 2)),
    ),
  )
const exSim = () =>
  exRows().flatMap((a) =>
    exRows().map((b) => -(((a[0] as number) - (b[0] as number)) ** 2 + ((a[1] as number) - (b[1] as number)) ** 2)),
  )
const N = 12
const i = arange(N)
const blob = mod(i, 3)
const blobs = stack([add(mul(blob, 6), mul(sin(mul(i, 5)), 0.6)), add(mul(blob, 4), mul(cos(mul(i, 3)), 0.6))], 1)
const start = toRows(toFlat(take(blobs, tensor([0, 3, 6]), 0)), 3, 2)
const positive = toRows(toFlat(add(mod(arange(12), 5), 1)), 4, 3)

describeAlgorithmChannels([
  algorithmRow(
    () => C.spectralCoclusteringAlgorithm(exBlocks(), 2, { nInit: 2 }, key(0)),
    spectralCoclusteringChannels,
    60,
  ),
  algorithmRow(
    () => C.spectralBiclusteringAlgorithm(exBlocks(), 2, { nInit: 2, nComponents: 3, nBest: 2 }, key(0)),
    spectralBiclusteringChannels,
    60,
  ),
  algorithmRow(() => C.bistochasticNormalizeAlgorithm(positive), bistochasticNormalizeChannels, 30),
  algorithmRow(() => C.copKMeansAlgorithm(xblobs, exStart(), { mustLink: [[0, 3]] }), copKMeansChannels, 30),
  algorithmRow(() => C.dbscanAlgorithm(xblobs, { eps: 1.5, minSamples: 2 }), dbscanChannels, 60),
  algorithmRow(() => C.opticsAlgorithm(xblobs, { minSamples: 2, maxEps: 2 }), opticsChannels, 60),
  algorithmRow(
    () => C.hdbscanAlgorithm(xblobs, { minClusterSize: 3 }),
    hdbscanChannels,
    60,
    [],
    [
      'tree/merge',
      'tree/height',
      'tree/size',
      'hdbscan/phase',
      'condense/split',
      'condense/lambda',
      'condense/clusters',
      'select/cluster',
      'select/stability',
      'select/selected',
      'labels/labels',
      'labels/strength',
      'labels/clusters',
      'labels/noise',
    ],
  ),
  algorithmRow(() => C.meanShiftAlgorithm(xblobs, undefined, 3), meanShiftChannels, 60),
  algorithmRow(() => C.affinityPropagationAlgorithm(exSim(), 12), affinityPropagationChannels, 30),
  algorithmRow(() => C.fuzzyCMeansAlgorithm(xblobs, exStart()), fuzzyCMeansChannels, 30),
  algorithmRow(() => C.agglomerativeAlgorithm(blobs, { linkage: 'single' }), agglomerativeChannels, 20),
  algorithmRow(() => C.birchAlgorithm(xblobs, { threshold: 1 }), birchChannels, 60),
  algorithmRow(() => C.elkanAlgorithm(xblobs, exStart()), elkanChannels, 30),
  algorithmRow(() => C.bisectingKMeansAlgorithm(xblobs, 3), bisectingKMeansChannels, 30),
  algorithmRow(
    () => C.kernelKMeansAlgorithm(exGram(), 12, [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2], 3),
    kernelKMeansChannels,
    30,
  ),
  algorithmRow(() => C.lloydAlgorithm(blobs, start), lloydChannels, 30),
  algorithmRow(() => C.miniBatchKMeansAlgorithm(blobs, start, 6), lloydChannels, 10),
  algorithmRow(() => C.pamAlgorithm(blobs, { nClusters: 3 }), pamChannels, 20),
  algorithmRow(() => C.claraAlgorithm(blobs, { nClusters: 3, sampleSize: 6 }), claraChannels, 5),
  algorithmRow(
    () => C.spectralClusteringAlgorithm(tensor(exRows()), { nClusters: 3, gamma: 0.2 }, key(0)),
    spectralClusteringChannels,
    30,
  ),
])
