import { learnGolden } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import { type Tensor, toArray } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { canonicalLabels } from './_support.ts'
import { copKMeans, copKMeansAlgorithm } from './constrained.ts'

const rowsOf = (t: Tensor): number[][] => toArray(t) as number[][]
const pairsOf = (t: Tensor): [number, number][] => rowsOf(t).map(([a, b]) => [a ?? 0, b ?? 0])

// The clusters numbered by the first row that has them, and the centres listed in that order.
const firstSeen = (
  labels: readonly number[],
  centres: readonly (readonly number[])[],
): { readonly labels: number[]; readonly centres: number[][] } => ({
  labels: canonicalLabels(labels),
  centres: [...new Set(labels)].map((l) => [...(centres[l] ?? [])]),
})

// COP-k-means from given centres against the paper's algorithm written out in numpy (scikit-learn has no constrained
// k-means), then the estimator, which starts from its own draw, on the same blobs.
learnGolden('COP-k-means against the algorithm of Wagstaff et al.', 'cluster/constrained', {
  cop: (inputs) => {
    const [x, init, must, cannot] = inputs as [Tensor, Tensor, Tensor, Tensor]
    const s = runAlgorithm(
      copKMeansAlgorithm(x, rowsOf(init), { mustLink: pairsOf(must), cannotLink: pairsOf(cannot) }),
      { maxSteps: 500 },
    ).state
    return { ...firstSeen(s.labels, s.centres), inertia: [s.inertia] }
  },
})

learnGolden('the copKMeans estimator against the algorithm of Wagstaff et al.', 'cluster/constrained', {
  cop: (inputs) => {
    const [x, init, must, cannot] = inputs as [Tensor, Tensor, Tensor, Tensor]
    const fit = copKMeans({ nClusters: init.shape[0] ?? 1, mustLink: pairsOf(must), cannotLink: pairsOf(cannot) }).fit(
      { x },
      { key: key(0) },
    )
    return { ...firstSeen(fit.params.labels, fit.params.centres), inertia: [fit.params.inertia] }
  },
})
