import { learnGolden, num, str } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { canonicalLabels } from './_support.ts'
import { bisectingKMeans, elkanKMeans, kernelKMeans, kernelKMeansAlgorithm } from './kmeans-variants.ts'

// The labels renumbered by first appearance, and the centres listed in that order: a partition compared up to relabelling.
const firstSeen = (
  labels: readonly number[],
  centres: readonly (readonly number[])[],
): { readonly labels: number[]; readonly centres: (readonly number[])[] } => ({
  labels: canonicalLabels(labels),
  centres: [...new Set(labels)].map((l) => centres[l] ?? []),
})

// Bisecting and Elkan k-means start from omai's own draws, so they are checked by what well-separated blobs fix: the
// partition, the centres and the inertia. Kernel k-means from given labels makes the reassignments of k-means on an exact
// feature map of the Gram matrix; its estimator is checked on rings, moons and circles against the best restart of that k-means.
learnGolden('bisecting, Elkan and kernel k-means against scikit-learn', 'cluster/kmeans_variants', {
  bisecting: ([x], p) => {
    const fit = bisectingKMeans
      .with({
        nClusters: num(p, 'nClusters'),
        bisectingStrategy: str(p, 'strategy') as 'biggest_inertia' | 'largest_cluster',
        nInit: 5,
        maxIter: 500,
      })
      .fit({ x: x as Tensor }, { key: key(0) })
    const seen = firstSeen(fit.params.labels, fit.params.centres)
    return { labels: seen.labels, centres: seen.centres as number[][], inertia: [fit.params.inertia] }
  },
  elkan: ([x], p) => {
    const fit = elkanKMeans
      .with({ nClusters: num(p, 'nClusters'), init: 'k-means++', tol: 1e-10, maxIter: 500 })
      .fit({ x: x as Tensor }, { key: key(0) })
    const seen = firstSeen(fit.params.labels, fit.params.centres)
    return { labels: seen.labels, centres: seen.centres as number[][], inertia: [fit.params.inertia] }
  },
  kernelAlgorithm: ([gram, initial], p) => {
    const n = (gram as Tensor).shape[0] ?? 0
    const state = runAlgorithm(
      kernelKMeansAlgorithm(toFlat(gram as Tensor), n, toFlat(initial as Tensor), num(p, 'nClusters')),
      {
        maxSteps: 1000,
      },
    ).state
    return { labels: state.labels, objective: [state.objective] }
  },
  kernelEstimator: ([x], p) => {
    const fit = kernelKMeans
      .with({
        nClusters: num(p, 'nClusters'),
        kernel: 'rbf',
        gamma: num(p, 'gamma'),
        init: 'k-means++',
        nInit: num(p, 'nInit'),
      })
      .fit({ x: x as Tensor }, { key: key(0) })
    return { labels: canonicalLabels(fit.params.labels), objective: [fit.params.objective] }
  },
})
