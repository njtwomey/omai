import { learnGolden, num, str } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { canonicalLabels } from './_support.ts'
import { spectralClustering } from './spectral.ts'

// Spectral clustering of non-convex clusters against scikit-learn's SpectralClustering. omai normalises the rows of the
// embedding where scikit-learn does not, so the datasets are ones on which both find the true clusters.
learnGolden('spectralClustering against scikit-learn SpectralClustering', 'cluster/spectral', {
  spectral: ([x], p) => {
    const fit = spectralClustering
      .with({
        nClusters: num(p, 'nClusters'),
        affinity: str(p, 'affinity') as 'rbf' | 'nearest_neighbors',
        gamma: num(p, 'gamma'),
        nNeighbors: num(p, 'nNeighbors'),
        nInit: 10,
      })
      .fit({ x: x as Tensor }, { key: key(0) })
    return { labels: canonicalLabels(fit.params.labels) }
  },
})
