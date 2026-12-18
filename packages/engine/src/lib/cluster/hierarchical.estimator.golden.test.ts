import { learnGolden, num, str } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { canonicalLabels } from './_support.ts'
import { agglomerativeClustering, type Linkage } from './hierarchical.ts'

// The estimator's flat clusters, after the tree is cut into a number of clusters or at a height, against
// scikit-learn's AgglomerativeClustering and scipy's fcluster (the linkage matrices themselves are in hierarchical.golden).
learnGolden('agglomerativeClustering against scikit-learn and scipy', 'cluster/agglomerative', {
  cut: ([x], p) => {
    const fit = agglomerativeClustering
      .with({ nClusters: num(p, 'nClusters'), linkage: str(p, 'linkage') as Linkage })
      .fit({ x: x as Tensor })
    return { labels: canonicalLabels(fit.params.labels) }
  },
  cutHeight: ([x], p) => {
    const fit = agglomerativeClustering
      .with({ distanceThreshold: num(p, 'threshold'), linkage: str(p, 'linkage') as Linkage })
      .fit({ x: x as Tensor })
    return { labels: canonicalLabels(fit.params.labels) }
  },
  cutMetric: ([x], p) => {
    const fit = agglomerativeClustering
      .with({ nClusters: num(p, 'nClusters'), linkage: 'average', metric: 'cityblock' })
      .fit({ x: x as Tensor })
    return { labels: canonicalLabels(fit.params.labels) }
  },
})
