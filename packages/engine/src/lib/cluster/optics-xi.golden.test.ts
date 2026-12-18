import { learnGolden, num } from '../../testing/learn.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { opticsXi } from './optics-xi.ts'

learnGolden('OPTICS xi against scikit-learn', 'cluster/optics_xi', {
  xi: (inputs, p) => {
    const [reachability, ordering, predecessor] = inputs.map((t) => toFlat(t as Tensor) as number[]) as [
      number[],
      number[],
      number[],
    ]
    const found = opticsXi(
      {
        // -1 stands for unreached.
        reachability: reachability.map((r) => (r < 0 ? Number.POSITIVE_INFINITY : r)),
        ordering,
        predecessor,
        coreDistances: [],
      },
      {
        xi: num(p, 'xi'),
        minSamples: num(p, 'min_samples'),
        minClusterSize: num(p, 'min_cluster_size'),
        predecessorCorrection: p['correction'] === true,
      },
    )
    return { labels: found.labels, clusters: found.clusters.flat() }
  },
})
