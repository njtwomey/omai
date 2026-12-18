import { learnGolden, num } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import { type Tensor, toArray } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { miniBatchKMeans, miniBatchKMeansAlgorithm } from './kmeans.ts'

const rowsOf = (t: Tensor): number[][] => toArray(t) as number[][]

// With whole-dataset batches and one initial centre in each well-separated blob, mini-batch k-means is at the k-means
// solution after the first batch; with small batches it ends within sampling distance of it, as scikit-learn's does.
learnGolden('mini-batch k-means algorithm against scikit-learn', 'cluster/kmeans_minibatch', {
  fullBatch: (inputs, p) => {
    const [x, init] = inputs as [Tensor, Tensor]
    const s = runAlgorithm(miniBatchKMeansAlgorithm(x, rowsOf(init), num(p, 'batchSize')), {
      maxSteps: num(p, 'steps'),
      key: key(0),
    }).state
    return { centres: s.centres, labels: s.labels, inertia: [s.inertia] }
  },
  stream: (inputs, p) => {
    const [x, init] = inputs as [Tensor, Tensor]
    const s = runAlgorithm(miniBatchKMeansAlgorithm(x, rowsOf(init), num(p, 'batchSize')), {
      maxSteps: num(p, 'steps'),
      key: key(0),
    }).state
    return { centres: s.centres, labels: s.labels }
  },
})

learnGolden('mini-batch k-means estimator against scikit-learn', 'cluster/kmeans_minibatch', {
  fullBatch: (inputs, p) => {
    const [x, init] = inputs as [Tensor, Tensor]
    const fit = miniBatchKMeans
      .with({
        nClusters: init.shape[0] ?? 1,
        init: rowsOf(init),
        batchSize: num(p, 'batchSize'),
        maxIter: num(p, 'steps'),
      })
      .fit({ x }, { key: key(0) })
    return { centres: fit.params.centres, labels: fit.params.labels, inertia: [fit.params.inertia] }
  },
  stream: (inputs, p) => {
    const [x, init] = inputs as [Tensor, Tensor]
    const fit = miniBatchKMeans
      .with({
        nClusters: init.shape[0] ?? 1,
        init: rowsOf(init),
        batchSize: num(p, 'batchSize'),
        maxIter: num(p, 'steps'),
      })
      .fit({ x }, { key: key(0) })
    return { centres: fit.params.centres, labels: fit.params.labels }
  },
})
