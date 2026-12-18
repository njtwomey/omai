import { learnGolden, num } from '../../testing/learn.ts'
import { signFixedColumns } from '../../testing/signs.ts'
import type { Tensor } from '../tensor/index.ts'
import { tsne } from './tsne.ts'

// The estimator from the data, against scikit-learn's own stages chained as TSNE does: perplexity calibration, the PCA
// start, the learning rate of 'auto', the degrees of freedom of the kernel and the two stages of the descent. A short
// run: t-SNE amplifies a perturbation of its start so much that a long one cannot be compared element by element.
learnGolden('t-SNE estimator against scikit-learn', 'manifold/tsne_fit', {
  fit: ([x], p) => {
    const { params } = tsne
      .with({
        nComponents: num(p, 'dims'),
        perplexity: num(p, 'perplexity'),
        earlyExaggeration: num(p, 'exaggeration'),
        learningRate: p['rate'] === undefined ? null : num(p, 'rate'),
        maxIter: num(p, 'max_iter'),
        exaggerationIter: num(p, 'exaggeration_iter'),
        init: 'pca',
        method: 'exact',
      })
      .fit({ x: x as Tensor })
    return { embedding: signFixedColumns(params.embedding), kl: [params.objective] }
  },
})
