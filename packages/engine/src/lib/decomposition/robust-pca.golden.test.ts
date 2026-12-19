import { learnGolden } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { robustPca } from './robust-pca.ts'

// Principal component pursuit is a convex program with one optimum: the split of cvxpy's interior-point solution against
// both of omai's solvers, the inexact augmented Lagrange method and the fixed-penalty ADMM.
for (const solver of ['alm', 'admm'] as const) {
  learnGolden(
    `robustPca (${solver}) against the cvxpy solution of principal component pursuit`,
    'decomposition/robust_pca',
    {
      robustPca: ([x]) => {
        const fit = robustPca({ solver, tol: 1e-9, maxIterations: 5000 }).fit({ x: x as Tensor })
        return { low: fit.params.low, sparse: fit.params.sparse, rank: [fit.params.rank] }
      },
    },
  )
}
