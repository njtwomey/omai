import { learnGolden, num } from '../../testing/learn.ts'
import { abs, equal, eye, item, matmul, max, min, swapaxes, type Tensor, where } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { sparseSubspaceAlgorithm, sparseSubspaceClustering } from './subspace.ts'

learnGolden('sparse self-representation against scikit-learn and scipy', 'cluster/subspace', {
  code: (inputs, p) => {
    const [x] = inputs as [Tensor]
    const run = runAlgorithm(
      sparseSubspaceAlgorithm(x, {
        lambda: num(p, 'lam'),
        rho: 5,
        affine: p['affine'] === true,
        normalise: false,
        tol: 1e-9,
      }),
      { maxSteps: 20_000 },
    )
    // Row i holds the weights that write row i: the transpose of the state's columns.
    return { coefficients: swapaxes(run.state.c, 0, 1) as Tensor }
  },
})

// The estimator takes the fidelity as alpha = lambda mu, mu the least of the rows' largest inner products with the others.
learnGolden('the sparse subspace clustering estimator against scikit-learn and scipy', 'cluster/subspace', {
  code: (inputs, p) => {
    const [x] = inputs as [Tensor]
    const gram = abs(matmul(x, swapaxes(x, 0, 1)))
    const mu = item(min(max(where(equal(eye(x.shape[0] ?? 0), 1), 0, gram), 1)))
    const f = sparseSubspaceClustering({
      alpha: num(p, 'lam') * mu,
      affine: p['affine'] === true,
      normalise: false,
      tol: 1e-9,
      maxIterations: 10_000,
    }).fit({ x })
    return { coefficients: f.params.coefficients }
  },
})
