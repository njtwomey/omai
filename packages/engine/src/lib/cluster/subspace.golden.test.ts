import { learnGolden, num } from '../../testing/learn.ts'
import { swapaxes, type Tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { sparseSubspaceAlgorithm } from './subspace.ts'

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
