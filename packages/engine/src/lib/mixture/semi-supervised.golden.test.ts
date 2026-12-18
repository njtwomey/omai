import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { semiSupervisedEmAlgorithm } from './semi-supervised.ts'

learnGolden('semi-supervised Gaussian EM against direct maximisation', 'mixture/semi_supervised', {
  em: (inputs, p) => {
    const [x, y] = inputs as [Tensor, Tensor]
    const { state } = runAlgorithm(
      semiSupervisedEmAlgorithm(x, y, {
        covarianceType: 'diag',
        regCovar: 0,
        unlabelledWeight: num(p, 'alpha'),
        tol: 1e-13,
      }),
      { maxSteps: 5000 },
    )
    return {
      weights: state.weights,
      means: state.means,
      variances: state.covariances.map((c) => c.map((row, a) => row[a] as number)),
      objective: [state.logLikelihood],
    }
  },
})
