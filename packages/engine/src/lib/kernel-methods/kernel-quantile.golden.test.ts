import { learnGolden, num, str } from '../../testing/learn.ts'
import type { PairwiseKernelMetric } from '../kernels/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { kernelExpectileRegression } from './kernel-quantile.ts'

// The level 1/2 is kernel ridge (scikit-learn's KernelRidge); the other levels are the asymmetric least squares of the
// oracle, solved by Newton's method and checked there against L-BFGS-B on the same objective.
learnGolden(
  'kernel expectile regression against KernelRidge and asymmetric least squares',
  'kernel_methods/kernel_quantile',
  {
    expectile: ([x, y, xt], p) => {
      const fit = kernelExpectileRegression({
        kernel: str(p, 'kernel') as PairwiseKernelMetric,
        gamma: num(p, 'gamma'),
        tau: num(p, 'tau'),
        alpha: num(p, 'alpha'),
        tol: 1e-12,
        maxIterations: 200,
      }).fit({ x: x as Tensor, y: y as Tensor })
      return { fitted: fit.predict(x as Tensor), predict: fit.predict(xt as Tensor) }
    },
  },
)
