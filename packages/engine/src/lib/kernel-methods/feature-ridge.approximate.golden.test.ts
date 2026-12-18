import { learnGolden, num } from '../../testing/learn.ts'
import { rbfKernel } from '../kernels/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { approximateKernelRidge } from './feature-ridge.ts'

const lengthScale = (gamma: number): number => 1 / Math.sqrt(2 * gamma)

// A Nystrom map with every row a landmark: kernel ridge regression, so scikit-learn's Nystroem + Ridge (and KernelRidge).
learnGolden(
  'approximateKernelRidge against scikit-learn Nystroem (all rows) + Ridge',
  'kernel_methods/feature_ridge_estimator',
  {
    approximateRidge: ([x, y, xt], p) => {
      const fit = approximateKernelRidge({
        features: 'nystroem',
        nComponents: (x as Tensor).shape[0] ?? 0,
        kernel: rbfKernel({ lengthScale: lengthScale(num(p, 'gamma')) }),
        alpha: num(p, 'alpha'),
        fitIntercept: p['fitIntercept'] === true,
      }).fit({ x: x as Tensor, y: y as Tensor })
      return { predict: fit.predict(xt as Tensor), fitted: fit.predict(x as Tensor) }
    },
  },
)
