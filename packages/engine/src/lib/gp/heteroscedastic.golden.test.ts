import { learnGolden, num } from '../../testing/learn.ts'
import { rbfKernel } from '../kernels/index.ts'
import { type Tensor, tensor } from '../tensor/index.ts'
import { heteroscedasticGp } from './heteroscedastic.ts'

learnGolden('the heteroscedastic GP against the direct optimum of its objective', 'gp/heteroscedastic', {
  fit: ([x, y, q], p) => {
    const fitted = heteroscedasticGp
      .with({
        kernel: rbfKernel({ lengthScale: num(p, 'length') }),
        noiseKernel: rbfKernel({ lengthScale: num(p, 'noiseLength') }),
        alpha: num(p, 'alpha'),
        optimise: false,
        tol: 1e-7,
        maxIter: 2000,
      })
      .fit({ x: x as Tensor, y: y as Tensor })
    const logNoise = fitted.params.logNoise
    return {
      logNoise: tensor(logNoise),
      mean: fitted.predict(q as Tensor),
      noiseStd: fitted.predictNoise(q as Tensor),
      logMarginalLikelihood: tensor([fitted.logMarginalLikelihood]),
    }
  },
})
