import { learnGolden, num } from '../../testing/learn.ts'
import { rbfKernel, scaleKernel } from '../kernels/index.ts'
import { type Tensor, tensor, toFlat } from '../tensor/index.ts'
import { multiFidelityGp } from './multi-fidelity.ts'

learnGolden('the two-fidelity Gaussian process against its formulas in numpy', 'gp/multi_fidelity', {
  fidelity: ([lowX, lowY, highX, highY, queries, theta], p) => {
    const [lowLength = 1, lowVariance = 1, length = 1, variance = 1, rho = 1] = toFlat(theta as Tensor) as number[]
    const fitted = multiFidelityGp
      .with({
        low: { x: lowX as Tensor, y: lowY as Tensor },
        kernel: scaleKernel(rbfKernel({ lengthScale: lowLength }), lowVariance),
        deltaKernel: scaleKernel(rbfKernel({ lengthScale: length }), variance),
        alpha: num(p, 'alpha'),
        optimise: false,
        rho,
      })
      .fit({ x: highX as Tensor, y: highY as Tensor })
    const high = fitted.predictWithStd(queries as Tensor)
    const low = fitted.predictLow(queries as Tensor)
    return {
      likelihood: tensor([fitted.logMarginalLikelihood]),
      highMean: high.mean,
      highStd: high.std,
      lowMean: low.mean,
      lowStd: low.std,
    }
  },
})
