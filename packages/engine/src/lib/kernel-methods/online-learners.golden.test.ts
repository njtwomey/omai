import { learnGolden, num, str } from '../../testing/learn.ts'
import type { PairwiseKernelMetric } from '../kernels/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { krls, norma } from './online-kernel.ts'
import { kernelPassiveAggressive, kernelPerceptron, klms, qklms } from './online-learners.ts'

const kernel = (p: Readonly<Record<string, unknown>>) => ({
  kernel: str(p, 'kernel', 'rbf') as PairwiseKernelMetric,
  gamma: num(p, 'gamma', 1),
})

// The online learners against scikit-learn's SGD estimators (the RBF kernel through landmark features), numpy for the
// quantised KLMS, and the closed forms kernel recursive least squares converges to.
learnGolden('online kernel learners against scikit-learn', 'kernel_methods/online_learners', {
  klms: ([x, y, xt], p) => {
    const fit = klms({ ...kernel(p), eta: num(p, 'eta'), epochs: num(p, 'epochs') }).fit({
      x: x as Tensor,
      y: y as Tensor,
    })
    return { fitted: fit.predict(x as Tensor), predict: fit.predict(xt as Tensor) }
  },
  qklms: ([x, y, xt], p) => {
    const fit = qklms({ ...kernel(p), eta: num(p, 'eta'), quantisation: num(p, 'quantisation') }).fit({
      x: x as Tensor,
      y: y as Tensor,
    })
    return { fitted: fit.predict(x as Tensor), predict: fit.predict(xt as Tensor), size: [fit.dictionarySize] }
  },
  norma: ([x, y, xt], p) => {
    const fit = norma
      .with({
        ...kernel(p),
        loss: str(p, 'loss') as 'squared' | 'epsilon-insensitive',
        epsilon: num(p, 'epsilon', 0.1),
        eta: num(p, 'eta'),
        lambda: num(p, 'lambda_'),
        epochs: num(p, 'epochs'),
      })
      .fit({ x: x as Tensor, y: y as Tensor })
    return { fitted: fit.predict(x as Tensor), predict: fit.predict(xt as Tensor) }
  },
  perceptron: ([x, y, xt], p) => {
    const fit = kernelPerceptron({ ...kernel(p), epochs: num(p, 'epochs') }).fit({ x: x as Tensor, y: y as Tensor })
    return { decision: fit.decisionFunction(xt as Tensor), predict: fit.predict(xt as Tensor) }
  },
  passiveAggressive: ([x, y, xt], p) => {
    const fit = kernelPassiveAggressive({
      ...kernel(p),
      variant: str(p, 'variant') as 'pa' | 'pa1' | 'pa2',
      // Plain PA has no cap; the fixture's huge C (scikit-learn's way to say so) is outside the space of omai's C.
      C: str(p, 'variant') === 'pa' ? 1 : num(p, 'C'),
      epochs: num(p, 'epochs'),
    }).fit({ x: x as Tensor, y: y as Tensor })
    return { decision: fit.decisionFunction(xt as Tensor), predict: fit.predict(xt as Tensor) }
  },
  krls: ([x, y, xt], p) => {
    const fit = krls
      .with({
        ...kernel(p),
        criterion: str(p, 'criterion') as 'ald' | 'sliding-window',
        aldThreshold: num(p, 'aldThreshold', 0.01),
        budget: num(p, 'budget', 64),
        regularisation: num(p, 'regularisation', 1e-3),
      })
      .fit({ x: x as Tensor, y: y as Tensor })
    return { predict: fit.predict(xt as Tensor), size: [fit.dictionarySize] }
  },
})
