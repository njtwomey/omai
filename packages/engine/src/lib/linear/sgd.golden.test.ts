import { learnGolden, num, str } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { type SgdLoss, type SgdPenalty, type SgdSchedule, sgdRegressor } from './sgd.ts'

learnGolden("the SGD regressor against scikit-learn's SGDRegressor", 'linear/sgd', {
  sgd: (inputs, p) => {
    const [x, y, q] = inputs as [Tensor, Tensor, Tensor]
    const f = sgdRegressor({
      loss: str(p, 'loss') as SgdLoss,
      penalty: str(p, 'penalty') as SgdPenalty,
      alpha: num(p, 'alpha'),
      l1Ratio: num(p, 'l1Ratio'),
      learningRate: str(p, 'learningRate') as SgdSchedule,
      eta0: num(p, 'eta0'),
      epsilon: num(p, 'epsilon'),
      epochs: num(p, 'epochs'),
      average: p['average'] === true,
      shuffle: false,
      tol: 0,
    }).fit({ x, y })
    return { coef: f.params.coef, intercept: f.params.intercept, predict: f.predict(q) }
  },
})
