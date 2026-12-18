import { learnGolden, num, str } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { linearModel } from './model.ts'

learnGolden('residuals, leverage and influence of a linear fit against statsmodels', 'linear/fit_influence', {
  linear: ([x, y, weights, offset], p) => {
    const family = str(p, 'family') as 'gaussian' | 'poisson' | 'binomial' | 'gamma' | 'negative-binomial'
    const fitted = linearModel({
      family,
      tol: 1e-12,
      ...(family === 'negative-binomial' ? { nbAlpha: num(p, 'nbAlpha') } : {}),
    })
      .withObservables({ fit: { 'fit/residuals': true, 'fit/leverage': true, 'fit/influence': true } })
      .fit({
        x: x as Tensor,
        y: y as Tensor,
        weights: weights as Tensor,
        ...(offset === undefined ? {} : { offset }),
      })
    const leverage = fitted.observed['fit/leverage']
    const influence = fitted.observed['fit/influence']
    if (leverage === null || influence === null) throw new Error('an unpenalised fit reports its influence')
    return {
      residuals: fitted.observed['fit/residuals'],
      leverage,
      studentised: influence.studentised,
      cooks: influence.cooksDistance,
    }
  },
})
