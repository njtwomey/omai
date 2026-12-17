import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { discriminantAnalysis } from './discriminant.ts'

learnGolden("Friedman's weighting and the diagonal target against their definitions", 'learn/discriminant_friedman', {
  rda: ([x, y, q], p) => ({
    proba: discriminantAnalysis({
      covariance: 'class',
      mix: num(p, 'mix'),
      mixWeighting: 'scatter',
      shrinkage: num(p, 'gamma'),
      shrinkageTarget: p['diagonal'] ? 'diagonal' : 'identity',
    })
      .fit({ x: x as Tensor, y: y as Tensor })
      .predictProba(q as Tensor),
  }),
  naive: ([x, y, q]) => ({
    proba: discriminantAnalysis({ covariance: 'class', shrinkage: 1, shrinkageTarget: 'diagonal' })
      .fit({ x: x as Tensor, y: y as Tensor })
      .predictProba(q as Tensor),
  }),
})
