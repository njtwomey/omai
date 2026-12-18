import { learnGolden } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { expectedMaxOfDraws, fitPowerLaw } from './budgets.ts'

learnGolden('The budget models against numpy and scipy', 'tune/budgets', {
  expectedBest: ([scores, budgets], p) => ({
    value: expectedMaxOfDraws(scores as Tensor, budgets as Tensor, { best: p['lowest'] === true ? 'min' : 'max' }),
  }),
  powerLaw: ([t, y]) => {
    const fit = fitPowerLaw(t as Tensor, y as Tensor)
    return { fit: [fit.a, fit.b, fit.c, fit.rss] }
  },
})
