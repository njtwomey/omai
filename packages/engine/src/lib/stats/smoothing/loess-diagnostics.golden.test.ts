import { learnGolden, num } from '../../../testing/learn.ts'
import type { Tensor } from '../../tensor/index.ts'
import { loessFit, loessSpan } from './loess-diagnostics.ts'

learnGolden('LOESS diagnostics against their definitions in numpy', 'stats/smoothing/loess_diagnostics', {
  fit: ([x, y], p) => {
    const passes = num(p, 'passes')
    const fit = loessFit(x as Tensor, y as Tensor, {
      span: num(p, 'span'),
      degree: num(p, 'degree') as 0 | 1 | 2,
      family: passes > 0 ? 'symmetric' : 'gaussian',
      iterations: passes,
    })
    return {
      fitted: fit.fitted,
      hat: fit.hat,
      robustness: fit.robustnessWeights,
      traceL: [fit.traceL],
      enp: [fit.enp],
      oneDelta: [fit.oneDelta],
      twoDelta: [fit.twoDelta],
      residualScale: [fit.residualScale],
    }
  },
  span: ([x, y, spans], p) => {
    const choice = loessSpan(x as Tensor, y as Tensor, { spans: spans as Tensor, criterion: p['gcv'] ? 'gcv' : 'aicc' })
    return { span: [choice.span], scores: choice.scores, traceL: choice.traceL }
  },
})
