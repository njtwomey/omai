import { learnGolden, num, str } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { crostonForecaster, type IntermittentMethod } from './intermittent.ts'

// Croston, SBA and TSB against their recursions written out in numpy.
learnGolden('Croston, SBA and TSB against their recursions', 'timeseries/intermittent', {
  intermittent: (inputs, p) => {
    const [y] = inputs as readonly [Tensor]
    const fitted = crostonForecaster({
      method: str(p, 'method') as IntermittentMethod,
      alpha: num(p, 'alpha'),
      beta: num(p, 'beta'),
    }).fit({ x: y })
    const { size, interval, probability, rate } = fitted.params
    return {
      size: [size],
      interval: [interval],
      probability: [probability],
      rate: [rate],
      fitted: fitted.params.fitted,
    }
  },
})
