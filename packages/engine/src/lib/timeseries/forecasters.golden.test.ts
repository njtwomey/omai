import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { seasonalNaive } from './forecasters.ts'

// The seasonal naive forecast and its normal interval against the closed form.
learnGolden('the seasonal naive forecast against its closed form', 'timeseries/forecasters', {
  seasonalNaive: (inputs, p) => {
    const [y] = inputs as readonly [Tensor]
    const fitted = seasonalNaive({ period: num(p, 'period') }).fit({ x: y })
    const { mean, interval } = fitted.forecast(num(p, 'horizon'))
    return { mean, lower: interval?.lower as Tensor, upper: interval?.upper as Tensor, sigma: [fitted.params.sigma] }
  },
})
