import { learnGolden, num } from '../../testing/learn.ts'
import { bagData } from '../learn/index.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { invCal } from './inv-cal.ts'

learnGolden('inverse calibration against scikit-learn and scipy', 'svm/inv_cal', {
  fit: (inputs, p) => {
    const [x, bags, proportions, queries] = inputs as [Tensor, Tensor, Tensor, Tensor]
    const flat = toFlat(proportions)
    const pairs = Array.from({ length: flat.length / 2 }, (_, b) => [flat[2 * b] as number, flat[2 * b + 1] as number])
    const fitted = invCal
      .with({ C: num(p, 'C'), epsilon: num(p, 'epsilon'), gamma: num(p, 'gamma'), tol: 1e-9 })
      .fit(bagData(x, toFlat(bags), { proportions: pairs }))
    return { decision: toFlat(fitted.decisionFunction(queries)) }
  },
})
