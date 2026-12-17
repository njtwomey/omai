import { learnGolden, num, str } from '../../testing/learn.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { bagData, meanMapClassifier, meanOperator } from './weak-supervision.ts'

const rowsOf = (t: Tensor): number[][] => {
  const [n = 0, k = 0] = t.shape
  const flat = toFlat(t)
  return Array.from({ length: n }, (_, i) => flat.slice(i * k, (i + 1) * k))
}

learnGolden('the mean map against numpy and scikit-learn', 'learn/mean_map', {
  fit: (inputs, p) => {
    const [x, bags, proportions, queries] = inputs as [Tensor, Tensor, Tensor, Tensor]
    const data = bagData(x, toFlat(bags), { proportions: rowsOf(proportions) })
    const fitted = meanMapClassifier({ l2: num(p, 'l2'), maxIter: 1000 }).fit(data)
    return { proba: rowsOf(fitted.predictProba(queries)) }
  },
  operator: (inputs, p) => {
    const [x, bags, proportions] = inputs as [Tensor, Tensor, Tensor]
    const map = meanOperator(x, toFlat(bags), rowsOf(proportions), {
      gamma: num(p, 'gamma'),
      graph: str(p, 'graph') as 'feature' | 'proportion',
    })
    // The reference leaves the intercept row, the class shares, out.
    return { operator: map.operator.slice(0, -1) }
  },
})
