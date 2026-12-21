import { learnGolden, num } from '../../testing/learn.ts'
import { div, type Tensor, toFlat } from '../tensor/index.ts'
import { deming, totalLeastSquares } from './errors-in-variables.ts'

learnGolden(
  'total least squares against the orthogonal-distance objective minimised by BFGS',
  'linear/errors_in_variables',
  {
    totalLeastSquares: (inputs, p) => {
      const [x, y, sx] = inputs as [Tensor, Tensor, Tensor]
      const f = totalLeastSquares({ errorX: Array.from(toFlat(sx)), errorY: num(p, 'errorY') }).fit({ x, y })
      return { coef: f.params.coef, intercept: f.params.intercept }
    },
  },
)

// Deming regression is the same fit once each feature is divided by its error scale (the errors in x become equal and
// delta = errorY^2); its slopes are then divided by the scales again.
learnGolden(
  'Deming regression against the same objective, on the features in units of their errors',
  'linear/errors_in_variables',
  {
    totalLeastSquares: (inputs, p) => {
      const [x, y, sx] = inputs as [Tensor, Tensor, Tensor]
      const f = deming({ delta: num(p, 'errorY') ** 2 }).fit({ x: div(x, sx) as Tensor, y })
      const scales = toFlat(sx)
      return { coef: f.params.coef.map((c, j) => c / (scales[j] ?? 1)), intercept: f.params.intercept }
    },
  },
)
