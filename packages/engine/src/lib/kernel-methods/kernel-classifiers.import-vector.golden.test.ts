import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { importVectorMachine } from './kernel-classifiers.ts'

// With every row an import vector this is kernel logistic regression (scikit-learn's LogisticRegression on Nystroem
// features); for fewer, the greedy search of the oracle written out with converged fits.
learnGolden(
  'import vector machine against scikit-learn and a greedy search written out',
  'kernel_methods/kernel_classifiers',
  {
    ivm: ([x, y, xt], p) => {
      const fit = importVectorMachine({
        kernel: 'rbf',
        gamma: num(p, 'gamma'),
        lambda: num(p, 'lam'),
        nImport: num(p, 'nImport'),
        tol: 0,
      }).fit({ x: x as Tensor, y: y as Tensor })
      return {
        centres: fit.params.centres,
        decision: fit.decisionFunction(xt as Tensor),
        size: [fit.params.centres.length],
      }
    },
  },
)
