import { learnGolden, num } from '../../testing/learn.ts'
import { convolutionalSparseCode } from '../optim/index.ts'
import type { Tensor } from '../tensor/index.ts'

// The coding step of convolutional dictionary learning, which `convolutionalDictionaryMethod` runs every round, against
// a lasso on the Toeplitz design of every shift of every filter (scikit-learn's `Lasso`, with its alpha as lambda / N).
// The filter step is a non-convex alternation without a counterpart in scikit-learn.
learnGolden(
  'convolutional coding against scikit-learn Lasso on the shift design',
  'decomposition/convolutional_method',
  {
    convolutionalCode: ([filters, y], p) => {
      const fit = convolutionalSparseCode(filters as Tensor, y as Tensor, {
        lambda: num(p, 'lam'),
        maxSteps: 50000,
        gradTol: 1e-12,
      })
      return { codes: fit.codes, objective: [fit.objective], nonzeros: [fit.nonzeros] }
    },
  },
)
