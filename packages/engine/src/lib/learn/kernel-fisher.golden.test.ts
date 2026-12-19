import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { kernelFisherDiscriminant } from './discriminant.ts'

learnGolden(
  'the kernel Fisher discriminant against its generalised eigenproblem (scipy) and scikit-learn LDA',
  'learn/kernel_fisher',
  {
    kernelFisher: ([x, y, held], p) => ({
      proba: kernelFisherDiscriminant({
        kernel: 'rbf',
        kernelOptions: { gamma: num(p, 'gamma') },
        regularisation: num(p, 'mu'),
      })
        .fit({ x: x as Tensor, y: y as Tensor })
        .predictProba(held as Tensor),
    }),
  },
)
