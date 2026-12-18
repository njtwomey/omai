import { learnGolden, str } from '../../testing/learn.ts'
import { type Tensor, tensor, toFlat } from '../tensor/index.ts'
import { mixtureDiscriminant, type SubclassCovariance } from './discriminant.ts'

learnGolden('mixtureDiscriminant against scikit-learn and scipy from a given start', 'mixture/discriminant', {
  mda: (inputs, p) => {
    const [x, y, start, held] = inputs as [Tensor, Tensor, Tensor, Tensor]
    const f = mixtureDiscriminant
      .with({
        subclasses: 2,
        covariance: str(p, 'covariance') as SubclassCovariance,
        init: toFlat(start),
        tol: 0,
        maxIter: 8,
      })
      .fit({ x, y })
    return {
      // Each component's share of all rows: the class prior times the weight within the class.
      weights: f.params.weights.flatMap((w, k) => w.map((v) => v * (f.params.priors[k] as number))),
      means: tensor(f.params.means.flat()),
      covariances: tensor(f.params.covariances.flat()),
      predictProba: f.predictProba(held),
    }
  },
  lda: (inputs) => {
    const [x, y, held] = inputs as [Tensor, Tensor, Tensor]
    const f = mixtureDiscriminant.with({ subclasses: 1, regCovar: 0 }).fit({ x, y })
    return { predictProba: f.predictProba(held) }
  },
})
