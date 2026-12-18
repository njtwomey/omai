import { learnGolden, num, str } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import { type Tensor, tensor, toArray, toFlat } from '../tensor/index.ts'
import { bayesianGaussianMixture } from './estimators.ts'
import type { CovarianceType } from './gaussian.ts'
import type { WeightPrior } from './variational.ts'

// The estimator starts from its own k-means run, scikit-learn from its own: they are compared at the fixed point of the
// variational updates, with the components in the canonical order of the oracle (the active ones by the first
// coordinate of the mean, then the switched-off ones by weight).
const canonicalOrder = (
  weights: readonly number[],
  means: readonly (readonly number[])[],
  active: number,
): number[] => {
  const byWeight = weights.map((_, i) => i).sort((a, b) => (weights[b] ?? 0) - (weights[a] ?? 0) || a - b)
  const head = byWeight.slice(0, active).sort((a, b) => (means[a]?.[0] ?? 0) - (means[b]?.[0] ?? 0))
  return [...head, ...byWeight.slice(active)]
}

learnGolden(
  'the Bayesian Gaussian mixture estimator against scikit-learn at the variational fixed point',
  'mixture/bayesian_estimator',
  {
    bayesianMixture: (inputs, p) => {
      const [x, held] = inputs as [Tensor, Tensor]
      const weightPrior = str(p, 'weightPrior') as WeightPrior
      const f = bayesianGaussianMixture
        .with({
          nComponents: num(p, 'components'),
          covarianceType: str(p, 'covarianceType') as CovarianceType,
          weightPrior,
          weightConcentrationPrior: num(p, 'concentration'),
          tol: 1e-12,
          maxIter: 5000,
        })
        .fit({ x }, { key: key(0), explain: false })
      const post = f.params.posterior
      const order = canonicalOrder(f.params.weights, f.params.means, num(p, 'active'))
      const rank = Array.from(order, (_, i) => order.indexOf(i))
      const pick = <T>(values: readonly T[]): T[] => order.map((i) => values[i] as T)
      const proba = toArray(f.predictProba(held)) as number[][]
      const concentration =
        weightPrior === 'dirichlet_process'
          ? (post.concentration as [number[], number[]]).map((c) => pick(c))
          : pick(post.concentration as number[])
      return {
        weights: pick(f.params.weights),
        means: tensor(pick(f.params.means)),
        covariances: tensor(pick(f.params.covariances)),
        degreesOfFreedom: pick(post.degreesOfFreedom),
        meanPrecision: pick(post.meanPrecision),
        concentration: tensor(concentration),
        labels: Array.from(toFlat(f.predict(held)), (c) => rank[c] ?? -1),
        predictProba: tensor(proba.map((r) => pick(r))),
        scoreSamples: f.scoreSamples(held),
        score: f.score({ x: held }),
      }
    },
  },
)
