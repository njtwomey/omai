import { learnGolden, num } from '../../testing/learn.ts'
import { matmul, type Tensor, tensor, transpose } from '../tensor/index.ts'
import { relevantComponentAnalysis } from './relevant-components.ts'

const metricOf = (components: readonly (readonly number[])[]): Tensor => {
  const a = tensor(components)
  return matmul(transpose(a), a) as Tensor
}

learnGolden(
  'relevant component analysis against the algorithm of metric-learn, in numpy and scipy',
  'learn/relevant_components',
  {
    full: ([x, chunks], p) => {
      const f = relevantComponentAnalysis({ epsilon: num(p, 'epsilon') }).fit({ x: x as Tensor, y: chunks as Tensor })
      return {
        components: tensor(f.params.components),
        metric: metricOf(f.params.components),
        withinCovariance: tensor(f.params.withinCovariance),
        eigenvalues: tensor(f.params.eigenvalues),
      }
    },
    reduced: ([x, chunks], p) => {
      const f = relevantComponentAnalysis({ nComponents: num(p, 'nComponents') }).fit({
        x: x as Tensor,
        y: chunks as Tensor,
      })
      const a = tensor(f.params.components)
      return {
        metric: metricOf(f.params.components),
        withinCovariance: tensor(f.params.withinCovariance),
        whitened: matmul(matmul(a, tensor(f.params.withinCovariance)), transpose(a)) as Tensor,
      }
    },
  },
)
