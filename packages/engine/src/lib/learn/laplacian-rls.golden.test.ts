import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { type LaplacianRlsHyper, laplacianRlsClassifier, laplacianRlsRegressor } from './semi-supervised.ts'

const hyperOf = (p: Readonly<Record<string, unknown>>): Partial<LaplacianRlsHyper> => ({
  kernel: 'rbf',
  gamma: num(p, 'gamma'),
  gammaA: num(p, 'gammaA'),
  gammaI: num(p, 'gammaI'),
  nNeighbors: num(p, 'neighbours'),
  graphGamma: num(p, 'graphGamma'),
  normalised: p['normalised'] === true,
})

learnGolden(
  'Laplacian RLS against its closed form (scikit-learn graph and kernel, scipy Laplacian)',
  'learn/laplacian_rls',
  {
    classifier: ([x, y, held], p) => ({
      decision: laplacianRlsClassifier(hyperOf(p))
        .fit({ x: x as Tensor, y: y as Tensor })
        .decisionFunction(held as Tensor),
    }),
    regressor: ([x, y, held], p) => ({
      decision: laplacianRlsRegressor(hyperOf(p))
        .fit({ x: x as Tensor, y: y as Tensor })
        .decisionFunction(held as Tensor),
    }),
  },
)
