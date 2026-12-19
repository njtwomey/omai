import { learnGolden, num, str } from '../../testing/learn.ts'
import { type Tensor, toArray } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { plsAlgorithm } from './cross-decomposition.ts'

// NIPALS on standardised blocks, one component per step, against the weights, loadings and score correlations of
// PLSRegression, PLSCanonical and CCA (fitted without scaling).
learnGolden('plsAlgorithm against scikit-learn cross decomposition', 'decomposition/cross_decomposition', {
  plsAlgorithm: ([x, y], p) => {
    const k = num(p, 'nComponents')
    const state = runAlgorithm(
      plsAlgorithm(
        toArray(x as Tensor) as number[][],
        toArray(y as Tensor) as number[][],
        str(p, 'variant') as 'regression' | 'canonical' | 'cca',
        k,
        { tol: 1e-13, maxIterations: 5000 },
      ),
      { maxSteps: k },
    ).state
    return {
      xWeights: state.xWeights,
      yWeights: state.yWeights,
      xLoadings: state.xLoadings,
      yLoadings: state.yLoadings,
      correlations: state.correlations,
    }
  },
})
