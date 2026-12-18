import { learnGolden, num } from '../../testing/learn.ts'
import { signFixedColumns } from '../../testing/signs.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { classicalMds, classicalMdsAlgorithm, smacofAlgorithm } from './mds.ts'

const rowsOf = (t: Tensor): number[][] => toArray(t) as number[][]

// Classical MDS: the principal component scores for Euclidean dissimilarities (scikit-learn's PCA), numpy's symmetric
// eigensolver for the rest, both with the sign of each column fixed. SMACOF: scikit-learn's `smacof` from the same
// start, after a number of iterations with the convergence test off, and run to convergence.
learnGolden('MDS algorithms against scikit-learn and numpy', 'manifold/mds', {
  classical: ([d], p) => {
    const k = num(p, 'k')
    const n = (d as Tensor).shape[0] ?? 0
    const { state } = runAlgorithm(classicalMdsAlgorithm(toFlat(d as Tensor), n, k), { maxSteps: 1 })
    return {
      embedding: signFixedColumns(state.x),
      stress: [state.stress],
      eigenvalues: classicalMds(rowsOf(d as Tensor), k).eigenvalues,
    }
  },
  steps: ([d, init], p) => {
    const alg = smacofAlgorithm(toFlat(d as Tensor), rowsOf(init as Tensor), {
      eps: 0,
      metric: p['metric'] === true,
    })
    const { state } = runAlgorithm(alg, { maxSteps: num(p, 'steps') })
    return { embedding: state.x, stress: [state.stress] }
  },
  converged: ([d, init], p) => {
    const alg = smacofAlgorithm(toFlat(d as Tensor), rowsOf(init as Tensor), {
      eps: num(p, 'eps'),
      metric: p['metric'] === true,
    })
    const { state, steps } = runAlgorithm(alg, { maxSteps: 500 })
    return { embedding: state.x, stress: [state.stress], iterations: [steps] }
  },
})
