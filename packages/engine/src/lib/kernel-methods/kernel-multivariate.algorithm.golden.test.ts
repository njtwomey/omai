import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { kernelPlsAlgorithm, kernelPlsDefaults } from './kernel-multivariate.ts'

// The largest entry of the vector positive: the sign of a score vector is arbitrary.
const signFixed = (v: readonly number[]): number[] => {
  const big = v.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a), 0)
  return v.map((e) => (big < 0 ? -e : e))
}

// The algorithm itself, run to completion: unit score vectors up to sign, and the squared norm of the targets left.
learnGolden('kernelPlsAlgorithm against scikit-learn PLSRegression', 'kernel_methods/kernel_multivariate', {
  kernelPlsAlgorithm: ([x, y], p) => {
    const run = runAlgorithm(
      kernelPlsAlgorithm(
        { x: x as Tensor, y: y as Tensor },
        {
          ...kernelPlsDefaults,
          kernel: 'linear',
          gamma: 1,
          nComponents: num(p, 'nComponents'),
          tol: 1e-15,
          maxIterations: 20000,
        },
      ),
      { maxSteps: 50 },
    )
    return {
      scores: run.state.scores.map(signFixed),
      residual: [run.state.targets.reduce((a, v) => a + v * v, 0)],
    }
  },
})
