import { learnGolden, num } from '../../testing/learn.ts'
import { type Tensor, toFlat, unstack } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { mklAlgorithm, mklProblem } from './multiple-kernel.ts'

const softmax = (u: ArrayLike<number>): number[] => {
  const e = Array.from(u, (v) => Math.exp(v))
  const total = e.reduce((a, b) => a + b, 0)
  return e.map((v) => v / total)
}

// The criterion is written out in numpy (no library has it): its values at given unknowns, and its minimiser by BFGS.
learnGolden('multiple kernel learning criterion against numpy and scipy', 'kernel_methods/multiple_kernel', {
  mklCriterion: ([grams, y, unknowns], p) => {
    const problem = mklProblem(unstack(grams as Tensor, 0), y as Tensor, num(p, 'lam'))
    const values = unstack(unknowns as Tensor, 0).map((u) => toFlat(problem.objective(u) as Tensor)[0] ?? Number.NaN)
    return { values }
  },
  mklMinimiser: ([grams, y], p) => {
    const run = runAlgorithm(mklAlgorithm(unstack(grams as Tensor, 0), y as Tensor, { lambda: num(p, 'lam') }), {
      maxSteps: 500,
    })
    const u = Array.from((run.state as { readonly x: ArrayLike<number> }).x)
    const problem = mklProblem(unstack(grams as Tensor, 0), y as Tensor, num(p, 'lam'))
    const objective = toFlat(problem.objective(u as unknown as Tensor) as Tensor)[0] ?? Number.NaN
    return { weights: softmax(u), objective: [objective] }
  },
})
