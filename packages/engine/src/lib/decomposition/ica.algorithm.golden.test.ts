import { learnGolden, num, str } from '../../testing/learn.ts'
import { type Tensor, toArray } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { fastIcaDeflationAlgorithm, type IcaContrast } from './ica.ts'

// The deflationary fixed-point iteration on whitened data (scikit-learn's FastICA with whiten=False), one component per step.
learnGolden('fastIcaDeflationAlgorithm against scikit-learn FastICA (deflation, no whitening)', 'decomposition/ica', {
  fastIcaDeflation: ([z, init], p) => {
    const k = (init as Tensor).shape[0] ?? 1
    const state = runAlgorithm(
      fastIcaDeflationAlgorithm(toArray(z as Tensor) as number[][], toArray(init as Tensor) as number[][], {
        fun: str(p, 'fun') as IcaContrast,
        tol: num(p, 'tol'),
        maxIterations: num(p, 'maxIter'),
      }),
      { maxSteps: k },
    ).state
    return { unmixing: state.w }
  },
})
