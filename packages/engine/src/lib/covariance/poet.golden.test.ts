import { learnGolden, num, str } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { type PoetHyper, poetAlgorithm, poetEstimator } from './poet.ts'

const hyperOf = (p: Readonly<Record<string, unknown>>): PoetHyper => ({
  selection: str(p, 'selection') as NonNullable<PoetHyper['selection']>,
  factors: num(p, 'factors'),
  constant: num(p, 'constant'),
  rule: str(p, 'rule') as NonNullable<PoetHyper['rule']>,
})

// The estimator and the stepped algorithm give the same state; both are held to the reference.
learnGolden('POET against a numpy transcription of Fan, Liao and Mincheva', 'covariance/poet', {
  poet: (inputs, p) => {
    const [x] = inputs as [Tensor]
    const f = poetEstimator(hyperOf(p)).fit({ x })
    const s = runAlgorithm(poetAlgorithm(x, hyperOf(p)), { maxSteps: 2 }).state
    if (JSON.stringify(s.covariance) !== JSON.stringify(f.params.covariance))
      throw new Error('the algorithm differs from the estimator')
    return {
      location: f.params.location,
      covariance: f.params.covariance,
      factors: f.params.factors,
      threshold: f.params.threshold,
      eigenvalues: f.params.eigenvalues,
    }
  },
})
