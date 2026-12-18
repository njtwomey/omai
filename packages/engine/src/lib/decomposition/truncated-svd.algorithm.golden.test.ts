import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { type Tensor, tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { truncatedSvdAlgorithm } from './truncated-svd.ts'

// The algorithm itself on the TruncatedSVD fixture of scikit-learn (the fixture's `transform` and `inverse` are the
// estimator's verbs and are checked there).
describe('truncatedSvdAlgorithm against scikit-learn TruncatedSVD', () => {
  for (const c of loadFixture('decomposition/truncated_svd').cases) {
    it(c.name, () => {
      const x = decode(c.inputs[0]) as Tensor
      const p = c.params as Record<string, unknown>
      const state = runAlgorithm(
        truncatedSvdAlgorithm(x, p['nComponents'] as number, {
          solver: p['solver'] as 'full' | 'randomized',
          nIter: 7,
        }),
        { maxSteps: 1 },
      ).state
      const out = c.output as Record<string, unknown>
      expectMatches(tensor(state.components), out['components'], c.rtol, c.atol, `${c.name} components`)
      expectMatches(tensor(state.singularValues), out['singularValues'], c.rtol, c.atol, `${c.name} singular values`)
      expectMatches(tensor(state.explainedVariance), out['explainedVariance'], c.rtol, c.atol, `${c.name} variance`)
      expectMatches(
        tensor(state.explainedVarianceRatio),
        out['explainedVarianceRatio'],
        c.rtol,
        c.atol,
        `${c.name} variance ratio`,
      )
    })
  }
})
