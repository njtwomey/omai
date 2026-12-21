import { describe, expect, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { key } from '../random/index.ts'
import { spearman } from '../stats/index.ts'
import { type Tensor, tensor, toFlat } from '../tensor/index.ts'
import { averagePathLength, extendedIsolationForest, isolationForest } from './isolation.ts'

// Random trees: a forest agrees with scikit-learn's only in expectation, so the scores are held to the average of twenty of
// its forests within a few standard deviations of one forest, and the ranking of the rows is checked besides (the
// Spearman correlation against a floor from scikit-learn's own spread, and the rows it ranks as most anomalous).
const topOf = (scores: readonly number[], k: number): number[] =>
  scores
    .map((s, i) => [s, i] as const)
    .sort((a, b) => b[0] - a[0])
    .slice(0, k)
    .map(([, i]) => i)
    .sort((a, b) => a - b)

describe('the isolation forests against scikit-learn', () => {
  for (const c of loadFixture('anomaly/isolation').cases) {
    it(c.name, () => {
      const inputs = c.inputs.map((v) => decode(v) as Tensor)
      if (c.fn === 'pathLength') {
        expectMatches(
          tensor(Array.from(toFlat(inputs[0] as Tensor), averagePathLength)),
          c.output,
          c.rtol,
          c.atol,
          c.name,
        )
        return
      }
      const [x, q] = inputs as [Tensor, Tensor]
      const p = c.params
      const hyper = {
        nEstimators: p['trees'] as number,
        maxSamples: p['samples'] as number,
        ...(p['extensionLevel'] === undefined ? {} : { extensionLevel: p['extensionLevel'] as number }),
      }
      // The extended cases go through the extended estimator, the others through the plain one.
      const model = p['extended'] === true ? extendedIsolationForest(hyper) : isolationForest(hyper)
      const fitted = model.fit({ x }, { key: key(11) })
      const scores = Array.from(toFlat(fitted.anomalyScores(x)))
      const novel = Array.from(toFlat(fitted.anomalyScores(q)))
      const want = c.output as { scores: unknown; novel: unknown }
      if (p['strict'] === true) {
        expectMatches(tensor(scores), want.scores, c.rtol, c.atol, `${c.name}/scores`)
        expectMatches(tensor(novel), want.novel, c.rtol, c.atol, `${c.name}/novel`)
      }
      const reference = toFlat(decode(want.scores) as Tensor)
      expect(spearman(scores, reference).statistic).toBeGreaterThanOrEqual(p['minSpearman'] as number)
      expect(topOf(scores, p['outliers'] as number)).toEqual(Array.from(toFlat(decode(p['top']) as Tensor)))
    })
  }
})
