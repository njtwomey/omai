import { expect } from 'vitest'
import { learnGolden, num } from '../../testing/learn.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { copod, ecod, hbos } from './marginal-scores.ts'

// pyod has these three but is not installed: the cases are the definitions of the papers written out in numpy and scipy.
const flat = (t: Tensor): number[] => Array.from(toFlat(t))

learnGolden('the marginal-distribution outlier scores against the papers in numpy', 'anomaly/marginal_scores', {
  hbos: (inputs, p) => {
    const [x, q] = inputs as [Tensor, Tensor]
    const bins = typeof p['bins'] === 'string' ? (p['bins'] as 'sqrt') : num(p, 'bins')
    const f = hbos({
      bins,
      dynamic: p['dynamic'] === true,
      floor: num(p, 'floor'),
      contamination: num(p, 'contamination'),
    }).fit({ x })
    return {
      featureScores: toArray(f.featureScores(q)) as number[][],
      scores: flat(f.anomalyScores(q)),
      decision: flat(f.decisionFunction(q)),
      predict: flat(f.predict(q)),
      threshold: f.params.threshold,
    }
  },
  ecod: (inputs, p) => {
    const [x, q] = inputs as [Tensor, Tensor]
    const fitted = [ecod, copod].map((make) => make({ contamination: num(p, 'contamination') }).fit({ x }))
    const f = fitted[0]
    const c = fitted[1]
    if (f === undefined || c === undefined) throw new Error('no fit')
    // COPOD is the same score under the name of the earlier paper.
    expect(flat(c.anomalyScores(q))).toEqual(flat(f.anomalyScores(q)))
    const terms = f.dimensionalScores(q)
    return {
      scores: flat(f.anomalyScores(q)),
      inSample: flat(f.anomalyScores(x, { inSample: true })),
      left: toArray(terms.left) as number[][],
      right: toArray(terms.right) as number[][],
      skewed: toArray(terms.skewed) as number[][],
      decision: flat(f.decisionFunction(q)),
      predict: flat(f.predict(q)),
      threshold: f.params.threshold,
    }
  },
})
