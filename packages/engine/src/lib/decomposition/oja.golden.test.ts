import { learnGolden, num, str } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { type OjaRule, ojaPca } from './oja.ts'

// The largest entry of each axis positive: the sign of a principal axis is arbitrary.
const signFixed = (rows: readonly (readonly number[])[]): number[][] =>
  rows.map((row) => {
    const big = row.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a), 0)
    return row.map((v) => (big < 0 ? -v : v))
  })

// Full-batch steps are the exact averaged gradient, so the rules converge to the PCA of scikit-learn; the stream of small
// batches with a decaying rate is checked at the looser tolerance of its fixture.
learnGolden('Oja and Sanger PCA against scikit-learn PCA', 'decomposition/oja', {
  ojaPca: ([x], p) => {
    const fit = ojaPca
      .with({
        nComponents: num(p, 'nComponents'),
        rule: str(p, 'rule') as OjaRule,
        batchSize: num(p, 'batchSize'),
        epochs: num(p, 'epochs'),
        rate: num(p, 'rate'),
        decay: num(p, 'decay'),
      })
      .fit({ x: x as Tensor }, { key: key(0) })
    return {
      components: signFixed(fit.params.components),
      variance: fit.params.explainedVariance,
      ratio: fit.params.explainedVarianceRatio,
    }
  },
})
