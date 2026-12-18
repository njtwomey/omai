import { learnGolden, num } from '../../testing/learn.ts'
import { type Tensor, toArray } from '../tensor/index.ts'
import { sparsePca } from './pca.ts'

// The largest entry of each axis positive: the sign of a principal axis is arbitrary.
const signFixed = (rows: readonly (readonly number[])[]): number[][] =>
  rows.map((row) => {
    const big = row.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a), 0)
    return row.map((v) => (big < 0 ? -v : v))
  })

// omai's alpha (a fraction of the largest loading) is not scikit-learn's (an L1 weight), so the two are compared where
// they share a convention: no sparsity, the ridge projection on given components, and the supports of three variable groups.
learnGolden('sparsePca against scikit-learn PCA and SparsePCA', 'decomposition/pca', {
  sparsePcaDense: ([x], p) => {
    const fit = sparsePca.with({ nComponents: num(p, 'nComponents'), alpha: 0 }).fit({ x: x as Tensor })
    return { components: signFixed(fit.params.components) }
  },
  sparsePcaTransform: ([components, mean, held], p) => {
    const k = (components as Tensor).shape[0] ?? 1
    const fit = sparsePca.with({ nComponents: k, ridgeAlpha: num(p, 'ridgeAlpha') }).revive({
      mean: toArray(mean as Tensor) as number[],
      components: toArray(components as Tensor) as number[][],
      explainedVariance: [],
      explainedVarianceRatio: [],
      singularValues: [],
      noiseVariance: 0,
      whiten: false,
    })
    return { scores: fit.transform(held as Tensor) }
  },
  sparsePcaSupports: ([x], p) => {
    const fit = sparsePca.with({ nComponents: num(p, 'nComponents'), alpha: num(p, 'alpha') }).fit({ x: x as Tensor })
    const rows = fit.params.components.map((row) => row.map((v) => (Math.abs(v) > 1e-8 ? 1 : 0)))
    // Ordered by the first variable each uses, as the fixture's rows are.
    rows.sort((a, b) => {
      for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return (b[i] ?? 0) - (a[i] ?? 0)
      return 0
    })
    return { supports: rows }
  },
})
