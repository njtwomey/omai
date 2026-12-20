import { normal } from 'omai-engine/dists'
import { key } from 'omai-engine/random'
import { meanDifference, permutationTest } from 'omai-engine/stats'
import { ttestInd } from 'omai-engine/stats/tests'
import { cartesian, histogram, referenceLines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Statistics and tests',
  lede: 'Descriptive statistics, hypothesis tests, resampling and covariance.',
  body: [
    "`omai-engine/stats` has what scipy.stats and statsmodels give for samples: descriptive statistics, the classical tests (t, Mann-Whitney, Kolmogorov-Smirnov, chi-square, Fisher's exact), kernel tests (MMD, HSIC), multiple-testing corrections, effect sizes, the bootstrap and permutation tests. Each test returns a record with the statistic, the p-value and, where it applies, an effect size and the assumptions checked. `omai-engine/covariance` estimates covariance matrices: empirical, shrunk (Ledoit-Wolf, OAS), robust (minimum covariance determinant) and sparse (graphical lasso).",
    'Below, two samples of 30 are drawn, the second shifted by 0.5. A permutation test asks how often relabelling the 60 values at random gives a difference of means as large as the one seen.',
  ],
  reading: [
    'The histogram is the difference of means under random relabelling, the null distribution; the line is the difference observed. The p-value is the share of the null at least as far from zero as the line, and the t test, which assumes normal samples, gives nearly the same.',
  ],
  api: ['stats', 'covariance'],
  examples: ['metrics/roc'],
  next: [
    'Print `ttestInd(first, second).pValue` beside the permutation p-value.',
    'Shrink the shift to 0.2 and see the line move into the null.',
    'Use `bootstrap` for a confidence interval of the difference.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const first = normal(0, 1).sample(key(8), [30])
  const second = normal(0.5, 1).sample(key(9), [30])
  // Random relabellings of the 60 values give the null distribution.
  const test = permutationTest([second, first], meanDifference, { key: key(10) })
  const classical = ttestInd(second, first)
  const pValues = `permutation p = ${test.pValue.toFixed(3)}, t test p = ${classical.pValue.toFixed(3)}`
  const observed = { value: test.statistic, label: `observed: ${pValues}` }
  const nullDistribution = histogram(test.nullDistribution ?? [], { mode, bins: 40 })
  return cartesian([nullDistribution, referenceLines({ x: [observed] }, { mode })], {
    mode,
    x: { label: 'difference of means' },
    y: { label: 'count' },
  })
}
// endregion
