import { learnGolden, num, str } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { canonicalLabels } from './_support.ts'
import { hdbscanClustering, hdbscanEstimator } from './density.ts'

type Selection = 'eom' | 'leaf'

const settings = (p: Readonly<Record<string, unknown>>) => ({
  minClusterSize: num(p, 'minClusterSize'),
  minSamples: num(p, 'minSamples') < 0 ? null : num(p, 'minSamples'),
  selection: str(p, 'selection') as Selection,
  alpha: num(p, 'alpha'),
  allowSingleCluster: num(p, 'allowSingleCluster') === 1,
})

// The HDBSCAN estimators over the settings that change the tree and its cut, against scikit-learn's HDBSCAN: labels
// (noise is -1) and membership strengths.
learnGolden('hdbscanEstimator against scikit-learn HDBSCAN', 'cluster/hdbscan', {
  hdbscan: ([x], p) => {
    const fit = hdbscanEstimator.with(settings(p)).fit({ x: x as Tensor })
    return { labels: canonicalLabels(fit.params.labels), probabilities: fit.params.probabilities }
  },
})

learnGolden('hdbscanClustering against scikit-learn HDBSCAN', 'cluster/hdbscan', {
  hdbscan: ([x], p) => {
    const fit = hdbscanClustering(settings(p)).fit({ x: x as Tensor })
    return { labels: canonicalLabels(fit.params.labels), probabilities: fit.params.probabilities }
  },
})
