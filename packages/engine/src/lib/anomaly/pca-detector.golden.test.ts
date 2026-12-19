import { learnGolden, num, str } from '../../testing/learn.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { type PcaStatistic, pcaDetector } from './pca-detector.ts'

// pyod's PCA detector is a different score and is not installed: the statistics (Q and Hotelling's T-squared), the limits
// and the thresholds are written out in the oracle case from scikit-learn's PCA and scipy's quantiles.
const flat = (t: Tensor): number[] => Array.from(toFlat(t))

learnGolden('the PCA detector against scikit-learn PCA and the control limits', 'anomaly/pca_detector', {
  pcaDetector: (inputs, p) => {
    const [x, q] = inputs as [Tensor, Tensor]
    const f = pcaDetector({
      nComponents: num(p, 'nComponents'),
      statistic: str(p, 'statistic') as PcaStatistic,
      threshold: str(p, 'rule') as 'contamination' | 'control-limit',
      contamination: num(p, 'contamination'),
      confidence: num(p, 'confidence'),
    }).fit({ x })
    const stats = f.statistics(q)
    return {
      components: f.params.components.map((row) => row.map(Math.abs)),
      variances: f.params.variances,
      residualVariances: f.params.residualVariances,
      limitQ: f.params.limits.q,
      limitT2: f.params.limits.t2,
      q: flat(stats.q),
      t2: flat(stats.t2),
      contributions: toArray(f.contributions(q)) as number[][],
      reconstruct: toArray(f.reconstruct(q)) as number[][],
      scores: flat(f.anomalyScores(q)),
      decision: flat(f.decisionFunction(q)),
      predict: flat(f.predict(q)),
      threshold: f.params.threshold,
    }
  },
})
