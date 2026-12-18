import { learnGolden, num, str } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { claraAlgorithm, kMedoids, type MedoidState, pamAlgorithm } from './medoids.ts'

type Metric = 'euclidean' | 'cityblock'

const first = (inputs: readonly Tensor[]): Tensor => inputs[0] as Tensor

// What a run is compared on: the medoid rows, the medoid row each row is nearest to, and the total dissimilarity.
const summary = (
  medoids: readonly number[],
  labels: readonly number[],
  cost: number,
): { readonly medoids: number[]; readonly assigned: number[]; readonly cost: number[] } => ({
  medoids: [...medoids].sort((a, b) => a - b),
  assigned: labels.map((l) => medoids[l] ?? 0),
  cost: [cost],
})

const ofState = (s: MedoidState): ReturnType<typeof summary> => summary(s.medoids, s.labels, s.cost)

// PAM against the algorithm written out in numpy (scikit-learn has no k-medoids, and scikit-learn-extra is not installed);
// CLARA with a sample of every row is PAM, and with a smaller sample it can only be above the brute-force optimum.
learnGolden('k-medoids against PAM written out in numpy', 'cluster/medoids', {
  pamAlgorithm: (inputs, p) =>
    ofState(
      runAlgorithm(
        pamAlgorithm(first(inputs), { nClusters: num(p, 'nClusters'), metric: str(p, 'metric') as Metric }),
        {
          maxSteps: 200,
        },
      ).state,
    ),
  claraAlgorithmAllRows: (inputs, p) =>
    ofState(
      runAlgorithm(
        claraAlgorithm(first(inputs), {
          nClusters: num(p, 'nClusters'),
          metric: str(p, 'metric') as Metric,
          sampleSize: first(inputs).shape[0] ?? 0,
        }),
        { maxSteps: 3, key: key(0) },
      ).state,
    ),
  kMedoidsPam: (inputs, p) => {
    const fit = kMedoids
      .with({ nClusters: num(p, 'nClusters'), method: 'pam', metric: str(p, 'metric') as Metric })
      .fit({ x: first(inputs) })
    return summary(fit.params.medoidIndices, fit.params.labels, fit.params.inertia)
  },
  kMedoidsClaraAllRows: (inputs, p) => {
    const fit = kMedoids
      .with({
        nClusters: num(p, 'nClusters'),
        method: 'clara',
        sampleSize: first(inputs).shape[0] ?? 0,
        samples: 3,
        metric: str(p, 'metric') as Metric,
      })
      .fit({ x: first(inputs) }, { key: key(0) })
    return summary(fit.params.medoidIndices, fit.params.labels, fit.params.inertia)
  },
  claraBound: (inputs, p) => {
    const s = runAlgorithm(
      claraAlgorithm(first(inputs), {
        nClusters: num(p, 'nClusters'),
        metric: str(p, 'metric') as Metric,
        sampleSize: num(p, 'sampleSize'),
      }),
      { maxSteps: 8, key: key(1) },
    ).state
    return { gap: [Math.max(0, num(p, 'optimum') - s.cost)] }
  },
})
