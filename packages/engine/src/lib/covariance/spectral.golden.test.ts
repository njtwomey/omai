import { learnGolden, num, str } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { type SpectralCleaningHyper, spectralCleaningAlgorithm, spectralCleaningEstimator } from './spectral.ts'

const hyperOf = (p: Readonly<Record<string, unknown>>): SpectralCleaningHyper => ({
  method: str(p, 'method') as NonNullable<SpectralCleaningHyper['method']>,
  noise: str(p, 'noise') as NonNullable<SpectralCleaningHyper['noise']>,
  variance: num(p, 'variance'),
  margin: num(p, 'margin'),
  components: num(p, 'components'),
})

// The estimator and the stepped algorithm give the same state; both are held to the reference. The precision and the
// distances are in the fixture only where the cleaned matrix is not singular, so those keys are read when present.
learnGolden('spectral cleaning against a numpy transcription of denoising and detoning', 'covariance/spectral', {
  spectral: (inputs, p) => {
    const [x, held] = inputs as [Tensor, Tensor]
    const f = spectralCleaningEstimator(hyperOf(p)).fit({ x })
    const s = runAlgorithm(spectralCleaningAlgorithm(x, hyperOf(p)), { maxSteps: 2 }).state
    if (JSON.stringify(s.covariance) !== JSON.stringify(f.params.covariance))
      throw new Error('the algorithm differs from the estimator')
    return {
      location: f.params.location,
      covariance: f.params.covariance,
      precision: f.params.precision,
      mahalanobis: f.mahalanobis(held),
      nSignal: f.params.nSignal,
      variance: f.params.variance,
      edge: f.params.edge,
    }
  },
})
