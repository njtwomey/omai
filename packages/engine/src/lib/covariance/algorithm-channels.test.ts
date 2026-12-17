import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { key, normal } from '../random/index.ts'
import { toArray } from '../tensor/index.ts'
import { adaptiveGraphicalLassoChannels } from './adaptive-graphical-lasso.ts'
import { graphicalLassoSelectionChannels } from './graph-selection.ts'
import { graphicalLassoChannels } from './graphical-lasso.ts'
import * as covariance from './index.ts'
import { selectCovarianceChannels } from './model-selection.ts'
import { nearestCorrelationChannels } from './nearest.ts'
import { climeChannels, neighbourhoodSelectionChannels } from './neighbourhood.ts'
import { nonlinearShrinkageChannels } from './nonlinear-shrinkage.ts'
import { poetChannels } from './poet.ts'
import { glassoNonparanormalChannels } from './rank.ts'
import { cStepChannels } from './robust.ts'
import { shrinkageChannels } from './shrinkage.ts'
import { shrinkagePathChannels, targetShrinkageChannels } from './shrinkage-targets.ts'
import { spectralCleaningChannels } from './spectral.ts'

const x = toArray(normal(key(1), [20, 3])) as number[][]
const s = [
  [1, 0.5, 0.2],
  [0.5, 1, 0.3],
  [0.2, 0.3, 1],
]
const indefinite = [
  [1, 0.9, 0.2],
  [0.9, 1, 0.9],
  [0.2, 0.9, 1],
]

describeAlgorithmChannels([
  algorithmRow(() => covariance.adaptiveGraphicalLassoAlgorithm(s, 0.1), adaptiveGraphicalLassoChannels, 30),
  algorithmRow(
    () => covariance.graphicalLassoSelectionAlgorithm(x, { method: 'ebic', alphas: 4 }),
    graphicalLassoSelectionChannels,
    30,
  ),
  algorithmRow(() => covariance.graphicalLassoAlgorithm(s, 0.1), graphicalLassoChannels, 30),
  algorithmRow(() => covariance.selectCovarianceAlgorithm(x, undefined, { folds: 3 }), selectCovarianceChannels, 20),
  algorithmRow(() => covariance.nearestCorrelationAlgorithm(indefinite), nearestCorrelationChannels, 60),
  algorithmRow(() => covariance.neighbourhoodSelectionAlgorithm(x), neighbourhoodSelectionChannels, 30),
  algorithmRow(() => covariance.climeAlgorithm(s), climeChannels, 30),
  algorithmRow(() => covariance.nonlinearShrinkageAlgorithm(x), nonlinearShrinkageChannels, 30),
  algorithmRow(() => covariance.poetAlgorithm(x), poetChannels, 30),
  algorithmRow(() => covariance.glassoNonparanormalAlgorithm(x, 0.1), glassoNonparanormalChannels, 30),
  algorithmRow(() => covariance.cStepAlgorithm(x, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]), cStepChannels, 30),
  algorithmRow(() => covariance.fastMcdAlgorithm(x, { nTrials: 5 }), cStepChannels, 30),
  algorithmRow(() => covariance.shrinkagePathAlgorithm(x, { intensities: [0, 0.5, 1] }), shrinkagePathChannels, 30),
  algorithmRow(() => covariance.targetShrinkageAlgorithm(x), targetShrinkageChannels, 30),
  algorithmRow(() => covariance.shrinkageAlgorithm(x, { method: 'oas' }), shrinkageChannels, 30),
  algorithmRow(() => covariance.spectralCleaningAlgorithm(x), spectralCleaningChannels, 30),
])
