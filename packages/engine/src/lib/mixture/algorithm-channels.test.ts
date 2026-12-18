import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { key } from '../random/index.ts'
import { add, arange, cos, equal, greater, mod, mul, sin, stack, where } from '../tensor/index.ts'
import { clusterThenLabelChannels } from './cluster-then-label.ts'
import { mixtureOfExpertsChannels } from './experts.ts'
import { gaussianEmChannels } from './gaussian.ts'
import * as M from './index.ts'
import { variationalMixtureChannels } from './variational.ts'

const i = arange(24)
const group = where(greater(i, 11), 1, 0)
const x = stack([add(mul(group, 5), sin(mul(i, 1.3))), add(mul(group, 5), cos(mul(i, 0.7)))], 1)
const y = add(mul(sin(mul(i, 1.3)), 2), mul(group, 3))
const start = {
  weights: [0.5, 0.5],
  means: [
    [0, 0],
    [5, 5],
  ],
  covariances: [
    [
      [1, 0],
      [0, 1],
    ],
    [
      [1, 0],
      [0, 1],
    ],
  ],
}
const responsibilities = Array.from({ length: 24 }, (_, n) => (n > 11 ? [0.2, 0.8] : [0.8, 0.2]))
const variational = (data = x) => M.variationalMixtureAlgorithm(data, responsibilities, M.variationalPriors(data, 2))

describeAlgorithmChannels([
  algorithmRow(() => M.mixtureOfExpertsAlgorithm(x, y, { nExperts: 2 }, key(0)), mixtureOfExpertsChannels, 60),
  algorithmRow(() => M.gaussianEmAlgorithm(x, start), gaussianEmChannels, 50),
  algorithmRow(() => M.semiSupervisedEmAlgorithm(x, where(greater(i, 11), 1, 0)), gaussianEmChannels, 50),
  algorithmRow(() => variational(), variationalMixtureChannels, 60),
  algorithmRow(
    () =>
      M.clusterThenLabelAlgorithm(
        { x, y: where(equal(mod(i, 4), 0), group, -1) },
        { covarianceType: 'full', tol: 1e-3, regCovar: 1e-6, minMass: 1e-6, maxIter: 100, nInit: 1, init: start },
        key(0),
      ),
    clusterThenLabelChannels,
    50,
  ),
])
