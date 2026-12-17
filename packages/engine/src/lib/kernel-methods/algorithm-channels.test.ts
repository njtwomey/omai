import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { linearKernel, rbfKernel } from '../kernels/index.ts'
import { add, arange, cos, greater, mul, sin, stack, where } from '../tensor/index.ts'
import * as K from './index.ts'
import { kernelPlsChannels } from './kernel-multivariate.ts'
import { mklChannels } from './multiple-kernel.ts'
import { krlsChannels, normaChannels } from './online-kernel.ts'
import { expansionChannels, klmsChannels } from './online-learners.ts'

const i = arange(12)
const x = stack([sin(mul(i, 1.3)), cos(mul(i, 0.7))], 1)
const y = add(sin(mul(i, 1.3)), mul(cos(mul(i, 0.7)), 0.5))
const labels = where(greater(y, 0), 1, 0)
const regression = { x, y }
const binary = { x, y: labels }
const grams = () => [linearKernel().k(x), rbfKernel().k(x)]

describeAlgorithmChannels([
  algorithmRow(() => K.kernelPlsAlgorithm(regression, K.kernelPlsDefaults), kernelPlsChannels, 5),
  algorithmRow(() => K.mklAlgorithm(grams(), y), mklChannels, 30),
  algorithmRow(() => K.krlsAlgorithm(regression, K.krlsDefaults), krlsChannels, 30),
  algorithmRow(() => K.normaAlgorithm(regression, K.normaDefaults), normaChannels, 30),
  algorithmRow(() => K.klmsAlgorithm(regression, K.klmsDefaults), klmsChannels, 30),
  algorithmRow(() => K.kernelPerceptronAlgorithm(binary, K.kernelPerceptronDefaults), expansionChannels, 30),
  algorithmRow(
    () => K.kernelPassiveAggressiveAlgorithm(binary, K.kernelPassiveAggressiveDefaults),
    expansionChannels,
    30,
  ),
])
