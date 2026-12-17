import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { rbfKernel } from '../kernels/index.ts'
import { arange, greater, mul, sin, stack, where } from '../tensor/index.ts'
import { epChannels, laplaceChannels } from './approximations.ts'
import * as G from './index.ts'
import { svgpChannels } from './svgp.ts'

const i = arange(12)
const x = stack([mul(i, 0.4)], 1)
const y = sin(mul(i, 0.4))
const labels = where(greater(y, 0), 1, 0)
const regression = { x, y }
const gram = () => rbfKernel().k(x)

describeAlgorithmChannels([
  algorithmRow(() => G.laplaceAlgorithm(gram(), labels), laplaceChannels, 30),
  algorithmRow(() => G.epAlgorithm(gram(), labels), epChannels, 36),
  algorithmRow(() => G.svgpAlgorithm(regression, { inducing: 4, batch: 6, learningRate: 0.05 }), svgpChannels, 30),
  algorithmRow(() => G.heteroscedasticGpAlgorithm(regression, { optimise: false }), G.heteroscedasticGpChannels, 40),
  algorithmRow(
    () => G.multiFidelityGpAlgorithm({ low: regression, high: regression }, { restarts: 1 }),
    G.multiFidelityGpChannels,
    60,
  ),
])
