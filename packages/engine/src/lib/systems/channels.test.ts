import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import * as systems from './index.ts'
import { hinfNormChannels } from './norms.ts'

const oscillator = () => systems.tf([1], [1, 0.2, 1])

describeAlgorithmChannels([algorithmRow(() => systems.hinfNormAlgorithm(oscillator()), hinfNormChannels, 30)])
