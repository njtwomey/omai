import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { add, arange, cos, greater, mod, mul, sin, stack, where } from '../tensor/index.ts'
import * as S from './index.ts'
import { kaplanMeierChannels } from './kaplan-meier.ts'
import { survivalForestChannels } from './random-survival-forest.ts'

const i = arange(24)
const time = add(mod(mul(i, 7), 24), 1)
const event = where(greater(mod(i, 4), 0), 1, 0)
const x = stack([sin(mul(i, 1.3)), cos(mul(i, 0.7))], 1)

describeAlgorithmChannels([
  algorithmRow(() => S.kaplanMeierAlgorithm(time, event), kaplanMeierChannels, 24),
  algorithmRow(() => S.survivalForestAlgorithm({ x, time, event }, { trees: 5 }), survivalForestChannels, 5),
])
