import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { arange, greater, mod, mul, stack, where } from '../tensor/index.ts'
import { coveringChannels } from './covering.ts'
import * as R from './index.ts'
import { bayesianRuleListChannels, corelsChannels } from './lists.ts'
import { ripperChannels } from './ripper.ts'
import { decisionTableChannels, oneRChannels } from './sets.ts'

const i = arange(12)
const x = stack([mod(i, 4), mod(mul(i, 5), 7)], 1)
const y = where(greater(mod(i, 4), 1), 1, 0)
const data = { x, y }

describeAlgorithmChannels([
  algorithmRow(() => R.coveringAlgorithm(data), coveringChannels, 60),
  algorithmRow(() => R.corelsAlgorithm(data, { minSupport: 0.2 }), corelsChannels, 60),
  algorithmRow(() => R.bayesianRuleListAlgorithm(data, { minSupport: 0.2 }), bayesianRuleListChannels, 50),
  algorithmRow(() => R.ripperAlgorithm(data), ripperChannels, 60),
  algorithmRow(() => R.oneRAlgorithm(data), oneRChannels, 10),
  algorithmRow(() => R.decisionTableAlgorithm(data), decisionTableChannels, 10),
])
