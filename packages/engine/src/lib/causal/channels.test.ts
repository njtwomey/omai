import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { describeChannels } from '../../testing/channels.ts'
import { add, arange, cos, greater, mul, sin, stack, toFlat, where } from '../tensor/index.ts'
import { entropyBalancingChannels } from './balancing.ts'
import { causalForestChannels } from './causal-forest.ts'
import { placeboInSpaceChannels } from './designs.ts'
import { doubleMachineLearningChannels } from './estimation.ts'
import * as C from './index.ts'
import { policyTreeChannels } from './policy-tree.ts'

const i = arange(60)
const x = stack([sin(i), cos(mul(i, 2))], 1)
const treatment = where(greater(sin(mul(i, 5)), 0), 1, 0)
const outcome = add(sin(i), mul(treatment, add(cos(mul(i, 2)), 1)))
const data = { x, treatment, outcome }
const t = arange(8)
const donors = stack(
  [1, 2, 3, 4, 5].map((k) => add(sin(mul(t, k)), k)),
  1,
)
const panel = { treated: toFlat(add(mul(t, 0.5), 2)), donors: toFlat(donors), donorCount: 5, start: 5 }
const moments = toFlat(x)

describeAlgorithmChannels([
  algorithmRow(() => C.entropyBalancingAlgorithm(moments, 2, [0.1, 0.1]), entropyBalancingChannels, 40),
  algorithmRow(() => C.causalForestAlgorithm(data, { trees: 4 }), causalForestChannels, 4),
  algorithmRow(() => C.placeboInSpaceAlgorithm(panel), placeboInSpaceChannels, 5),
  algorithmRow(() => C.doubleMachineLearningAlgorithm(data, { folds: 3 }), doubleMachineLearningChannels, 3),
  algorithmRow(() => C.policyTreeAlgorithm(x, stack([outcome, mul(outcome, 0.5)], 1)), policyTreeChannels, 3),
])

const queries = [
  [0.2, 0.1],
  [-0.4, 0.9],
  [0.7, -0.3],
]

describeChannels([
  {
    name: 'causalPolicyTree',
    make: () => C.causalPolicyTree(),
    data: data as never,
    queries,
    answers: { predicted: 'predict', advantage: 'advantage' },
  },
])
