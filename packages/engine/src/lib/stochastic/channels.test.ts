import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { gamma, normal } from '../dists/index.ts'
import { adam } from '../optim/index.ts'
import { key } from '../random/index.ts'
import { add, mul, zeros } from '../tensor/index.ts'
import { birthDeathChannels, galtonWatsonChannels } from './branching.ts'
import { ctmcChannels } from './ctmc.ts'
import { unmaskSamplerChannels } from './diffusion-masked.ts'
import { samplerChannels } from './diffusion-samplers.ts'
import { diffusionTrainerChannels } from './diffusion-training.ts'
import { dppChannels } from './dpp.ts'
import { consistencyTrainerChannels, progressiveDistillationChannels } from './few-step-training.ts'
import { flowMatchingTrainerChannels } from './flow-matching.ts'
import * as stochastic from './index.ts'
import { pathChannels } from './paths.ts'
import { pointProcessChannels } from './point-process-options.ts'
import { eventChannels, hawkesEmChannels, renewalProcessChannels } from './point-processes.ts'
import { queueChannels } from './queues.ts'
import { chineseRestaurantChannels, indianBuffetChannels, polyaUrnChannels } from './random-measures.ts'
import { gamblersRuinChannels, selfAvoidingWalkChannels } from './random-walks.ts'
import { scoreDistillationChannels } from './score-distillation.ts'

const times = [0, 0.5, 1, 1.5, 2]
const rates = { birth: (n: number) => 0.5 * n, death: (n: number) => n }
const flip = [
  [-1, 1],
  [1, -1],
]
const drift = { name: 'drift', times, x0: [0], step: (x: Parameters<typeof add>[0], c: { dt: number }) => add(x, c.dt) }
const queue = { interarrival: 1, service: 0.8, servers: 2 }
const events = [1, 2, 2.5, 4, 4.2, 6]
const start = { mu: 1, alpha: 0.5, beta: 1 }
const hawkes = { mu: 1, alpha: 0.5, beta: 1 }
const kernel = [
  [2, 0.5, 0],
  [0.5, 1, 0.2],
  [0, 0.2, 1],
]
const schedule = stochastic.linearSchedule()
const still = (x: { shape: readonly number[] }) => zeros(x.shape)
const image = { schedule, shape: [2, 1], steps: 4 }
const predict = () => [
  [0, 1],
  [0, 1],
  [0, 1],
]
const unmask = { length: 3, steps: 3, schedule: 'linear', predict } as const

describeAlgorithmChannels([
  algorithmRow(
    () =>
      stochastic.scoreDistillationAlgorithm(
        still,
        schedule,
        [
          [0, 0],
          [1, 1],
        ],
        { steps: 5, reference: [[0, 0]] },
      ),
    scoreDistillationChannels,
    10,
  ),
  algorithmRow(() => stochastic.galtonWatsonAlgorithm([0.25, 0.25, 0.5], { paths: 3 }), galtonWatsonChannels, 30),
  algorithmRow(() => stochastic.birthDeathAlgorithm(rates, 5, 1), birthDeathChannels, 60),
  algorithmRow(() => stochastic.ctmcAlgorithm(flip, 0, 3), ctmcChannels, 60),
  algorithmRow(() => stochastic.unmaskSampler(unmask), unmaskSamplerChannels, 30),
  algorithmRow(() => stochastic.diffusionSampler({ ...image, model: still }), samplerChannels, 30),
  algorithmRow(() => stochastic.ddpmSampler({ ...image, model: still }), samplerChannels, 30),
  algorithmRow(() => stochastic.ddimSampler({ ...image, model: still }), samplerChannels, 30),
  algorithmRow(
    () =>
      stochastic.diffusionTrainer({
        schedule: stochastic.linearSchedule(),
        data: [[0], [1], [2], [3]],
        network: stochastic.scoreNetwork({ dim: 1, hidden: [4], key: key(1) }),
        optimizer: adam({ learningRate: 0.01 }),
        steps: 3,
        batchSize: 4,
      }),
    diffusionTrainerChannels,
    5,
    [
      () =>
        stochastic.diffusionTrainer({
          schedule: stochastic.linearSchedule(),
          data: [[0], [1], [2], [3]],
          network: stochastic.scoreNetwork({ dim: 1, hidden: [4], key: key(1) }),
          optimizer: adam({ learningRate: 0.01 }),
          steps: 3,
          batchSize: 4,
          noiseBins: 2,
        }),
    ],
  ),
  algorithmRow(() => stochastic.dppAlgorithm(key(0), kernel), dppChannels, 30),
  algorithmRow(
    () =>
      stochastic.consistencyTrainer({
        network: stochastic.denoiserNetwork({ dim: 1, hidden: [4], parameterisation: 'consistency', key: key(3) }),
        data: [[0], [1], [2], [3]],
        optimizer: adam({ learningRate: 0.01 }),
        steps: 3,
        levels: [0.1, 1, 10],
        batchSize: 4,
      }),
    consistencyTrainerChannels,
    5,
  ),
  algorithmRow(
    () =>
      stochastic.progressiveDistillation({
        teacher: (x) => mul(x, 0),
        network: stochastic.denoiserNetwork({ dim: 1, hidden: [4], key: key(4) }),
        data: [[0], [1], [2], [3]],
        grid: [4, 3, 2, 1, 0],
        rounds: 2,
        steps: 2,
        batchSize: 4,
        optimizer: adam({ learningRate: 0.01 }),
      }),
    progressiveDistillationChannels,
    10,
  ),
  algorithmRow(
    () =>
      stochastic.flowMatchingTrainer({
        data: [[0], [1], [2], [3]],
        network: stochastic.scoreNetwork({ dim: 1, hidden: [4], key: key(2) }),
        optimizer: adam({ learningRate: 0.01 }),
        steps: 3,
        batchSize: 4,
      }),
    flowMatchingTrainerChannels,
    5,
  ),
  algorithmRow(() => stochastic.pathAlgorithm(drift), pathChannels, 30),
  algorithmRow(() => stochastic.pointProcess({ kind: 'hawkes' }, 10), pointProcessChannels, 60),
  algorithmRow(() => stochastic.poissonProcessAlgorithm(3, 2), eventChannels, 60),
  algorithmRow(() => stochastic.thinningAlgorithm(() => 1, 3, 2), eventChannels, 60),
  algorithmRow(() => stochastic.hawkesProcessAlgorithm(hawkes, 5), eventChannels, 60),
  algorithmRow(() => stochastic.renewalProcessAlgorithm(gamma(2, 2), 5), renewalProcessChannels, 60),
  algorithmRow(() => stochastic.hawkesEmAlgorithm(events, 7, start), hawkesEmChannels, 30),
  algorithmRow(() => stochastic.queueAlgorithm(queue), queueChannels, 30),
  algorithmRow(() => stochastic.chineseRestaurantAlgorithm(1), chineseRestaurantChannels, 30),
  algorithmRow(() => stochastic.polyaUrnAlgorithm(1, normal(0, 1)), polyaUrnChannels, 30),
  algorithmRow(() => stochastic.indianBuffetAlgorithm(2), indianBuffetChannels, 30),
  algorithmRow(() => stochastic.selfAvoidingWalkAlgorithm(2, 10), selfAvoidingWalkChannels, 8),
  algorithmRow(() => stochastic.gamblersRuinAlgorithm(2, 4, 0.5, 10), gamblersRuinChannels, 60),
])
