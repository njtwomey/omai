/**
 * The table of the observability test of stochastic: one row per indexed algorithm, one for each exported algorithm
 * without a tag, and one for each function that runs one of them in a single call. The processes are run over a few
 * steps with small rates, the samplers and trainers on one-dimensional data; the failures are intensities, models and
 * data that are not numbers. Not part of the public API: `lib/stochastic/observables.test.ts` reads it, with the
 * exemptions beside it.
 */

import { exponential, gamma, normal } from '../lib/dists/index.ts'
import { cycleGraph } from '../lib/graph/index.ts'
import { adam } from '../lib/optim/index.ts'
import { key } from '../lib/random/index.ts'
import * as stochastic from '../lib/stochastic/index.ts'
import { add, full, mul, zeros } from '../lib/tensor/index.ts'
import {
  failureFixture,
  type ObservableCase,
  pathCase,
  simulationCase,
  solverCase,
  trainerCase,
} from '../lib/trace/index.ts'

const nan = Number.NaN
const times = [0, 0.5, 1, 1.5, 2]
const rates = { birth: (n: number) => 0.5 * n, death: (n: number) => n }
const flip = [
  [-1, 1],
  [1, -1],
]
const chain = [
  [0.5, 0.5],
  [0.3, 0.7],
]
const drift = { name: 'drift', times, x0: [0], step: (x: Parameters<typeof add>[0], c: { dt: number }) => add(x, c.dt) }
const lostPath = { ...drift, step: (x: Parameters<typeof add>[0]) => add(x, nan) }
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
const lostModel = (x: { shape: readonly number[] }) => full(x.shape, nan)
const image = { schedule, shape: [2, 1], steps: 4 }
const predict = () => [
  [0, 1],
  [0, 1],
  [0, 1],
]
const lostPredict = () => [
  [nan, nan],
  [nan, nan],
  [nan, nan],
]
const unmask = { length: 3, steps: 3, schedule: 'linear', predict } as const
const rows = [[0], [1], [2], [3]]
const lostRows = [[nan], [nan], [nan], [nan]]
const scores = () => stochastic.scoreNetwork({ dim: 1, hidden: [4], key: key(0) })
const denoiser = (parameterisation?: 'consistency') =>
  stochastic.denoiserNetwork({
    dim: 1,
    hidden: [4],
    key: key(0),
    ...(parameterisation === undefined ? {} : { parameterisation }),
  })
const optimizer = () => adam({ learningRate: 0.01 })
const diffusion = (data: number[][]) =>
  stochastic.diffusionTrainer({ schedule, data, network: scores(), optimizer: optimizer(), steps: 3, batchSize: 4 })
const flow = (data: number[][]) =>
  stochastic.flowMatchingTrainer({ data, network: scores(), optimizer: optimizer(), steps: 3, batchSize: 4 })
const consistency = (data: number[][]) =>
  stochastic.consistencyTrainer({
    network: denoiser('consistency'),
    data,
    optimizer: optimizer(),
    steps: 3,
    levels: [0.1, 1, 10],
    batchSize: 4,
  })
const teacher = (x: Parameters<typeof mul>[0]) => mul(x, 0)
const progressive = (data: number[][]) =>
  stochastic.progressiveDistillation({
    teacher,
    network: denoiser(),
    data,
    grid: [4, 3, 2, 1, 0],
    rounds: 2,
    steps: 2,
    batchSize: 4,
    optimizer: optimizer(),
  })
const sde = {
  drift: (_t: number, y: Parameters<typeof mul>[0]) => mul(y, -1),
  diffusion: (_t: number, y: Parameters<typeof mul>[0]) => mul(y, 0.1),
}
const jumps = { name: 'jumps', sde, rate: 2, jumpSize: normal(1, 0.1) }

const algorithms: ObservableCase[] = [
  solverCase(
    'scoreDistillationAlgorithm',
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
    {
      randomSteps: true,
      steps: 6,
      skip: {
        'R3.objective':
          'the update is not the gradient of any objective: the Jacobian of the model is left out on purpose, so there is no value that falls',
      },
      failure: failureFixture(() =>
        stochastic.scoreDistillationAlgorithm(
          lostModel,
          schedule,
          [
            [0, 0],
            [1, 1],
          ],
          { steps: 3 },
        ),
      ),
    },
  ),
  simulationCase('pathAlgorithm', () => stochastic.pathAlgorithm(drift), {
    failure: failureFixture(() => stochastic.pathAlgorithm(lostPath)),
  }),
  simulationCase('birthDeathAlgorithm', () => stochastic.birthDeathAlgorithm(rates, 5, 1), {
    randomSteps: true,
    steps: 100,
    failure: failureFixture(() => stochastic.birthDeathAlgorithm({ birth: () => nan, death: () => nan }, 5, 1)),
  }),
  simulationCase('ctmcAlgorithm', () => stochastic.ctmcAlgorithm(flip, 0, 3), { randomSteps: true, steps: 100 }),
  simulationCase('galtonWatsonAlgorithm', () => stochastic.galtonWatsonAlgorithm([0.25, 0.25, 0.5], { paths: 3 }), {
    randomSteps: true,
  }),
  simulationCase('gamblersRuinAlgorithm', () => stochastic.gamblersRuinAlgorithm(2, 4, 0.5, 10), {
    randomSteps: true,
    steps: 100,
  }),
  simulationCase('selfAvoidingWalkAlgorithm', () => stochastic.selfAvoidingWalkAlgorithm(2, 10), {
    randomSteps: true,
    steps: 8,
  }),
  simulationCase('chineseRestaurantAlgorithm', () => stochastic.chineseRestaurantAlgorithm(1), { randomSteps: true }),
  simulationCase('polyaUrnAlgorithm', () => stochastic.polyaUrnAlgorithm(1, normal(0, 1)), { randomSteps: true }),
  simulationCase('indianBuffetAlgorithm', () => stochastic.indianBuffetAlgorithm(2), { randomSteps: true }),
  simulationCase('queueAlgorithm', () => stochastic.queueAlgorithm(queue), { randomSteps: true }),
  simulationCase('poissonProcessAlgorithm', () => stochastic.poissonProcessAlgorithm(3, 2), {
    randomSteps: true,
    steps: 100,
  }),
  simulationCase('thinningAlgorithm', () => stochastic.thinningAlgorithm(() => 1, 3, 2), {
    randomSteps: true,
    steps: 100,
    failure: failureFixture(() => stochastic.thinningAlgorithm(() => nan, 3, 2)),
  }),
  simulationCase('renewalProcessAlgorithm', () => stochastic.renewalProcessAlgorithm(gamma(2, 2), 5), {
    randomSteps: true,
    steps: 100,
  }),
  simulationCase('hawkesProcessAlgorithm', () => stochastic.hawkesProcessAlgorithm(hawkes, 5), {
    randomSteps: true,
    steps: 200,
  }),
  simulationCase(
    'coxProcessAlgorithm',
    () => stochastic.coxProcessAlgorithm(key(0), () => ({ intensity: () => 2, max: 2 }), 4).algorithm,
    { randomSteps: true, steps: 100 },
  ),
  simulationCase('pointProcess', () => stochastic.pointProcess({ kind: 'hawkes' }, 10), {
    randomSteps: true,
    steps: 500,
  }),
  solverCase('hawkesEmAlgorithm', () => stochastic.hawkesEmAlgorithm(events, 7, start)),
  simulationCase('dppAlgorithm', () => stochastic.dppAlgorithm(kernel)),
  simulationCase('diffusionSampler', () => stochastic.diffusionSampler({ ...image, model: still }), {
    startOnly: true,
    failure: failureFixture(() => stochastic.diffusionSampler({ ...image, model: lostModel })),
  }),
  simulationCase('ddpmSampler', () => stochastic.ddpmSampler({ ...image, model: still }), {
    randomSteps: true,
    failure: failureFixture(() => stochastic.ddpmSampler({ ...image, model: lostModel })),
  }),
  simulationCase('ddimSampler', () => stochastic.ddimSampler({ ...image, model: still }), {
    startOnly: true,
    failure: failureFixture(() => stochastic.ddimSampler({ ...image, model: lostModel })),
  }),
  simulationCase('unmaskSampler', () => stochastic.unmaskSampler(unmask), {
    startOnly: true,
    failure: failureFixture(() => stochastic.unmaskSampler({ ...unmask, predict: lostPredict })),
  }),
  trainerCase('diffusionTrainer', () => diffusion(rows), {
    randomSteps: true,
    failure: failureFixture(() => diffusion(lostRows)),
  }),
  trainerCase('flowMatchingTrainer', () => flow(rows), {
    randomSteps: true,
    failure: failureFixture(() => flow(lostRows)),
  }),
  trainerCase('consistencyTrainer', () => consistency(rows), {
    randomSteps: true,
    failure: failureFixture(() => consistency(lostRows)),
  }),
  trainerCase('progressiveDistillation', () => progressive(rows), {
    randomSteps: true,
    failure: failureFixture(() => progressive(lostRows)),
  }),
]

const calls: ObservableCase[] = [
  pathCase('simulatePaths', (tracer, policy) => stochastic.simulatePaths(key(0), drift, { tracer, policy })),
  pathCase('sdeint', (tracer, policy) => stochastic.sdeint(key(0), sde, [1, 2], times, { tracer, policy })),
  pathCase('brownianMotion', (tracer, policy) => stochastic.brownianMotion(key(0), times, { tracer, policy })),
  pathCase('brownianBridge', (tracer, policy) => stochastic.brownianBridge(key(0), times, { tracer, policy })),
  pathCase('simulateDiffusion', (tracer, policy) =>
    stochastic.simulateDiffusion(key(0), stochastic.ornsteinUhlenbeck({ theta: 2, mu: 1, sigma: 0.5 }), 0, times, {
      tracer,
      policy,
    }),
  ),
  pathCase('simulateJumpDiffusion', (tracer, policy) =>
    stochastic.simulateJumpDiffusion(key(0), jumps, 0, times, { tracer, policy }),
  ),
  pathCase('compoundPoisson', (tracer, policy) =>
    stochastic.compoundPoisson(key(0), times, { rate: 3, jumps: normal(0, 1), tracer, policy }),
  ),
  pathCase('stableProcess', (tracer, policy) =>
    stochastic.stableProcess(key(0), times, { alpha: 1.7, tracer, policy }),
  ),
  pathCase('varianceGammaProcess', (tracer, policy) =>
    stochastic.varianceGammaProcess(key(0), times, { theta: -0.1, sigma: 0.2, nu: 0.3, tracer, policy }),
  ),
  pathCase('gammaSubordinator', (tracer, policy) =>
    stochastic.gammaSubordinator(key(0), times, { rate: 2, tracer, policy }),
  ),
  pathCase('simulateChain', (tracer, policy) => stochastic.simulateChain(key(0), chain, 0, 5, { tracer, policy })),
  pathCase('simpleRandomWalk', (tracer, policy) => stochastic.simpleRandomWalk(key(0), 5, { tracer, policy })),
  pathCase('latticeWalk', (tracer, policy) => stochastic.latticeWalk(key(0), 5, { tracer, policy })),
  pathCase('graphRandomWalk', (tracer, policy) =>
    stochastic.graphRandomWalk(key(0), cycleGraph(5), 0, 5, { tracer, policy }),
  ),
  pathCase('levyFlight', (tracer, policy) => stochastic.levyFlight(key(0), 5, { alpha: 1.2, tracer, policy })),
  pathCase('selfAvoidingWalks', (tracer, policy) =>
    stochastic.selfAvoidingWalks(key(0), 5, { walks: 3, tracer, policy }),
  ),
  pathCase('simulateGamblersRuin', (tracer, policy) =>
    stochastic.simulateGamblersRuin(key(0), 2, 4, 0.5, { gamblers: 5, tracer, policy }),
  ),
  pathCase('galtonWatson', (tracer, policy) =>
    stochastic.galtonWatson(key(0), [0.25, 0.25, 0.5], 5, { tracer, policy }),
  ),
  pathCase('simulateBirthDeath', (tracer, policy) =>
    stochastic.simulateBirthDeath(key(0), rates, 5, 1, { tracer, policy }),
  ),
  pathCase('simulateCtmc', (tracer, policy) => stochastic.simulateCtmc(key(0), flip, 0, 3, { tracer, policy })),
  pathCase('ctmcPaths', (tracer, policy) => stochastic.ctmcPaths(key(0), flip, 0, times, { tracer, policy })),
  pathCase('chineseRestaurant', (tracer, policy) => stochastic.chineseRestaurant(key(0), 1, 10, { tracer, policy })),
  pathCase('polyaUrn', (tracer, policy) => stochastic.polyaUrn(key(0), 1, normal(0, 1), 10, { tracer, policy })),
  pathCase('indianBuffet', (tracer, policy) => stochastic.indianBuffet(key(0), 2, 10, { tracer, policy })),
  pathCase('simulateQueue', (tracer, policy) => stochastic.simulateQueue(key(0), queue, 10, { tracer, policy })),
  pathCase('poissonProcess', (tracer, policy) => stochastic.poissonProcess(key(0), 3, 2, { tracer, policy })),
  pathCase('inhomogeneousPoisson', (tracer, policy) =>
    stochastic.inhomogeneousPoisson(key(0), () => 1, 3, 2, { tracer, policy }),
  ),
  pathCase('renewalProcess', (tracer, policy) => stochastic.renewalProcess(key(0), gamma(2, 2), 5, { tracer, policy })),
  pathCase('hawkesProcess', (tracer, policy) => stochastic.hawkesProcess(key(0), hawkes, 5, { tracer, policy })),
  pathCase('coxProcess', (tracer, policy) =>
    stochastic.coxProcess(key(0), () => ({ intensity: () => 2, max: 2 }), 4, { tracer, policy }),
  ),
  pathCase('markedPoissonProcess', (tracer, policy) =>
    stochastic.markedPoissonProcess(key(0), 3, 2, exponential(1), { tracer, policy }),
  ),
  pathCase('fitHawkes', (tracer, policy) => stochastic.fitHawkes(events, 7, { tracer, policy })),
  pathCase('sampleDpp', (tracer, policy) => stochastic.sampleDpp(key(0), kernel, { tracer, policy })),
  pathCase('sampleKDpp', (tracer, policy) => stochastic.sampleKDpp(key(0), kernel, 2, { tracer, policy })),
  pathCase('sampleDiffusion', (tracer, policy) =>
    stochastic.sampleDiffusion({ ...image, model: still, tracer, policy }),
  ),
  pathCase('trainFlowMatching', (tracer, policy) =>
    stochastic.trainFlowMatching(scores(), rows, { steps: 3, batch: 4, tracer, policy }),
  ),
  pathCase('distilProgressive', (tracer, policy) =>
    stochastic.distilProgressive(teacher, denoiser(), {
      data: rows,
      grid: [2, 1, 0],
      rounds: 1,
      steps: 2,
      batch: 4,
      tracer,
      policy,
    }),
  ),
]

/** One case per indexed algorithm of stochastic, and one per function that runs one in a single call. */
export const cases: readonly ObservableCase[] = [...algorithms, ...calls]

/** Indexed entries of stochastic without a case, each with the reason. */
export const notCovered: Readonly<Record<string, string>> = {}
