import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { normal } from '../dists/index.ts'
import { key } from '../random/index.ts'
import { samplerChannels } from './chains.ts'
import { findReasonableStepSizeChannels, windowAdaptationChannels } from './hamiltonian/adaptation.ts'
import { cheesAdaptationChannels } from './hamiltonian/chees.ts'
import * as sampling from './index.ts'
import { svgdChannels } from './langevin.ts'
import { mclmcAdaptationChannels } from './mclmc.ts'
import { randomWalkAdaptationChannels } from './metropolis.ts'
import { nestedChannels } from './nested.ts'
import { adaptiveRejectionChannels, ratioOfUniformsChannels, rejectionChannels } from './rejection.ts'
import { rejectionSamplerChannels } from './rejection-options.ts'
import { aisChannels, smcChannels } from './smc.ts'
import { varianceReductionChannels } from './variance-reduction.ts'

const {
  adaptContract,
  adaptiveRejectionAlgorithm,
  aisAlgorithm,
  aisContract,
  cheesAdaptationAlgorithm,
  findReasonableStepSizeAlgorithm,
  hmcKernel,
  mclmcAdaptationAlgorithm,
  nestedAlgorithm,
  nestedContract,
  numericTarget,
  nutsKernel,
  proposalFromDistribution,
  randomWalkAdaptationAlgorithm,
  randomWalkMetropolis,
  ratioOfUniformsAlgorithm,
  rejectionAlgorithm,
  rejectionContract,
  samplerAlgorithm,
  sgldKernel,
  smcAlgorithm,
  svgdAlgorithm,
  varianceReductionAlgorithm,
  windowAdaptationAlgorithm,
} = sampling
const gaussian = numericTarget((x) => -0.5 * (x[0] ?? 0) ** 2, 1, { grad: (x) => [-(x[0] ?? 0)] })
const narrow = numericTarget((x) => (-0.5 * (x[0] ?? 0) ** 2) / 0.01, 1, { grad: (x) => [-(x[0] ?? 0) / 0.01] })
const plane = numericTarget((x) => -0.5 * ((x[0] ?? 0) ** 2 + (x[1] ?? 0) ** 2), 2, {
  grad: (x) => [-(x[0] ?? 0), -(x[1] ?? 0)],
})
const prior = proposalFromDistribution(normal(0, 3))
const wide = proposalFromDistribution(normal(0, 2))
const likelihood = (x: Float64Array): number => -0.5 * (1 - (x[0] ?? 0)) ** 2
const bell = (x: number): number => Math.exp(-0.5 * x * x)
const exBell = sampling.numericTarget((x) => -0.5 * (x[0] ?? 0) ** 2, 1, { grad: (x) => [-(x[0] ?? 0)] })

describeAlgorithmChannels([
  algorithmRow(() => samplerAlgorithm(randomWalkMetropolis(gaussian, { scale: 1 }), [0]), samplerChannels, 20, [
    () => samplerAlgorithm(nutsKernel(gaussian, { stepSize: 0.5 }), [0.3]),
  ]),
  algorithmRow(() => svgdAlgorithm(gaussian, [[-2], [0.5], [2]]), svgdChannels, 30),
  algorithmRow(
    () => mclmcAdaptationAlgorithm(plane, Float64Array.of(0.5, -0.5), { numWarmup: 30 }),
    mclmcAdaptationChannels,
    30,
  ),
  algorithmRow(
    () => randomWalkAdaptationAlgorithm(plane, Float64Array.of(1, 1), { numWarmup: 30 }),
    randomWalkAdaptationChannels,
    30,
  ),
  algorithmRow(() => nestedAlgorithm(prior, likelihood, { numLive: 20, innerSteps: 2 }), nestedChannels, 60),
  algorithmRow(
    () => sampling.rejectionSampler({ kind: 'adaptive' }, { key: key(0), n: 5, target: exBell }),
    rejectionSamplerChannels,
    30,
  ),
  algorithmRow(
    () => rejectionAlgorithm(gaussian, wide, { key: key(0), n: 5, logEnvelope: 1.6 }),
    rejectionChannels,
    40,
  ),
  algorithmRow(() => adaptiveRejectionAlgorithm(gaussian, { key: key(0), n: 10 }), adaptiveRejectionChannels, 40),
  algorithmRow(() => ratioOfUniformsAlgorithm(bell, { key: key(0), n: 10 }), ratioOfUniformsChannels, 60),
  algorithmRow(() => smcAlgorithm(prior, likelihood, { numParticles: 50, mcmcSteps: 2 }), smcChannels, 30),
  algorithmRow(
    () => aisAlgorithm(prior, likelihood, { key: key(0), numParticles: 10, temperatures: [0, 0.25, 0.5, 1] }),
    aisChannels,
    30,
  ),
  algorithmRow(() => varianceReductionAlgorithm({ batches: 5, truth: Math.E - 1 }), varianceReductionChannels, 30),
  algorithmRow(
    () => {
      const kernelFor = (stepSize: number) => hmcKernel(narrow, { stepSize, numIntegrationSteps: 1 })
      return findReasonableStepSizeAlgorithm(kernelFor, kernelFor(1).init([0.1]), { key: key(0) })
    },
    findReasonableStepSizeChannels,
    30,
  ),
  algorithmRow(
    () =>
      sampling.windowAdaptationAlgorithm(
        1,
        (p) => sampling.hmcKernel(exBell, { ...p, numIntegrationSteps: 5 }),
        Float64Array.of(1),
        { numWarmup: 40 },
      ),
    windowAdaptationChannels,
    40,
    [
      () =>
        sampling.windowAdaptationAlgorithm(1, (p) => sampling.nutsKernel(exBell, p), Float64Array.of(1), {
          numWarmup: 40,
        }),
    ],
  ),
  algorithmRow(
    () => cheesAdaptationAlgorithm(gaussian, Float64Array.of(-1, -0.5, 0.5, 1), { numChains: 4, numWarmup: 30 }),
    cheesAdaptationChannels,
    30,
  ),
])
