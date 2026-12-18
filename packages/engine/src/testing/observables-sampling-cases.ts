/**
 * The table of the observability test of sampling: one row per indexed algorithm (the domain has no estimators) and one
 * for each function that runs one of them in a single call. Each is a one or two dimensional Gaussian, a few particles or
 * live points and a few dozen steps. Not part of the public API: `lib/sampling/observables.test.ts` reads it, with the
 * exemptions beside it.
 */

import { normal } from '../lib/dists/index.ts'
import { key } from '../lib/random/index.ts'
import * as sampling from '../lib/sampling/index.ts'
import {
  bayesianCase,
  type Contract,
  contractCase,
  failureFixture,
  type ObservableCase,
  pathCase,
  simulationCase,
  solverCase,
} from '../lib/trace/index.ts'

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

// The part of a shared contract one algorithm writes: the session refuses any other path and the test wants each of these.
function pick<S, K extends string, P extends K>(contract: Contract<S, K>, ...paths: readonly P[]): Contract<S, P> {
  return Object.fromEntries(paths.map((p) => [p, contract[p]])) as unknown as Contract<S, P>
}

const gaussian = numericTarget((x) => -0.5 * (x[0] ?? 0) ** 2, 1, { grad: (x) => [-(x[0] ?? 0)] })
const narrow = numericTarget((x) => (-0.5 * (x[0] ?? 0) ** 2) / 0.01, 1, { grad: (x) => [-(x[0] ?? 0) / 0.01] })
const plane = numericTarget((x) => -0.5 * ((x[0] ?? 0) ** 2 + (x[1] ?? 0) ** 2), 2, {
  grad: (x) => [-(x[0] ?? 0), -(x[1] ?? 0)],
})
const prior = proposalFromDistribution(normal(0, 3))
const wide = proposalFromDistribution(normal(0, 2))
const likelihood = (x: Float64Array): number => -0.5 * (1 - (x[0] ?? 0)) ** 2
const impossible = (): number => Number.NEGATIVE_INFINITY
const infinite = (): number => Number.POSITIVE_INFINITY
const stiff = numericTarget((x) => -0.5e300 * ((x[0] ?? 0) ** 2 + (x[1] ?? 0) ** 2), 2, {
  grad: (x) => [-1e300 * (x[0] ?? 0), -1e300 * (x[1] ?? 0)],
})
const steep = numericTarget(() => 0, 1, { grad: (x) => [1e308 * (x[0] ?? 0)] })
const bell = (x: number): number => Math.exp(-0.5 * x * x)

const proposals = ['reject/proposal', 'reject/accepted', 'reject/count', 'reject/rate', 'reject/log-ratio'] as const
const rejectionPaths = pick(rejectionContract, ...proposals, 'reject/threshold', 'reject/violations')
const adaptivePaths = pick(
  rejectionContract,
  ...proposals,
  'reject/threshold',
  'reject/envelope',
  'reject/squeezed',
  'reject/evaluations',
)
const ratioPaths = pick(rejectionContract, ...proposals, 'reject/point')

const oneSchema =
  'one schema serves every kernel: divergences, tree depth, step counts, energy and step size are the statistics of the row samplerAlgorithm:nuts'
const ladder = 'it ends at the last temperature of its ladder: a position, neither a change nor a stationarity measure'

export const cases: readonly ObservableCase[] = [
  simulationCase('samplerAlgorithm', () => samplerAlgorithm(randomWalkMetropolis(gaussian, { scale: 1 }), [0]), {
    randomSteps: true,
    steps: 20,
    skip: { 'R1.never-emitted': oneSchema },
    // Langevin dynamics has no accept or reject step: a step far too long for the gradient leaves the finite numbers.
    failure: failureFixture(() =>
      samplerAlgorithm(
        sgldKernel((_, x) => [-1e100 * (x[0] ?? 0)], 1, { stepSize: 10 }),
        [1],
      ),
    ),
  }),
  simulationCase('samplerAlgorithm:nuts', () => samplerAlgorithm(nutsKernel(gaussian, { stepSize: 0.5 }), [0.3]), {
    randomSteps: true,
    steps: 20,
  }),

  contractCase(
    'simulation',
    'rejectionAlgorithm',
    () => rejectionAlgorithm(gaussian, wide, { key: key(0), n: 5, logEnvelope: 1.6 }),
    rejectionPaths,
    { steps: 40 },
  ),
  contractCase(
    'simulation',
    'adaptiveRejectionAlgorithm',
    () => adaptiveRejectionAlgorithm(gaussian, { key: key(0), n: 10 }),
    adaptivePaths,
    { steps: 40 },
  ),
  contractCase(
    'simulation',
    'ratioOfUniformsAlgorithm',
    () => ratioOfUniformsAlgorithm(bell, { key: key(0), n: 10 }),
    ratioPaths,
    { steps: 60 },
  ),

  contractCase(
    'bayesian',
    'aisAlgorithm',
    () => aisAlgorithm(prior, likelihood, { key: key(0), numParticles: 10, temperatures: [0, 0.25, 0.5, 1] }),
    aisContract,
    {
      skip: { 'R3.stop': ladder },
      failure: failureFixture(() => aisAlgorithm(prior, impossible, { key: key(0), numParticles: 10 })),
    },
  ),
  bayesianCase('smcAlgorithm', () => smcAlgorithm(prior, likelihood, { numParticles: 50, mcmcSteps: 2 }), {
    randomSteps: true,
    skip: { 'R3.stop': ladder },
    failure: failureFixture(() => smcAlgorithm(prior, impossible, { numParticles: 20, mcmcSteps: 1 })),
  }),
  contractCase(
    'bayesian',
    'nestedAlgorithm',
    () => nestedAlgorithm(prior, likelihood, { numLive: 20, innerSteps: 2 }),
    nestedContract,
    {
      randomSteps: true,
      steps: 200,
      skip: {
        'R3.stop':
          'it stops when the live points could add less than the tolerance to log Z: a bound on what is left, neither a change nor a stationarity measure',
      },
      failure: failureFixture(() => nestedAlgorithm(prior, infinite, { numLive: 10, innerSteps: 1 })),
    },
  ),

  simulationCase(
    'randomWalkAdaptationAlgorithm',
    () => randomWalkAdaptationAlgorithm(plane, Float64Array.of(1, 1), { numWarmup: 30 }),
    { randomSteps: true },
  ),
  simulationCase(
    'windowAdaptationAlgorithm',
    () =>
      windowAdaptationAlgorithm(1, (p) => hmcKernel(gaussian, { ...p, numIntegrationSteps: 5 }), Float64Array.of(1), {
        numWarmup: 150,
      }),
    {
      randomSteps: true,
      steps: 150,
      skip: {
        'R1.never-emitted':
          'the tree depth is a statistic of NUTS: it is emitted by the row windowAdaptationAlgorithm:nuts',
      },
    },
  ),
  simulationCase(
    'windowAdaptationAlgorithm:nuts',
    () => windowAdaptationAlgorithm(1, (p) => nutsKernel(gaussian, p), Float64Array.of(1), { numWarmup: 150 }),
    { randomSteps: true, steps: 150 },
  ),
  simulationCase(
    'mclmcAdaptationAlgorithm',
    () => mclmcAdaptationAlgorithm(plane, Float64Array.of(0.5, -0.5), { numWarmup: 30 }),
    {
      randomSteps: true,
      failure: failureFixture(() => mclmcAdaptationAlgorithm(stiff, Float64Array.of(1, 1), { numWarmup: 20 })),
    },
  ),
  simulationCase(
    'cheesAdaptationAlgorithm',
    () => cheesAdaptationAlgorithm(gaussian, Float64Array.of(-1, -0.5, 0.5, 1), { numChains: 4, numWarmup: 30 }),
    { randomSteps: true },
  ),
  contractCase(
    'solver',
    'findReasonableStepSizeAlgorithm',
    () => {
      const kernelFor = (stepSize: number) => hmcKernel(narrow, { stepSize, numIntegrationSteps: 1 })
      return findReasonableStepSizeAlgorithm(kernelFor, kernelFor(1).init([0.1]), { key: key(0) })
    },
    pick(adaptContract, 'adapt/stepSize', 'adapt/accept', 'adapt/direction'),
    { skip: { R3: 'it doubles or halves a step size until the direction flips: no objective and no value it tests' } },
  ),

  solverCase('svgdAlgorithm', () => svgdAlgorithm(gaussian, [[-2], [0.5], [2]]), {
    skip: { 'R3.objective': 'it descends the KL divergence of the particles to the target, which it never evaluates' },
    failure: failureFixture(() => svgdAlgorithm(steep, [[-1], [2]], { stepSize: 10 })),
  }),
  simulationCase('varianceReductionAlgorithm', () => varianceReductionAlgorithm({ batches: 5, truth: Math.E - 1 }), {
    randomSteps: true,
    failure: failureFixture(() => varianceReductionAlgorithm({ fn: () => Number.NaN, batches: 5 })),
  }),

  pathCase(
    'sampleChain',
    (tracer, policy) =>
      sampling.sampleChain(randomWalkMetropolis(gaussian, { scale: 1 }), [0], {
        key: key(0),
        numDraws: 5,
        tracer,
        policy,
      }),
    { skip: { 'R1.never-emitted': oneSchema } },
  ),
  pathCase('sampleChains', (tracer, policy) =>
    sampling.sampleChains(randomWalkMetropolis(gaussian, { scale: 1 }), {
      key: key(0),
      numChains: 2,
      numDraws: 5,
      tracer,
      policy,
    }),
  ),
  pathCase('rejectionSample', (tracer, policy) =>
    sampling.rejectionSample(gaussian, wide, { key: key(0), n: 3, logEnvelope: 1.6, tracer, policy }),
  ),
  pathCase('adaptiveRejectionSample', (tracer, policy) =>
    sampling.adaptiveRejectionSample(gaussian, { key: key(0), n: 3, tracer, policy }),
  ),
  pathCase('ratioOfUniforms', (tracer, policy) =>
    sampling.ratioOfUniforms(bell, { key: key(0), n: 3, tracer, policy }),
  ),
  pathCase('annealedImportanceSampling', (tracer, policy) =>
    sampling.annealedImportanceSampling(prior, likelihood, {
      key: key(0),
      numParticles: 5,
      temperatures: [0, 0.5, 1],
      tracer,
      policy,
    }),
  ),
  pathCase('smcSampler', (tracer, policy) =>
    sampling.smcSampler(prior, likelihood, { numParticles: 20, mcmcSteps: 1, key: key(0), tracer, policy }),
  ),
  pathCase('nestedSampler', (tracer, policy) =>
    sampling.nestedSampler(prior, likelihood, { numLive: 10, innerSteps: 1, key: key(0), tracer, policy }),
  ),
  pathCase('svgd', (tracer, policy) => sampling.svgd(gaussian, [[-1], [1]], { maxIter: 5, tracer, policy })),
  pathCase('findReasonableStepSize', (tracer, policy) => {
    const kernelFor = (stepSize: number) => hmcKernel(narrow, { stepSize, numIntegrationSteps: 1 })
    return sampling.findReasonableStepSize(kernelFor, kernelFor(1).init([0.1]), { key: key(0), tracer, policy })
  }),
]

export const notCovered: Readonly<Record<string, string>> = {}
