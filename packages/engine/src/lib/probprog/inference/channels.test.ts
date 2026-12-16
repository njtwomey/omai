// The channels of the inference methods: each method lists the paths it declares, records nothing beyond its defaults
// until a channel is switched on, and gives every channel back with its type without changing the run.

import { describeMethodChannels, type MethodRow } from '../../../testing/method-channels.ts'
import { DISCRETE, MODELS } from '../../../testing/probprog.ts'
import { categorical, normal } from '../../dists/index.ts'
import { filtering } from '../../dynamics/index.ts'
import { key, normal as noise } from '../../random/index.ts'
import { mul, take, toFlat, type Value } from '../../tensor/index.ts'
import { ar1CoefficientFamily, ar1Observations } from '../models/ar1-parameters.ts'
import { markov, observe, param, plate, sample } from '../primitives.ts'
import { abcRejectionMethod, abcSmcMethod } from './abc-methods.ts'
import { cheesMethod } from './chees-method.ts'
import { emMethod } from './em-method.ts'
import { aiesMethod, ensembleSliceMethod } from './ensemble-methods.ts'
import {
  bridgeSamplingMethod,
  importanceEvidenceMethod,
  steppingStoneMethod,
  thermodynamicIntegrationMethod,
} from './evidence-methods.ts'
import { chainMethod, conjugateMethod, enumerationMethod, gaussianMethod } from './exact-methods.ts'
import { gibbsMethod } from './gibbs-method.ts'
import { blockKernels, hybridMethod } from './hybrid.ts'
import { importanceMethod } from './importance-method.ts'
import {
  barkerMethod,
  ellipticalSliceMethod,
  hmcMethod,
  malaMethod,
  mclmcMethod,
  rwmMethod,
  sghmcMethod,
  sgldMethod,
  sliceMethod,
} from './mcmc-methods.ts'
import { nestedMethod } from './nested-method.ts'
import { nutsMethod } from './nuts-method.ts'
import { particleGibbsMethod, pmmhMethod } from './pmcmc-methods.ts'
import { particleFilterMethod, temperedSmcMethod } from './smc-methods.ts'
import { stateSpaceFilterMethod } from './state-space-methods.ts'
import { temperingMethod } from './tempering-method.ts'

const model = MODELS['normalMean'] as never
const small = { numChains: 2, numWarmup: 40, numDraws: 10 }
/** Long enough for the slow windows of the warm-up. */
const windowed = { numChains: 2, numWarmup: 120, numDraws: 10 }

const kernels: readonly MethodRow[] = (
  [
    ['rwm', rwmMethod],
    ['mala', malaMethod],
    ['barker', barkerMethod],
    ['hmc', hmcMethod],
    ['slice', sliceMethod],
    ['elliptical slice', ellipticalSliceMethod],
    ['sgld', sgldMethod],
    ['sghmc', sghmcMethod],
  ] as const
).map(([name, make]) => ({ name, make: () => make(model), config: windowed }))

const walk = () =>
  markov(
    't',
    4,
    (t, x: Value | number) => {
      const z = sample(`x${t}`, normal(x, 1))
      observe(`y${t}`, normal(z, 1), t)
      return z
    },
    0,
  )
const mixture = () => {
  const mu = param('mu', [-1, 1])
  plate('n', 6, () => {
    const z = sample('z', categorical({ probs: [0.5, 0.5] }))
    observe('y', normal(take(mu, z), 0.5), [-2.1, -1.9, -2.2, 2.0, 1.8, 2.3])
  })
}
const two = () => {
  const a = sample('a', normal(0, 1))
  observe('y', normal(sample('b', normal(a, 1)), 1), 1)
}
const blocks = [
  { sites: ['a'], kernel: blockKernels.gibbs() },
  { sites: ['b'], kernel: blockKernels.nuts() },
]
const linear = { f: (x: Value) => mul(x, 0.9), h: (x: Value) => x, Q: [[0.09]], R: [[0.04]], x0: [0], P0: [[1]] }
const track = filtering.gaussianGuidedModel(linear, { observationMatrix: [[1]] })
const seen = toFlat(noise(key(3), [8]))

const weighted: readonly MethodRow[] = [
  { name: 'gibbs', make: () => gibbsMethod(model), config: { numDraws: 10, numWarmup: 5 } },
  { name: 'em', make: () => emMethod(mixture) },
  { name: 'hybrid', make: () => hybridMethod(two, { blocks }), config: { numChains: 2, numWarmup: 20, numDraws: 5 } },
  { name: 'importance', make: () => importanceMethod(model), config: { numSamples: 600, batchSize: 100 } },
  { name: 'tempered smc', make: () => temperedSmcMethod(model), config: { numParticles: 60 } },
  { name: 'particle filter', make: () => particleFilterMethod(walk as never), config: { numParticles: 40 } },
  { name: 'abc smc', make: () => abcSmcMethod(model), config: { numParticles: 40 }, steps: 4 },
  { name: 'nested', make: () => nestedMethod(model), config: { numLive: 30, innerSteps: 3 }, steps: 40 },
  { name: 'stepping stone', make: () => steppingStoneMethod(model), config: { numParticles: 80 } },
  {
    name: 'thermodynamic integration',
    make: () => thermodynamicIntegrationMethod(model),
    config: { numParticles: 80 },
  },
  { name: 'bridge sampling', make: () => bridgeSamplingMethod(model), config: { numDraws: 200 } },
  {
    name: 'importance evidence',
    make: () => importanceEvidenceMethod(model),
    config: { batchSize: 20, pilotBatches: 2, numBatches: 4 },
  },
  { name: 'state-space filter', make: () => stateSpaceFilterMethod(track, seen), config: { particles: 60 } },
  {
    name: 'pmmh',
    make: () => pmmhMethod(ar1CoefficientFamily, ar1Observations),
    config: { numIterations: 10, particles: 15 },
  },
  {
    name: 'particle gibbs',
    make: () => particleGibbsMethod(ar1CoefficientFamily, ar1Observations),
    config: { numIterations: 6, particles: 10 },
  },
]

/** The one-step methods: the evidence is the one thing they write. */
const oneStep: readonly MethodRow[] = [
  { name: 'conjugate', make: () => conjugateMethod(model) },
  { name: 'gaussian', make: () => gaussianMethod(model) },
  { name: 'enumeration', make: () => enumerationMethod(DISCRETE['hmm'] as never) },
  { name: 'chain', make: () => chainMethod(DISCRETE['hmm'] as never) },
  { name: 'abc rejection', make: () => abcRejectionMethod(model), config: { numSamples: 100 } },
]

describeMethodChannels([
  ...kernels,
  ...weighted,
  ...oneStep,
  { name: 'mclmc', make: () => mclmcMethod(MODELS['mvn'] as never), config: small },
  { name: 'aies', make: () => aiesMethod(model), config: { ...small, numWalkers: 6 } },
  { name: 'ensemble slice', make: () => ensembleSliceMethod(model), config: { ...small, numWalkers: 6 } },
  { name: 'chees', make: () => cheesMethod(model), config: { ...small, numWalkers: 4 } },
  { name: 'tempering', make: () => temperingMethod(model), config: { ...windowed, numTemperatures: 3, minBeta: 0.3 } },
  { name: 'nuts', make: () => nutsMethod(model), config: windowed },
  { name: 'nuts with a discrete site', make: () => nutsMethod(DISCRETE['mixture'] as never), config: small },
])
