// The channels of the inference methods: each method lists the paths it declares, records nothing beyond its defaults
// until a channel is switched on, and gives every channel back with its type without changing the run.

import { describeMethodChannels, type MethodRow } from '../../../testing/method-channels.ts'
import { DISCRETE, MODELS } from '../../../testing/probprog.ts'
import { bernoulli, categorical, compose, normal } from '../../dists/index.ts'
import { filtering } from '../../dynamics/index.ts'
import { foldIn, type Key, key, normal as noise } from '../../random/index.ts'
import { add, item, linspace, mul, sin, take, tensor, toFlat, type Value } from '../../tensor/index.ts'
import * as priors from '../model/dists/index.ts'
import { defineModel, ops } from '../model/index.ts'
import { ar1CoefficientFamily, ar1Observations } from '../models/ar1-parameters.ts'
import { bayesianGam, bayesianGamMethod } from '../models/bayesian-gam.ts'
import { benchmarkModel } from '../models/index.ts'
import { markov, observe, param, plate, sample } from '../primitives.ts'
import { sbcMethod } from '../validation/sbc-method.ts'
import { abcRejectionMethod, abcSmcMethod } from './abc-methods.ts'
import { cheesMethod } from './chees-method.ts'
import { emMethod } from './em-method.ts'
import { aiesMethod, ensembleSliceMethod } from './ensemble-methods.ts'
import { epGridMethod } from './ep-grid.ts'
import { epMultiStartMethod } from './ep-multistart.ts'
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
import { bpSpecMethod, epSpecMethod, vmpSpecMethod } from './mp.ts'
import { nestedMethod } from './nested-method.ts'
import { nutsMethod } from './nuts-method.ts'
import { particleGibbsMethod, pmmhMethod } from './pmcmc-methods.ts'
import { particleFilterMethod, temperedSmcMethod } from './smc-methods.ts'
import { stateSpaceFilterMethod } from './state-space-methods.ts'
import { temperingMethod } from './tempering-method.ts'
import {
  amortisedSviMethod,
  boostedSviMethod,
  collapsedSviMethod,
  conjugateNaturalSviMethod,
  cuboSviMethod,
  deterministicSviMethod,
  discreteSviMethod,
  fDivergenceSviMethod,
  forwardKlSviMethod,
  graphSviMethod,
  laplaceMethod,
  mixtureSviMethod,
  naturalGradientSviMethod,
  pathfinderMethod,
  relaxedSviMethod,
  renyiSviMethod,
  semiImplicitSviMethod,
  stickingTheLandingMethod,
  straightThroughSviMethod,
  structuredSviMethod,
  svgdMethod,
  sviMethod,
  tailAdaptiveSviMethod,
  traceEnumSviMethod,
  traceGraphSviMethod,
  vimcoSviMethod,
} from './variational-methods.ts'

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

const gaussian = defineModel('normal', (b) => {
  b.observe('y', priors.normal(b.latent('mu', priors.normal(0, 2)), 1), b.data('y', { dims: ['row'] }))
}).bind({ y: [1, 2, 3] })
const coin = defineModel('coin', (b) => {
  const p = b.latent('p', priors.beta(1, 1))
  b.observe('y', priors.bernoulli({ probs: p }), b.data('y', { dims: ['flip'], support: 'binary' }))
}).bind({ y: [1, 1, 0, 1] })
const wet = defineModel('wet', (b) => {
  const rain = b.latent('rain', priors.bernoulli({ probs: 0.3 }))
  b.observe('wet', priors.bernoulli({ probs: ops.where(rain, 0.9, 0.1) }), b.data('wet', { support: 'binary' }))
}).bind({ wet: 1 })
/** Two signs of the mean explain the data, so restarts find two modes. */
const squared = defineModel('squared', (b) => {
  const mu = b.latent('mu', priors.normal(0, 3))
  b.observe('y', priors.normal(ops.square(mu), 1), b.data('y', { dims: ['row'] }))
}).bind({ y: [4, 4.2, 3.8] })

const messages: readonly MethodRow[] = [
  { name: 'ep', make: () => epSpecMethod(gaussian), steps: 50 },
  { name: 'vmp', make: () => vmpSpecMethod(coin), steps: 50 },
  { name: 'bp', make: () => bpSpecMethod(wet), config: { schedule: 'tree' }, steps: 20 },
  {
    name: 'ep grid',
    make: () => epGridMethod(benchmarkModel('gaussian-process-regression').bound()),
    config: { points: 9 },
    steps: 9,
  },
  { name: 'ep multi-start', make: () => epMultiStartMethod(squared), steps: 100 },
]

const binary = () => {
  const c = sample('c', bernoulli({ probs: 0.4 }))
  observe('y', normal(mul(c, 3), 1), 2)
}
const binaryGuide = () => {
  sample('c', bernoulli({ logits: param('l', tensor(0)) }))
}
const explaining = () => {
  const a = sample('a', normal(0, 1))
  const b = sample('b', normal(0, 1))
  observe('y', normal(add(a, b), 0.5), 1)
}
const bimodal = () => {
  sample('z', compose.mixtureSameFamily({ probs: [0.5, 0.5] }, normal([-3, 3], 0.5)))
}
const inputs = [0.2, 1.3, 1.6, 0.5, -0.5, -1.2]
const local = () =>
  plate('n', inputs.length, () => {
    const z = sample('z', normal(0, 1))
    observe('x', normal(add(mul(z, 1.5), 0.2), 0.6), inputs)
  })
const hierarchy = defineModel('hierarchy', (b) => {
  const group = b.range('group')
  const obs = b.range('obs')
  const mu = b.latent('mu', priors.normal(0, 4))
  const theta = b.latent('theta', priors.normal(mu, 0.8), { dims: [group] })
  b.observe('y', priors.normal(theta, 0.5), b.data('y', { dims: [group, obs] }))
}).bind({
  y: [
    [1, 2, 1.5],
    [0.2, 0.4, -0.1],
    [2, 2.5, 2.2],
  ],
})

const brief = (name: string, make: MethodRow['make'], config: MethodRow['config'] = {}, steps = 30): MethodRow => ({
  name,
  make,
  config,
  steps,
})

const variational: readonly MethodRow[] = [
  brief('svi', () => sviMethod(model), { restarts: 2, restartSteps: 10, varianceEvery: 5 }, 40),
  brief('svi trace graph', () => traceGraphSviMethod(binary, { guide: binaryGuide })),
  brief('svi trace enum', () => traceEnumSviMethod(model)),
  brief('svi stl', () => stickingTheLandingMethod(model)),
  brief('svi renyi', () => renyiSviMethod(model)),
  brief('svi structured', () => structuredSviMethod(explaining)),
  brief('svi mixture', () => mixtureSviMethod(bimodal)),
  brief('svi amortised', () => amortisedSviMethod(local, { sites: ['z'], input: () => tensor(inputs) })),
  brief('svi discrete', () => discreteSviMethod(binary)),
  brief('svi vimco', () => vimcoSviMethod(binary), { numParticles: 5 }),
  brief('svi relaxed', () => relaxedSviMethod(binary), { numParticles: 4 }),
  brief('svi straight through', () => straightThroughSviMethod(binary)),
  brief('svi forward kl', () => forwardKlSviMethod(model)),
  brief('svi cubo', () => cuboSviMethod(model)),
  brief('svi f divergence', () => fDivergenceSviMethod(model)),
  brief('svi tail adaptive', () => tailAdaptiveSviMethod(model)),
  brief('svi semi implicit', () => semiImplicitSviMethod(model)),
  brief('svi natural', () => naturalGradientSviMethod(model), { numParticles: 4 }),
  brief('svi conjugate natural', () => conjugateNaturalSviMethod(MODELS['gammaPoisson'] as never)),
  brief('svi graph', () => graphSviMethod(hierarchy)),
  brief('svi collapsed', () => collapsedSviMethod(benchmarkModel('lda-lite').bound())),
  brief('boosted', () => boostedSviMethod(bimodal), {}, 60),
  brief('dadvi', () => deterministicSviMethod(model), { linearResponse: 'yes' }, 60),
  brief('svgd', () => svgdMethod(model)),
  brief('pathfinder', () => pathfinderMethod(model), { maxIterations: 10 }, 60),
  brief('laplace', () => laplaceMethod(model), {}, 60),
]

const curve = linspace(0, 1, 20)
const gam = bayesianGam(toFlat(curve), toFlat(sin(mul(curve, 6))), { k: 6 })
/** A conjugate normal mean: the fit draws from the exact posterior, so the ranks are uniform. */
const calibration = {
  numRanks: 9,
  replications: 12,
  simulate: (k: Key) => {
    const m = item(noise(foldIn(k, 0), []))
    return { data: m + item(noise(foldIn(k, 1), [])), truth: { m } }
  },
  fit: (y: number, k: Key) => ({ m: toFlat(add(mul(noise(k, [9]), Math.SQRT1_2), y / 2)) }),
}

const wrapped: readonly MethodRow[] = [
  { name: 'bayesian gam', make: () => bayesianGamMethod('laplace', gam, { fit: { gridSize: 8 } }), steps: 60 },
  { name: 'sbc', make: () => sbcMethod(calibration), steps: 12 },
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
  ...messages,
  ...variational,
  ...wrapped,
  { name: 'mclmc', make: () => mclmcMethod(MODELS['mvn'] as never), config: small },
  { name: 'aies', make: () => aiesMethod(model), config: { ...small, numWalkers: 6 } },
  { name: 'ensemble slice', make: () => ensembleSliceMethod(model), config: { ...small, numWalkers: 6 } },
  { name: 'chees', make: () => cheesMethod(model), config: { ...small, numWalkers: 4 } },
  { name: 'tempering', make: () => temperingMethod(model), config: { ...windowed, numTemperatures: 3, minBeta: 0.3 } },
  { name: 'nuts', make: () => nutsMethod(model), config: windowed },
  { name: 'nuts with a discrete site', make: () => nutsMethod(DISCRETE['mixture'] as never), config: small },
])
