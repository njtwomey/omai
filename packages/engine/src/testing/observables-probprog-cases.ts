/**
 * The table of the observability test of probprog: one row per indexed algorithm and method, on models of a few
 * observations with a few steps and draws; the failures are data that are not numbers or models that have no density.
 * Not part of the public API: `lib/probprog/observables.test.ts` reads it, with the exemptions beside it.
 */

import { bernoulli, categorical, halfNormal, normal } from '../lib/dists/index.ts'
import { filtering } from '../lib/dynamics/index.ts'
import * as pp from '../lib/probprog/index.ts'
import * as priors from '../lib/probprog/model/dists/index.ts'
import { defineModel, ops } from '../lib/probprog/model/index.ts'
import { foldIn, type Key, key, normal as noise } from '../lib/random/index.ts'
import { defaults } from '../lib/space/index.ts'
import { add, exp, item, linspace, mul, sin, take, tensor, toFlat, type Value } from '../lib/tensor/index.ts'
import {
  bayesianCase,
  type CaseOptions,
  type Config,
  contractCase,
  failureFixture,
  type Method,
  methodCase,
  type ObservableCase,
  type ObservableKind,
  pathCase,
  simulationCase,
  solverCase,
} from '../lib/trace/index.ts'

const { inference, models, sbi, validation } = pp
const Y = [0.3, -1.2, 2.1, 0.8]
// A mean under four observations; `first` replaces the first of them.
const mean = (first: number) => () => {
  const mu = pp.sample('mu', normal(0, 2))
  pp.plate('data', 4, () => pp.observe('y', normal(mu, 1.5), [first, ...Y.slice(1)]))
}
// Two groups of three points with a mean each, to be estimated.
const groups = (first: number) => () => {
  const mu = pp.param('mu', [-1, 1])
  pp.plate('n', 6, () => {
    const z = pp.sample('z', categorical({ probs: [0.5, 0.5] }))
    pp.observe('y', normal(take(mu, z), 0.5), [first, -1.9, -2.2, 2.0, 1.8, 2.3])
  })
}
const coin = (first: number) => () => {
  const c = pp.sample('c', bernoulli({ probs: 0.4 }))
  pp.observe('y', normal(mul(c, 3), 1), first)
}
const walk = (first: number) => () =>
  pp.markov(
    't',
    4,
    (t, x: Value | number) => {
      const z = pp.sample(`x${t}`, normal(x, 1))
      pp.observe(`y${t}`, normal(z, 1), t === 0 ? first : t)
      return z
    },
    0,
  )
const search = (first: number) =>
  pp.initialParamsAlgorithm(pp.potentialEnergy(mean(first), undefined), mean(first), undefined, {
    maxTries: 3,
  })
// A mean and a switch: the continuous site is sampled and the discrete one summed out and then recovered.
const switched = (first: number) => () => {
  const mu = pp.sample('mu', normal(0, 2))
  const c = pp.sample('c', bernoulli({ probs: 0.4 }))
  pp.observe('y', normal(add(mu, mul(c, 3)), 1), first)
}
const chains = { key: key(0), numChains: 2, numWarmup: 20, numDraws: 3 }

// The algorithm a method runs, under its defaults with `config` over them: what a failure fixture needs.
const made = <S, C extends Config, K extends string>(make: () => Method<S, C, K>, config: Partial<C> = {}) =>
  failureFixture(() => {
    const method = make()
    return method.make({ ...(defaults(method.config) as C), ...config }, key(0))
  })

// A row of a method, with a second model that has no finite density for the failure.
const methodRow = <M, S, C extends Config, K extends string>(
  kind: ObservableKind,
  id: string,
  make: (model: M) => Method<S, C, K>,
  model: M,
  broken: M | undefined,
  config: Partial<C> = {},
  options: Pick<CaseOptions, 'steps' | 'skip' | 'randomSteps' | 'startOnly'> = {},
): ObservableCase =>
  methodCase(kind, id, () => make(model), {
    ...options,
    config,
    ...(broken === undefined ? {} : { failure: made(() => make(broken), config) }),
  })

const atCount = (what: string) => ({ 'R3.stop': `${what}: a count, neither a change nor a stationarity measure` })
const exact = atCount('it is one exact computation')
const short = { numChains: 2, numWarmup: 20, numDraws: 5 }
const walkers = { ...short, numWalkers: 6 }

// A bound spec with data: the engines of message passing read a spec, not a program.
const gaussian = (y: readonly number[]) =>
  defineModel('normal', (b) => {
    b.observe('y', priors.normal(b.latent('mu', priors.normal(0, 2)), 1), b.data('y', { dims: ['row'] }))
  }).bind({ y: [...y] })
const tossed = (y: readonly number[]) =>
  defineModel('coin', (b) => {
    const p = b.latent('p', priors.beta(1, 1))
    b.observe('y', priors.bernoulli({ probs: p }), b.data('y', { dims: ['flip'], support: 'binary' }))
  }).bind({ y: [...y] })
const wet = defineModel('wet', (b) => {
  const rain = b.latent('rain', priors.bernoulli({ probs: 0.3 }))
  b.observe('wet', priors.bernoulli({ probs: ops.where(rain, 0.9, 0.1) }), b.data('wet', { support: 'binary' }))
}).bind({ wet: 1 })
// Two signs of the mean explain the data, so restarts find two modes.
const squared = defineModel('squared', (b) => {
  const mu = b.latent('mu', priors.normal(0, 3))
  b.observe('y', priors.normal(ops.square(mu), 1), b.data('y', { dims: ['row'] }))
}).bind({ y: [4, 4.2, 3.8] })
const chainModel = (first: number) => () => {
  pp.markov(
    'time',
    3,
    (t, previous: Value | undefined) => {
      const probs =
        previous === undefined
          ? [0.5, 0.5]
          : take(
              [
                [0.8, 0.2],
                [0.3, 0.7],
              ],
              previous,
            )
      const z = pp.sample(`z${t}`, categorical({ probs }))
      pp.observe(`y${t}`, normal(take([0, 2], z), 1), t === 0 ? first : t)
      return z
    },
    undefined as Value | undefined,
  )
}
const two = (first: number) => () => {
  const a = pp.sample('a', normal(0, 1))
  pp.observe('y', normal(pp.sample('b', normal(a, 1)), 1), first)
}
const blocks = [
  { sites: ['a'], kernel: inference.blockKernels.gibbs() },
  { sites: ['b'], kernel: inference.blockKernels.nuts() },
]
const linear = { f: (x: Value) => mul(x, 0.9), h: (x: Value) => x, Q: [[0.09]], R: [[0.04]], x0: [0], P0: [[1]] }
const track = filtering.gaussianGuidedModel(linear, { observationMatrix: [[1]] })
const seen = [0.3, -0.1, 0.5, 0.2]

const curve = linspace(0, 1, 12)
const gam = (scale: number) => models.bayesianGam(toFlat(curve), toFlat(mul(sin(mul(curve, 6)), scale)), { k: 5 })
// A conjugate normal mean: the fit draws from the exact posterior.
const calibration = (scale: number) => ({
  numRanks: 4,
  replications: 4,
  simulate: (k: Key) => {
    const m = item(noise(foldIn(k, 0), []))
    return { data: scale * (m + item(noise(foldIn(k, 1), []))), truth: { m } }
  },
  fit: (y: number, k: Key) => ({ m: toFlat(add(mul(noise(k, [4]), Math.SQRT1_2), y / 2)) }),
})

const sound = mean(0.3)
const broken = mean(Number.NaN)
// No point of the search has a positive density: the likelihood is a half-normal and the observation is negative.
const nowhere = () => {
  const mu = pp.sample('mu', normal(0, 1))
  pp.observe('y', halfNormal(exp(mu)), -1)
}
const nowhereTwo = () => {
  const a = pp.sample('a', normal(0, 1))
  pp.observe('y', halfNormal(exp(pp.sample('b', normal(a, 1)))), -1)
}
// A likelihood so narrow that the gradient is near the largest number, and a large step leaves the finite numbers.
const stiff = () => {
  const mu = pp.sample('mu', normal(0, 1))
  pp.observe('y', normal(mu, 1e-154), 0.3)
}
const unstable = { ...short, numWarmup: 30, numDraws: 10, stepSize: 10 }
// A row of a gradient method: it diverges when its step is far too large for the model.
const gradientRow = (
  id: string,
  make: (model: pp.Model) => Method<unknown, Config, string>,
  options: Pick<CaseOptions, 'randomSteps'> = {},
): ObservableCase =>
  methodCase('simulation', id, () => make(sound), {
    ...options,
    config: short,
    failure: made(() => make(stiff), unstable),
  })

const samplers: readonly ObservableCase[] = [
  methodRow('simulation', 'rwmMethod', inference.rwmMethod, sound, nowhere, short, { randomSteps: true }),
  methodRow('simulation', 'malaMethod', inference.malaMethod, sound, nowhere, short, { randomSteps: true }),
  methodRow('simulation', 'barkerMethod', inference.barkerMethod, sound, nowhere, short, { randomSteps: true }),
  methodRow('simulation', 'hmcMethod', inference.hmcMethod, sound, nowhere, short, { randomSteps: true }),
  methodRow('simulation', 'sliceMethod', inference.sliceMethod, sound, nowhere, short, { randomSteps: true }),
  methodRow('simulation', 'ellipticalSliceMethod', inference.ellipticalSliceMethod, sound, nowhere, short, {
    randomSteps: true,
  }),
  gradientRow('sgldMethod', inference.sgldMethod as never, { randomSteps: true }),
  gradientRow('sghmcMethod', inference.sghmcMethod as never, { randomSteps: true }),
  methodRow('simulation', 'mclmcMethod', inference.mclmcMethod, two(0.7), nowhereTwo, short, { randomSteps: true }),
  methodRow('simulation', 'nutsMethod', inference.nutsMethod, sound, nowhere, short, { randomSteps: true }),
  methodRow(
    'simulation',
    'cheesMethod',
    inference.cheesMethod,
    sound,
    nowhere,
    { ...short, numWalkers: 4 },
    { randomSteps: true },
  ),
  methodRow('simulation', 'aiesMethod', inference.aiesMethod, sound, nowhere, walkers, { randomSteps: true }),
  methodRow('simulation', 'ensembleSliceMethod', inference.ensembleSliceMethod, sound, nowhere, walkers, {
    randomSteps: true,
  }),
  methodRow(
    'simulation',
    'temperingMethod',
    inference.temperingMethod,
    sound,
    nowhere,
    {
      ...short,
      numTemperatures: 3,
    },
    { randomSteps: true },
  ),
  methodRow(
    'simulation',
    'gibbsMethod',
    inference.gibbsMethod,
    sound,
    broken,
    { numDraws: 5, numWarmup: 3 },
    { randomSteps: true },
  ),
  methodRow(
    'simulation',
    'hybridMethod',
    (m: pp.Model) => inference.hybridMethod(m, { blocks }),
    two(0.7),
    two(Number.NaN),
    short,
    { randomSteps: true },
  ),
]

const likelihoodFree: readonly ObservableCase[] = [
  methodRow('simulation', 'abcRejectionMethod', inference.abcRejectionMethod, sound, broken, { numSamples: 40 }),
  methodRow(
    'simulation',
    'abcSmcMethod',
    inference.abcSmcMethod,
    sound,
    broken,
    { numParticles: 30 },
    { randomSteps: true, steps: 3 },
  ),
]

const evidences: readonly ObservableCase[] = [
  methodRow(
    'bayesian',
    'importanceMethod',
    inference.importanceMethod,
    sound,
    broken,
    { numSamples: 200, batchSize: 100 },
    { randomSteps: true, skip: atCount('it draws the samples asked for') },
  ),
  methodRow(
    'bayesian',
    'temperedSmcMethod',
    inference.temperedSmcMethod,
    sound,
    broken,
    { numParticles: 30 },
    { randomSteps: true, skip: atCount('it ends at the last temperature of its ladder') },
  ),
  methodRow(
    'bayesian',
    'particleFilterMethod',
    inference.particleFilterMethod,
    walk(0),
    walk(Number.NaN),
    { numParticles: 20 },
    { randomSteps: true, skip: atCount('it runs over the steps of the loop') },
  ),
  // Data of zero likelihood everywhere is open decision 14 of docs/observability/decisions.md: no failure here.
  methodRow(
    'bayesian',
    'nestedMethod',
    inference.nestedMethod,
    sound,
    undefined,
    { numLive: 20, innerSteps: 2 },
    {
      randomSteps: true,
      steps: 200,
      skip: {
        'R3.stop':
          'it stops on a bound on what the live points could add to log Z: neither a change nor a stationarity measure',
      },
    },
  ),
  methodRow(
    'bayesian',
    'steppingStoneMethod',
    inference.steppingStoneMethod,
    sound,
    broken,
    { numParticles: 30 },
    { randomSteps: true, skip: atCount('it ends at the last temperature of its ladder') },
  ),
  methodRow(
    'bayesian',
    'thermodynamicIntegrationMethod',
    inference.thermodynamicIntegrationMethod,
    sound,
    broken,
    { numParticles: 30 },
    { randomSteps: true, skip: atCount('it ends at the last temperature of its ladder') },
  ),
  methodRow(
    'bayesian',
    'bridgeSamplingMethod',
    inference.bridgeSamplingMethod,
    sound,
    broken,
    { numWarmup: 5, fitDraws: 10, numDraws: 20 },
    { randomSteps: true, steps: 40, skip: atCount('it takes the draws asked for') },
  ),
  methodRow(
    'bayesian',
    'importanceEvidenceMethod',
    inference.importanceEvidenceMethod,
    sound,
    broken,
    { batchSize: 10, pilotBatches: 2, numBatches: 3 },
    { randomSteps: true, skip: atCount('it draws the batches asked for') },
  ),
  methodRow(
    'bayesian',
    'stateSpaceFilterMethod',
    (y: readonly number[]) => inference.stateSpaceFilterMethod(track, [...y]),
    seen,
    [Number.NaN, ...seen.slice(1)],
    { particles: 30 },
    { randomSteps: true, skip: atCount('it runs over the observations') },
  ),
  methodRow(
    'simulation',
    'pmmhMethod',
    (y: readonly number[]) => inference.pmmhMethod(models.ar1CoefficientFamily, [...y]),
    seen,
    [Number.NaN, ...seen.slice(1)],
    { numIterations: 5, particles: 8 },
    { randomSteps: true },
  ),
  methodRow(
    'simulation',
    'particleGibbsMethod',
    (y: readonly number[]) => inference.particleGibbsMethod(models.ar1CoefficientFamily, [...y]),
    seen,
    [Number.NaN, ...seen.slice(1)],
    { numIterations: 4, particles: 8 },
    { randomSteps: true },
  ),
  methodRow('bayesian', 'conjugateMethod', inference.conjugateMethod, sound, broken, {}, { skip: exact }),
  methodRow('bayesian', 'gaussianMethod', inference.gaussianMethod, sound, broken, {}, { skip: exact }),
  methodRow(
    'bayesian',
    'enumerationMethod',
    inference.enumerationMethod,
    chainModel(0.2),
    chainModel(Number.NaN),
    {},
    { skip: exact },
  ),
  methodRow(
    'bayesian',
    'chainMethod',
    inference.chainMethod,
    chainModel(0.2),
    chainModel(Number.NaN),
    {},
    { skip: exact },
  ),
]

const messages: readonly ObservableCase[] = [
  methodRow('solver', 'emMethod', inference.emMethod, groups(-2.1), groups(Number.NaN)),
  // An observation that is not a number is a missing value, which the engines refuse before any run: no failure here.
  methodRow('bayesian', 'epSpecMethod', inference.epSpecMethod, gaussian([1, 2, 3]), undefined),
  methodRow('bayesian', 'vmpSpecMethod', inference.vmpSpecMethod, tossed([1, 1, 0, 1]), undefined),
  // Data that are not numbers cannot be bound to a binary observation, so this row has no failure.
  methodRow('bayesian', 'bpSpecMethod', inference.bpSpecMethod, wet, undefined, { schedule: 'tree' }),
  methodRow(
    'bayesian',
    'epGridMethod',
    inference.epGridMethod,
    models.benchmarkModel('gaussian-process-regression').bound(),
    undefined,
    { points: 5 },
    { steps: 9, skip: atCount('it runs the nodes of its grid') },
  ),
  methodRow(
    'bayesian',
    'epMultiStartMethod',
    inference.epMultiStartMethod,
    squared,
    undefined,
    {},
    { steps: 100, skip: atCount('it makes the starts asked for') },
  ),
]

// A simulator problem of one parameter and two observations; `factor` not finite breaks the simulator.
const simulated = (factor: number) =>
  sbi.simulatorProblem({
    priors: { m: normal(0, 1) },
    simulate: (t, k) => mul(add(t, noise(k, [t.shape[0] ?? 0, 2])), factor),
  })

// The log-likelihoods of a series under 30 draws; a value that is not finite makes every forecast impossible.
const series = (bad: number) =>
  validation.leaveFutureOutMethod({
    observations: 10,
    minObservations: 4,
    refit: (cutoff, k) => add(noise(k, [30, 10], { scale: 0.1 }), cutoff < 10 ? bad : 0),
  })

const wrapped: readonly ObservableCase[] = [
  methodRow(
    'simulation',
    'leaveFutureOutMethod',
    (bad: number) => series(bad),
    -1,
    Number.NEGATIVE_INFINITY,
    {},
    { startOnly: true, steps: 4 },
  ),
  methodRow(
    'trainer',
    'neuralPosteriorMethod',
    (p: ReturnType<typeof simulated>) => sbi.neuralPosteriorMethod(p, { observed: [0.5, 0.2] }),
    simulated(1),
    simulated(Number.NaN),
    { simulations: 100, width: 8, checkEvery: 2 },
    { randomSteps: true, steps: 6 },
  ),
  methodRow(
    'simulation',
    'sequentialNeuralPosteriorMethod',
    (p: ReturnType<typeof simulated>) => sbi.sequentialNeuralPosteriorMethod(p, { observed: [0.5, 0.2] }),
    simulated(1),
    simulated(Number.NaN),
    { rounds: 2, simulations: 100, steps: 10, width: 8, checkEvery: 2 },
    { steps: 3 },
  ),
  // The record of a GAM method is the record of the method it wraps (HMC here) and the fit; its failures are that method's.
  methodRow(
    'simulation',
    'bayesianGamMethod',
    (d: pp.models.BayesianGam) => models.bayesianGamMethod('hmc', d, { fit: { gridSize: 4 } }),
    gam(1),
    undefined,
    short,
    { randomSteps: true, steps: 60 },
  ),
  methodRow(
    'simulation',
    'sbcMethod',
    (c: ReturnType<typeof calibration>) => validation.sbcMethod(c),
    calibration(1),
    calibration(Number.NaN),
    {},
    { steps: 6 },
  ),
]

// Models of the variational methods: a discrete latent, a guide written by hand for it, and a local latent per row.
const switchedOn = () => {
  const c = pp.sample('c', bernoulli({ probs: 0.4 }))
  pp.observe('y', normal(c, 1), 1)
}
const switchedGuide = () => {
  pp.sample('c', bernoulli({ logits: pp.param('l', tensor(0)) }))
}
const locals = [0.5, -0.3, 1.1]
const perRow = () =>
  pp.plate('n', 3, () => {
    const z = pp.sample('z', normal(0, 1))
    pp.observe('x', normal(z, 0.5), locals)
  })
const hierarchy = defineModel('hier', (b) => {
  const group = b.range('group')
  const mu = b.latent('mu', priors.normal(0, 3))
  const theta = b.latent('theta', priors.normal(mu, 1), { dims: [group] })
  b.observe('y', priors.normal(theta, 0.5), b.data('y', { dims: [group] }))
}).bind({ y: [1, 2, 3, 2] })

const vi = <M, S, C extends Config, K extends string>(
  id: string,
  make: (model: M) => Method<S, C, K>,
  model: M,
  broken: M | undefined,
  config: Partial<C> = {},
  options: Pick<CaseOptions, 'steps' | 'skip' | 'randomSteps' | 'startOnly'> = {},
): ObservableCase => methodRow('bayesian', id, make, model, broken, config, { steps: 5, ...options })

const variational: readonly ObservableCase[] = [
  vi('sviMethod', inference.sviMethod, sound, broken, {}, { randomSteps: true }),
  vi('structuredSviMethod', inference.structuredSviMethod, sound, broken, {}, { randomSteps: true }),
  vi('mixtureSviMethod', inference.mixtureSviMethod, sound, broken, {}, { randomSteps: true }),
  vi('semiImplicitSviMethod', inference.semiImplicitSviMethod, sound, broken, {}, { randomSteps: true }),
  vi('stickingTheLandingMethod', inference.stickingTheLandingMethod, sound, broken, {}, { randomSteps: true }),
  vi('renyiSviMethod', inference.renyiSviMethod, sound, broken, {}, { randomSteps: true }),
  vi('forwardKlSviMethod', inference.forwardKlSviMethod, sound, broken, {}, { randomSteps: true }),
  vi('cuboSviMethod', inference.cuboSviMethod, sound, broken, {}, { randomSteps: true }),
  vi('fDivergenceSviMethod', inference.fDivergenceSviMethod, sound, broken, {}, { randomSteps: true }),
  vi('tailAdaptiveSviMethod', inference.tailAdaptiveSviMethod, sound, broken, {}, { randomSteps: true }),
  vi('discreteSviMethod', inference.discreteSviMethod, coin(2.5), coin(Number.NaN)),
  vi('vimcoSviMethod', inference.vimcoSviMethod, coin(2.5), coin(Number.NaN), {}, { randomSteps: true }),
  vi('relaxedSviMethod', inference.relaxedSviMethod, coin(2.5), coin(Number.NaN), {}, { randomSteps: true }),
  vi(
    'straightThroughSviMethod',
    inference.straightThroughSviMethod,
    coin(2.5),
    coin(Number.NaN),
    {},
    { randomSteps: true },
  ),
  vi(
    'traceGraphSviMethod',
    (m: pp.Model) => inference.traceGraphSviMethod(m, { guide: switchedGuide }),
    switchedOn,
    undefined,
    {},
    { startOnly: true },
  ),
  vi(
    'traceEnumSviMethod',
    (m: pp.Model) => inference.traceEnumSviMethod(m, { guide: switchedGuide }),
    switchedOn,
    undefined,
  ),
  vi(
    'amortisedSviMethod',
    (m: pp.Model) => inference.amortisedSviMethod(m, { sites: ['z'], input: () => locals }),
    perRow,
    undefined,
    {},
    { randomSteps: true },
  ),
]

const fits: readonly ObservableCase[] = [
  vi('naturalGradientSviMethod', inference.naturalGradientSviMethod, sound, broken, {}, { randomSteps: true }),
  vi('conjugateNaturalSviMethod', inference.conjugateNaturalSviMethod, sound, broken, {}, { randomSteps: true }),
  vi(
    'graphSviMethod',
    inference.graphSviMethod,
    hierarchy,
    undefined,
    { batch: 2, localSweeps: 1 },
    { randomSteps: true },
  ),
  vi('collapsedSviMethod', inference.collapsedSviMethod, models.ldaLite.bound(), undefined, {}, { startOnly: true }),
  vi(
    'boostedSviMethod',
    inference.boostedSviMethod,
    sound,
    broken,
    { inner: 5, components: 2 },
    { randomSteps: true, steps: 3, skip: atCount('it fits the components asked for') },
  ),
  vi(
    'deterministicSviMethod',
    inference.deterministicSviMethod,
    sound,
    nowhere,
    { draws: 10 },
    { startOnly: true, steps: 60 },
  ),
  vi('laplaceMethod', inference.laplaceMethod, sound, nowhere, {}, { startOnly: true, steps: 60 }),
  vi(
    'pathfinderMethod',
    inference.pathfinderMethod,
    sound,
    broken,
    { numDraws: 30, elboDraws: 5 },
    { randomSteps: true, steps: 60 },
  ),
  vi(
    'svgdMethod',
    inference.svgdMethod,
    sound,
    broken,
    { particles: 5 },
    { startOnly: true, skip: { 'R3.objective': 'it never evaluates the divergence it descends' } },
  ),
]

// Two clusters of two points: the mixture of the collapsed engines.
const mixtureModel = { components: 2, alpha: 1, emission: { kind: 'gaussian' as const, sd: 1 } }
const points = (first: number) => ({ x: [first, -1.8, 2, 2.1] })

const engines: readonly ObservableCase[] = [
  bayesianCase('svgdProgramAlgorithm', () => pp.svgdProgramAlgorithm(sound, { particles: 4 }), {
    startOnly: true,
    steps: 4,
    skip: { 'R3.objective': 'it never evaluates the divergence it descends' },
    failure: failureFixture(() => pp.svgdProgramAlgorithm(broken, { particles: 4 })),
  }),
  bayesianCase('pathfinderAlgorithm', () => pp.pathfinderAlgorithm(sound, undefined, { elboDraws: 5, numDraws: 30 }), {
    randomSteps: true,
    steps: 60,
    failure: failureFixture(() => pp.pathfinderAlgorithm(broken, undefined, {})),
  }),
  bayesianCase('boostedAlgorithm', () => pp.boostedAlgorithm(sound, { components: 2, inner: 5, elboDraws: 20 }), {
    randomSteps: true,
    steps: 3,
    skip: atCount('it fits the components asked for'),
    failure: failureFixture(() => pp.boostedAlgorithm(broken, { components: 2, inner: 5 })),
  }),
  bayesianCase('meanFieldMixtureAlgorithm', () => pp.meanFieldMixtureAlgorithm(mixtureModel, points(-2)), {
    startOnly: true,
    failure: failureFixture(() => pp.meanFieldMixtureAlgorithm(mixtureModel, points(Number.NaN))),
  }),
  bayesianCase('collapsedMixtureAlgorithm', () => pp.collapsedMixtureAlgorithm(mixtureModel, points(-2)), {
    startOnly: true,
    failure: failureFixture(() => pp.collapsedMixtureAlgorithm(mixtureModel, points(Number.NaN))),
  }),
  bayesianCase('conjugateNaturalGradientAlgorithm', () => pp.conjugateNaturalGradientAlgorithm(sound, undefined), {
    randomSteps: true,
    steps: 4,
    failure: failureFixture(() => pp.conjugateNaturalGradientAlgorithm(broken, undefined)),
  }),
  bayesianCase('gaussianNaturalGradientAlgorithm', () => pp.gaussianNaturalGradientAlgorithm(sound, undefined), {
    randomSteps: true,
    steps: 4,
    failure: failureFixture(() => pp.gaussianNaturalGradientAlgorithm(broken, undefined)),
  }),
]

// The functions that run an algorithm in one call, with the run options they pass on.
const calls: readonly ObservableCase[] = [
  pathCase('stackingWeights', (tracer, policy) =>
    pp.stackingWeights(
      [
        [-2, -2, -2],
        [-1, -3, -1],
      ],
      { tracer, policy },
    ),
  ),
  pathCase('clutterEp', (tracer, policy) => models.clutterEp([1.8, 2.3, 2, 1.6], 'quadrature', { tracer, policy }), {
    skip: {
      'R1.never-emitted': 'the verdict of numeric EP (message-passing) is written only by a run that ends with one',
    },
  }),
  pathCase('dadvi', (tracer, policy) => pp.dadvi(sound, { key: key(0), draws: 10, tracer, policy })),
  pathCase('inferDiscrete', (tracer, policy) => pp.inferDiscrete(coin(2), undefined, {}, key(0), { tracer, policy })),
  pathCase('laplaceApproximation', (tracer, policy) =>
    pp.laplaceApproximation(sound, undefined, { key: key(0), tracer, policy }),
  ),
]

// An estimator of the bound has no run of its own: what it reports is on the tape of the method that uses it.
const estimatorOfMethod: readonly (readonly [string, string])[] = [
  ['cuboElbo', 'cuboSviMethod'],
  ['discreteElbo', 'discreteSviMethod'],
  ['dregElbo', 'stickingTheLandingMethod'],
  ['fDivergenceElbo', 'fDivergenceSviMethod'],
  ['forwardKlElbo', 'forwardKlSviMethod'],
  ['relaxedElbo', 'relaxedSviMethod'],
  ['stlElbo', 'stickingTheLandingMethod'],
  ['straightThroughElbo', 'straightThroughSviMethod'],
  ['tailAdaptiveElbo', 'tailAdaptiveSviMethod'],
  ['traceEnumElbo', 'traceEnumSviMethod'],
  ['traceGraphElbo', 'traceGraphSviMethod'],
  ['vimcoElbo', 'vimcoSviMethod'],
]

export const cases: readonly ObservableCase[] = [
  contractCase('simulation', 'initialParamsAlgorithm', () => search(0.3), pp.initContract, {
    failure: failureFixture(() => search(Number.NaN)),
  }),
  simulationCase('abcSmcAlgorithm', () => pp.abcSmcAlgorithm(mean(0.3), undefined, { numParticles: 30 }), {
    randomSteps: true,
    steps: 4,
    failure: failureFixture(() => pp.abcSmcAlgorithm(mean(Number.NaN), undefined, { numParticles: 10 })),
  }),
  solverCase('emAlgorithm', () => pp.emAlgorithm(groups(-2.1), undefined), {
    failure: failureFixture(() => pp.emAlgorithm(groups(Number.NaN), undefined)),
  }),
  simulationCase('gibbsAlgorithm', () => pp.gibbsAlgorithm(mean(0.3), undefined), {
    randomSteps: true,
    steps: 5,
    failure: failureFixture(() => pp.gibbsAlgorithm(mean(Number.NaN), undefined)),
  }),
  simulationCase('inferDiscreteAlgorithm', () => pp.inferDiscreteAlgorithm(coin(2), undefined, {}), {
    failure: failureFixture(() => pp.inferDiscreteAlgorithm(coin(Number.NaN), undefined, {})),
  }),
  bayesianCase('particleFilterAlgorithm', () => pp.particleFilterAlgorithm(walk(0), undefined, { numParticles: 20 }), {
    randomSteps: true,
    skip: { 'R3.stop': 'it runs over the steps of the loop: a count, neither a change nor a stationarity measure' },
    failure: failureFixture(() => pp.particleFilterAlgorithm(walk(Number.NaN), undefined, { numParticles: 20 })),
  }),
  simulationCase('mcmcAlgorithm', () => pp.mcmcAlgorithm(switched(2), undefined, chains), {
    failure: failureFixture(() => pp.mcmcAlgorithm(switched(Number.NaN), undefined, chains)),
  }),
  ...samplers,
  ...likelihoodFree,
  ...evidences,
  ...messages,
  ...wrapped,
  ...variational,
  ...fits,
  ...engines,
  ...calls,
]

/** Indexed algorithms and estimators of probprog with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {
  ...Object.fromEntries(
    estimatorOfMethod.map(([n, method]) => [n, `an estimator of the bound with no run of its own: see ${method}`]),
  ),
}
