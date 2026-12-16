/**
 * The table of the observability test of probprog: one row per indexed algorithm and method, on models of a few
 * observations with a few steps and draws; the failures are data that are not numbers or models that have no density.
 * Not part of the public API: `lib/probprog/observables.test.ts` reads it, with the exemptions beside it.
 */

import { bernoulli, categorical, normal } from '../lib/dists/index.ts'
import * as pp from '../lib/probprog/index.ts'
import { key } from '../lib/random/index.ts'
import { add, mul, take, type Value } from '../lib/tensor/index.ts'
import {
  bayesianCase,
  contractCase,
  failureFixture,
  type ObservableCase,
  simulationCase,
  solverCase,
} from '../lib/trace/index.ts'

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
    key: key(0),
    maxTries: 3,
  })
// A mean and a switch: the continuous site is sampled and the discrete one summed out and then recovered.
const switched = (first: number) => () => {
  const mu = pp.sample('mu', normal(0, 2))
  const c = pp.sample('c', bernoulli({ probs: 0.4 }))
  pp.observe('y', normal(add(mu, mul(c, 3)), 1), first)
}
const chains = { key: key(0), numChains: 2, numWarmup: 20, numDraws: 3 }

export const cases: readonly ObservableCase[] = [
  contractCase('simulation', 'initialParamsAlgorithm', () => search(0.3), pp.initContract, {
    failure: failureFixture(() => search(Number.NaN)),
  }),
  simulationCase('abcSmcAlgorithm', () => pp.abcSmcAlgorithm(mean(0.3), undefined, { numParticles: 30 }), {
    steps: 4,
    failure: failureFixture(() => pp.abcSmcAlgorithm(mean(Number.NaN), undefined, { numParticles: 10 })),
  }),
  solverCase('emAlgorithm', () => pp.emAlgorithm(groups(-2.1), undefined), {
    failure: failureFixture(() => pp.emAlgorithm(groups(Number.NaN), undefined)),
  }),
  simulationCase('gibbsAlgorithm', () => pp.gibbsAlgorithm(mean(0.3), undefined), {
    steps: 5,
    failure: failureFixture(() => pp.gibbsAlgorithm(mean(Number.NaN), undefined)),
  }),
  simulationCase('inferDiscreteAlgorithm', () => pp.inferDiscreteAlgorithm(coin(2), undefined, {}, key(0)), {
    failure: failureFixture(() => pp.inferDiscreteAlgorithm(coin(Number.NaN), undefined, {}, key(0))),
  }),
  bayesianCase('particleFilterAlgorithm', () => pp.particleFilterAlgorithm(walk(0), undefined, { numParticles: 20 }), {
    skip: { 'R3.stop': 'it runs over the steps of the loop: a count, neither a change nor a stationarity measure' },
    failure: failureFixture(() => pp.particleFilterAlgorithm(walk(Number.NaN), undefined, { numParticles: 20 })),
  }),
  simulationCase('mcmcAlgorithm', () => pp.mcmcAlgorithm(switched(2), undefined, chains), {
    failure: failureFixture(() => pp.mcmcAlgorithm(switched(Number.NaN), undefined, chains)),
  }),
]

// The parts of probprog that are not audited yet, each to be given rows by the round that audits it.
const inferenceLater = [
  'abcRejectionMethod',
  'abcSmcMethod',
  'aiesMethod',
  'barkerMethod',
  'bayesianGamMethod',
  'bpSpecMethod',
  'bridgeSamplingMethod',
  'chainMethod',
  'cheesMethod',
  'conjugateMethod',
  'ellipticalSliceMethod',
  'emMethod',
  'ensembleSliceMethod',
  'enumerationMethod',
  'epGridMethod',
  'epMultiStartMethod',
  'epSpecMethod',
  'gaussianMethod',
  'gibbsMethod',
  'hmcMethod',
  'hybridMethod',
  'importanceEvidenceMethod',
  'importanceMethod',
  'malaMethod',
  'mclmcMethod',
  'nestedMethod',
  'nutsMethod',
  'particleFilterMethod',
  'particleGibbsMethod',
  'pmmhMethod',
  'rwmMethod',
  'sbcMethod',
  'sghmcMethod',
  'sgldMethod',
  'sliceMethod',
  'stateSpaceFilterMethod',
  'steppingStoneMethod',
  'temperedSmcMethod',
  'temperingMethod',
  'thermodynamicIntegrationMethod',
  'vmpSpecMethod',
]
const variationalLater = [
  'amortisedSviMethod',
  'boostedAlgorithm',
  'boostedSviMethod',
  'collapsedMixtureAlgorithm',
  'collapsedSviMethod',
  'conjugateNaturalGradientAlgorithm',
  'conjugateNaturalSviMethod',
  'cuboElbo',
  'cuboSviMethod',
  'deterministicSviMethod',
  'discreteElbo',
  'discreteSviMethod',
  'dregElbo',
  'fDivergenceElbo',
  'fDivergenceSviMethod',
  'forwardKlElbo',
  'forwardKlSviMethod',
  'gaussianNaturalGradientAlgorithm',
  'graphSviMethod',
  'laplaceMethod',
  'meanFieldMixtureAlgorithm',
  'mixtureSviMethod',
  'naturalGradientSviMethod',
  'pathfinderAlgorithm',
  'pathfinderMethod',
  'relaxedElbo',
  'relaxedSviMethod',
  'renyiSviMethod',
  'semiImplicitSviMethod',
  'stickingTheLandingMethod',
  'stlElbo',
  'straightThroughElbo',
  'straightThroughSviMethod',
  'structuredSviMethod',
  'svgdMethod',
  'svgdProgramAlgorithm',
  'sviMethod',
  'tailAdaptiveElbo',
  'tailAdaptiveSviMethod',
  'traceEnumElbo',
  'traceEnumSviMethod',
  'traceGraphElbo',
  'traceGraphSviMethod',
  'vimcoElbo',
  'vimcoSviMethod',
]

/** Indexed algorithms and estimators of probprog with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {
  ...Object.fromEntries(inferenceLater.map((n) => [n, 'the inference methods are not audited yet'])),
  ...Object.fromEntries(variationalLater.map((n) => [n, 'the variational methods and estimators are not audited yet'])),
}
