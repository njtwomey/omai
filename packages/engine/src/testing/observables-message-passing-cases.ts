/**
 * The table of the observability test of message passing: one row per indexed algorithm, one per method run as a
 * session, and one for each function that runs one of them in a single call. The graphs are the smallest that exercise
 * each engine (a probit site, a two-node table, two spins, four probit rows, a mean with four rows, a chain of three
 * binary variables, two measurements of two unknowns, three matches); the failures are priors, rows, tables, data and
 * measurements that are not numbers. Not part of the public API: `lib/message-passing/observables.test.ts` reads it,
 * with the exemptions beside it.
 */

import * as mp from '../lib/message-passing/index.ts'
import { factor, factorGraph } from '../lib/pgm/index.ts'
import {
  bayesianCase,
  channels,
  failureFixture,
  methodCase,
  type ObservableCase,
  pathCase,
  startRun,
} from '../lib/trace/index.ts'

const nan = Number.NaN
const operators = mp.defaultOperators()

const probit = (observed: number) =>
  mp.compileGraph(
    {
      variables: [
        { name: 'x', family: { kind: 'gaussian' } },
        { name: 'y', family: { kind: 'bernoulli' }, observed },
      ],
      factors: [mp.gaussianPrior('x', 0, 1), { operator: 'probit', args: ['y', 'x'] }],
    },
    operators,
  )
const table = (weight: number) =>
  mp.compileGraph(
    {
      variables: [
        { name: 'a', family: { kind: 'discrete', size: 2 } },
        { name: 'b', family: { kind: 'discrete', size: 2 } },
      ],
      factors: [
        mp.discretePrior('a', [0.3, 0.7]),
        {
          operator: 'table',
          args: ['a', 'b'],
          params: { states: [2, 2], values: [0.9, 0.1, 0.2, 0.8].map((v) => v * weight) },
        },
      ],
    },
    operators,
  )
const bell = mp.numericOperator({
  name: 'bell',
  arity: 2,
  logDensity: ([x, y]) => -0.5 * ((x as number) - (y as number)) ** 2,
})
const curved = (observed: number) =>
  mp.compileGraph(
    {
      variables: [
        { name: 'x', family: { kind: 'gaussian' } },
        { name: 'y', family: { kind: 'gaussian' }, observed },
      ],
      factors: [mp.gaussianPrior('x', 0, 1), { operator: 'bell', args: ['x', 'y'] }],
    },
    { ...operators, bell },
  )
const spins = (diagonal: number, between = -0.1) =>
  mp.expectationConsistentGraph({
    precision: [diagonal, between, between, diagonal],
    sites: [{ kind: 'spin', field: 0.8 }, { kind: 'spin' }],
  })
const probitRows = (first: number) => {
  const rows = [
    [1, 0.5],
    [1, -1.2],
    [1, 0.8],
    [1, 1.5],
  ]
  return mp.compileGraph(
    {
      variables: [
        { name: 'w', family: { kind: 'gaussian-mv', size: 2 } },
        ...rows.map((_, i) => ({
          name: `y${i}`,
          family: { kind: 'bernoulli' as const },
          observed: i === 0 ? first : i % 2,
        })),
      ],
      factors: [
        { operator: 'prior', args: ['w'], params: { eta: [0, 0, 0.25, 0, 0, 0.25] } },
        ...rows.map((a, i) => ({ operator: 'probit-row', args: [`y${i}`, 'w'], params: { a } })),
      ],
    },
    operators,
  )
}
const hierarchy = (first: number) => {
  const names = ['a', 'b', 'c', 'd']
  return mp.compileGraph(
    {
      variables: [
        { name: 'mu', family: { kind: 'gaussian' } },
        ...names.map((n) => ({ name: n, family: { kind: 'gaussian' as const } })),
        ...names.map((n, i) => ({
          name: `y${n}`,
          family: { kind: 'gaussian' as const },
          observed: i === 0 ? first : i - 1.5,
        })),
      ],
      factors: [
        { operator: 'prior', args: ['mu'], params: { eta: [0, 0.1] } },
        ...names.flatMap((n) => [
          { operator: 'gaussian', args: [n, 'mu'], params: { precision: 1 } },
          { operator: 'gaussian', args: [`y${n}`, n], params: { precision: 4 } },
        ]),
      ],
    },
    operators,
  )
}
const states = ['0', '1']
const chain = (p: number) =>
  mp.regionGraph(
    factorGraph(
      [
        { name: 'a', states },
        { name: 'b', states },
        { name: 'c', states },
      ],
      [
        factor(['a'], [2], [p, 0.7]),
        factor(['a', 'b'], [2, 2], [0.9, 0.1, 0.2, 0.8]),
        factor(['b', 'c'], [2, 2], [0.7, 0.3, 0.4, 0.6]),
      ],
    ),
    { kind: 'bethe' },
  )
const table3 = () =>
  factorGraph(
    [
      { name: 'a', states },
      { name: 'b', states },
    ],
    [factor(['a', 'b'], [2, 2], [3, 1, 1, 3])],
  )
const measurements = (y: number) => ({ matrix: [1, 0, 0, 1], rows: 2, columns: 2, y: [y, -1] })
const shrink = { prior: { kind: 'gaussian' as const, variance: 1 } }
const matches = [{ teams: [0, 1] as const }, { teams: [1, 2] as const }, { teams: [2, 0] as const }]
const settings: mp.EngineSettings = {
  projection: mp.momentProjection,
  schedule: 'serial',
  granularity: 'sweep',
  damping: 0,
  improper: 'skip',
  tol: 1e-9,
  maxSweeps: 10,
}

const noEvidence = (what: string): Record<string, string> => ({
  'R3.objective': `${what} estimates no evidence and descends no objective`,
})
// One sweep, so that the run ends at its sweep cap and writes the verdict: a clean convergence writes none.
const once = { maxSweeps: 1 }

/**
 * The rows.
 *
 * @returns One case per method and configuration.
 */
export const cases: readonly ObservableCase[] = [
  bayesianCase('messagePassingAlgorithm', () => mp.messagePassingAlgorithm(probit(1), { ...settings, ...once }), {
    failure: failureFixture(() => mp.messagePassingAlgorithm(probit(nan), settings)),
  }),
  bayesianCase('epAlgorithm', () => mp.epAlgorithm(probit(1), once), {
    failure: failureFixture(() => mp.epAlgorithm(probit(nan))),
  }),
  bayesianCase('bpAlgorithm', () => mp.bpAlgorithm(table(1), once), {
    // A table of zeros is no distribution: no message can be computed, and the run ends completed, saying it stalled.
    failure: failureFixture(() => mp.bpAlgorithm(table(0)), ['completed']),
  }),
  bayesianCase('vmpAlgorithm', () => mp.vmpAlgorithm(hierarchy(-1.5), once), {
    failure: failureFixture(() => mp.vmpAlgorithm(hierarchy(nan))),
  }),
  bayesianCase('powerEpAlgorithm', () => mp.powerEpAlgorithm(probit(1), { power: 0.5, ...once }), {
    failure: failureFixture(() => mp.powerEpAlgorithm(probit(nan), { power: 0.5 })),
  }),
  bayesianCase('alphaEpAlgorithm', () => mp.alphaEpAlgorithm(probit(1), { alpha: 0.5, ...once }), {
    failure: failureFixture(() => mp.alphaEpAlgorithm(probit(nan), { alpha: 0.5 })),
  }),
  bayesianCase(
    'numericEpAlgorithm',
    () => mp.numericEpAlgorithm(curved(1), { rule: mp.gaussHermiteRule(16), ...once }),
    {
      failure: failureFixture(() => mp.numericEpAlgorithm(curved(nan), { rule: mp.gaussHermiteRule(16) })),
    },
  ),
  bayesianCase('ecAlgorithm', () => mp.ecAlgorithm(spins(2), once), {
    // An indefinite precision gives beliefs with no density.
    steps: 100,
    failure: failureFixture(() => mp.ecAlgorithm(spins(-5, 0))),
  }),
  bayesianCase('stochasticEpAlgorithm', () => mp.stochasticEpAlgorithm(probitRows(1), { order: 'sequential' }), {
    steps: 20,
    skip: noEvidence('stochastic EP'),
    failure: failureFixture(() => mp.stochasticEpAlgorithm(probitRows(nan), { order: 'sequential', maxSweeps: 2 })),
  }),
  bayesianCase(
    'stochasticVmpAlgorithm',
    () => mp.stochasticVmpAlgorithm(hierarchy(-1.5), { globals: ['mu'], batch: 2, localSweeps: 1, elboEvery: 1 }),
    {
      randomSteps: true,
      failure: failureFixture(() =>
        mp.stochasticVmpAlgorithm(hierarchy(nan), { globals: ['mu'], batch: 4, localSweeps: 1, elboEvery: 1 }),
      ),
    },
  ),
  bayesianCase('structuredVmpAlgorithm', () => mp.structuredVmpAlgorithm(hierarchy(-1.5), once), {
    skip: { 'R3.objective': 'the joint blocks have no bound of their own, so the run records none' },
    failure: failureFixture(() => mp.structuredVmpAlgorithm(hierarchy(nan))),
  }),
  bayesianCase('regionBpAlgorithm', () => mp.regionBpAlgorithm(chain(0.3)), {
    failure: failureFixture(() => mp.regionBpAlgorithm(chain(nan))),
  }),
  bayesianCase('ampAlgorithm', () => mp.ampAlgorithm(measurements(1), shrink), {
    skip: noEvidence('approximate message passing'),
    failure: failureFixture(() => mp.ampAlgorithm(measurements(nan), shrink)),
  }),
  bayesianCase('trueskillThroughTimeAlgorithm', () => mp.trueskillThroughTimeAlgorithm(matches, { gamma: 0 }), {
    skip: noEvidence('the skill history'),
    // A prior too wide to have a density.
    steps: 200,
    failure: failureFixture(() => mp.trueskillThroughTimeAlgorithm(matches, { prior: { mean: 0, sd: 1e200 } })),
  }),

  methodCase('bayesian', 'epMethod', () => mp.epMethod(probit(1)), { config: once }),
  methodCase('bayesian', 'vmpMethod', () => mp.vmpMethod(hierarchy(-1.5)), { config: once }),
  methodCase('bayesian', 'bpMethod', () => mp.bpMethod(table(1)), { config: once }),
  methodCase('bayesian', 'powerEpMethod', () => mp.powerEpMethod(probit(1)), { config: once }),
  methodCase('bayesian', 'alphaEpMethod', () => mp.alphaEpMethod(probit(1)), { config: once }),
  methodCase('bayesian', 'numericEpMethod', () => mp.numericEpMethod(curved(1)), { config: once }),
  methodCase('bayesian', 'ecMethod', () => mp.ecMethod(spins(2)), { config: once }),
  methodCase('bayesian', 'stochasticEpMethod', () => mp.stochasticEpMethod(probitRows(1)), {
    skip: noEvidence('stochastic EP'),
  }),
  methodCase('bayesian', 'regionBpMethod', () => mp.regionBpMethod(table3())),
  methodCase('bayesian', 'ampMethod', () => mp.ampMethod(measurements(1), { noiseVariance: 0.1, truth: [1, -1] }), {
    skip: noEvidence('approximate message passing'),
  }),

  pathCase('trueskillThroughTime', (tracer, policy) => mp.trueskillThroughTime(matches, { ...once, tracer, policy })),
  pathCase('runAnytime', (tracer, policy) => {
    const g = probit(1)
    const algorithm = mp.epAlgorithm(g, once)
    // The caller opens the run, so the caller declares what goes on it: the algorithm's channels and the snapshots.
    const schema = channels({
      ...algorithm.schema,
      messages: { ...algorithm.schema?.messages, 'mp/snapshot': { description: 'an anytime snapshot' } },
    })
    const run = startRun(tracer, { name: algorithm.name, config: algorithm.config, schema, policy, seed: 0 })
    let now = 0
    return mp.runAnytime(g, algorithm, { budgetMs: 1000, clock: () => (now += 1), run })
  }),
]

/** Indexed algorithms and estimators of the folder that no case covers, each with the reason. */
export const notCovered: Readonly<Record<string, string>> = {}
