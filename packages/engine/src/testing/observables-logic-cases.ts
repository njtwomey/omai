/**
 * The table of the observability test of logic: the weight learners and MAP solvers as solvers, and the provers,
 * satisfiability searches, rewriting systems, samplers and rule learners as finite procedures (simulations: no objective
 * and no stop test of their own). The theories are a few clauses long, the failure a hinge potential that is not a number
 * (every weight and probability the other constructors take is validated). Not part of the public API: `lib/logic/observables.test.ts` reads it, with the exemptions beside it.
 */

import * as ilp from '../lib/logic/ilp/index.ts'
import * as logic from '../lib/logic/index.ts'
import { key } from '../lib/random/index.ts'
import { failureFixture, type ObservableCase, simulationCase, solverCase } from '../lib/trace/index.ts'

const dilpTask: logic.DilpTask = {
  constants: ['a', 'b'],
  extensional: [{ name: 'edge', arity: 2, facts: [['a', 'b']] }],
  intensional: [{ name: 'path', arity: 2, templates: [{ maxBody: 1 }] }],
  examples: [{ predicate: 'path', args: ['a', 'b'], label: 1 }],
}
const fuzzy = () =>
  logic.fuzzyTheory({
    variables: {
      x: [
        [1, 0],
        [0, 1],
      ],
    },
    predicates: { p: logic.tablePredicate([2]) },
    axioms: [{ formula: 'all x. p(x)' }],
  })
const prover = () => logic.neuralTheoremProver({ facts: ['p(a,b)', 'p(b,c)'], rules: [] }, key(0))
const hinge = (constant: number) =>
  logic.hingeMrfAdmmAlgorithm(1, [{ weight: 1, constant, terms: [[0, 1]], squared: false }])
const coin = () => logic.groundMln({ domain: ['a'], formulas: [{ weight: Math.log(3), formula: 'p(a)' }] })
const pair = () => logic.groundMln({ domain: ['a', 'b'], formulas: [{ weight: 0, formula: 'e(X) -> q(X)' }] })
const worlds = [
  { 'e(a)': true, 'q(a)': true },
  { 'e(b)': true, 'q(b)': true },
]
const soft = (label: number) =>
  logic.softLogicWeightsAlgorithm(
    [{ weight: 1, rule: 'a(X) -> b(X)' }],
    ['x'],
    { 'a(x)': 1 },
    { labels: { 'b(x)': label } },
  )
const cnf = () =>
  logic.cnf([
    [1, 2],
    [-1, 3],
    [-3, -2],
    [1, -3],
  ])
const impossible = () =>
  logic.cnf([
    [1, 2],
    [1, -2],
    [-1, 2],
    [-1, -2],
  ])

const rules = 'parent(a, b). parent(b, c). anc(X, Y) :- parent(X, Y). anc(X, Z) :- parent(X, Y), anc(Y, Z).'
const coverings = {
  target: 'p',
  arity: 1,
  positive: [['a'], ['b']],
  negative: [['c']],
  background: { q: [['a'], ['b']] },
}

// A message that a run meets only on some inputs: a conflict, a restart, a bound, an exception.
const met = 'it reports only what this run meets: the other messages belong to other inputs'

const solvers: ObservableCase[] = [
  solverCase('diffIlpAlgorithm', () => logic.diffIlpAlgorithm(logic.diffIlp(dilpTask, key(0))), { steps: 30 }),
  solverCase('fuzzyTheoryAlgorithm', () => logic.fuzzyTheoryAlgorithm(fuzzy()), { steps: 30 }),
  solverCase(
    'ntpAlgorithm',
    () => {
      const ntp = prover()
      return logic.ntpAlgorithm(ntp, logic.ntpTrainingSet(ntp, key(1)))
    },
    { steps: 10 },
  ),
  solverCase('mlnPseudoLikelihoodAlgorithm', () => logic.mlnPseudoLikelihoodAlgorithm(pair(), worlds), { steps: 30 }),
  solverCase(
    'mlnPerceptronAlgorithm',
    () => logic.mlnPerceptronAlgorithm(pair(), worlds, { query: ['q'], expectation: 'exact' }),
    {
      steps: 10,
      skip: { 'R3.objective': 'a voted perceptron reports errors, not an objective it descends' },
    },
  ),
  solverCase('probLogEmAlgorithm', () =>
    logic.probLogEmAlgorithm({ facts: [[0.5, 'heads']], certain: [], rules: [] }, [
      [['heads', true]],
      [['heads', false]],
    ]),
  ),
  solverCase('hingeMrfAdmmAlgorithm', () => hinge(-0.5), {
    steps: 100,
    failure: failureFixture(() => hinge(Number.NaN)),
    skip: { 'R3.stop': 'it stops on the residuals of the splitting, which have no quantity (README 2.8)' },
  }),
  solverCase('softLogicWeightsAlgorithm', () => soft(1), {
    steps: 50,
    skip: { 'R3.objective': 'it reports an energy gap, which is not the whole penalised objective' },
  }),
  solverCase(
    'maxsatAlgorithm',
    () =>
      logic.maxsatAlgorithm({
        numVars: 2,
        hard: [[1, 2]],
        soft: [
          { clause: [-1], weight: 1 },
          { clause: [-2], weight: 2 },
        ],
      }),
    {
      steps: 50,
      skip: {
        'R3.objective': 'it reports only the best assignment so far, which has no quantity (README 2.8)',
        'R3.stop': 'it ends when the search tree is exhausted',
      },
    },
  ),
]

const procedures: ObservableCase[] = [
  simulationCase('foilAlgorithm:stuck', () => ilp.foilAlgorithm({ ...coverings, background: {} }), {
    steps: 30,
    skip: { 'R1.never-emitted': met },
  }),
  simulationCase(
    'metagolAlgorithm:failed',
    () =>
      ilp.metagolAlgorithm(
        { background: 'q(a, b).', predicates: ['q/2'], positive: ['p(b, a)'], negative: [], metarules: ['ident'] },
        { maxClauses: 1 },
      ),
    { steps: 40, skip: { 'R1.never-emitted': met } },
  ),
  simulationCase(
    'learnFromFailuresAlgorithm:failed',
    () =>
      ilp.learnFromFailuresAlgorithm({
        background: 'q(a).',
        head: 'p/1',
        body: ['q/1'],
        positive: ['p(b)'],
        negative: [],
      }),
    { steps: 40 },
  ),
  simulationCase(
    'resolutionAlgorithm:capped',
    () =>
      logic.resolutionAlgorithm(logic.clausalForm(logic.parseFol('p')), logic.clausalForm(logic.parseFol('-p')), {
        maxClauses: 1,
      }),
    { skip: { 'R1.never-emitted': met } },
  ),
  simulationCase('alcTableauAlgorithm', () => logic.alcTableauAlgorithm('some R A and all R not A'), { steps: 50 }),
  simulationCase('cdclAlgorithm', () => logic.cdclAlgorithm(cnf()), { steps: 50, skip: { 'R1.never-emitted': met } }),
  simulationCase('cdclAlgorithm:unsatisfiable', () => logic.cdclAlgorithm(impossible()), {
    steps: 50,
    skip: { 'R1.never-emitted': met },
  }),
  simulationCase('datalogAlgorithm', () => logic.datalogAlgorithm(logic.datalog(rules)), { steps: 20 }),
  simulationCase('datalogAlgorithm:capped', () => logic.datalogAlgorithm(logic.datalog(rules), { maxFacts: 3 }), {
    steps: 20,
  }),
  simulationCase('dpllAlgorithm', () => logic.dpllAlgorithm(cnf()), { steps: 50, skip: { 'R1.never-emitted': met } }),
  simulationCase('dpllAlgorithm:capped', () => logic.dpllAlgorithm(impossible(), { maxDecisions: 1 }), {
    steps: 50,
    skip: { 'R1.never-emitted': met },
  }),
  simulationCase('evidenceAlgorithm', () =>
    logic.evidenceAlgorithm(['a', 'b'], [logic.massFunction(['a', 'b'], [[['a'], 1]])]),
  ),
  simulationCase('groundedAlgorithm', () => logic.groundedAlgorithm(logic.framework(['a', 'b'], [['a', 'b']]))),
  simulationCase('mlnGibbsAlgorithm', () => logic.mlnGibbsAlgorithm(coin(), { burnIn: 2 }), { steps: 10 }),
  simulationCase('mlnMcSatAlgorithm', () => logic.mlnMcSatAlgorithm(coin(), { burnIn: 2, sampler: 'exact' }), {
    randomSteps: true,
    steps: 10,
  }),
  simulationCase('productionSystemAlgorithm', () =>
    logic.productionSystemAlgorithm([logic.productionRule('r', ['p'], { add: ['q'] })], ['p']),
  ),
  simulationCase('quineMcCluskeyAlgorithm', () =>
    logic.quineMcCluskeyAlgorithm(logic.parseFormula('(p & q) | (p & ~q) | (~p & q)'), { cover: 'greedy' }),
  ),
  simulationCase('resolutionAlgorithm', () =>
    logic.resolutionAlgorithm(logic.clausalForm(logic.parseFol('p')), logic.clausalForm(logic.parseFol('-p'))),
  ),
  simulationCase(
    'resolutionAlgorithm:saturated',
    () => logic.resolutionAlgorithm(logic.clausalForm(logic.parseFol('p')), logic.clausalForm(logic.parseFol('q'))),
    { skip: { 'R1.never-emitted': met } },
  ),
  simulationCase(
    'sampleSatAlgorithm',
    () =>
      logic.sampleSatAlgorithm(
        [
          [1, 2],
          [-1, -2],
        ],
        2,
        key(0),
      ),
    { steps: 1000 },
  ),
  simulationCase(
    'sampleSatAlgorithm:unsatisfiable',
    () => logic.sampleSatAlgorithm([[1], [-1]], 1, key(0), { maxFlips: 20 }),
    { steps: 100, skip: { 'R1.never-emitted': met } },
  ),
  simulationCase('sldAlgorithm', () => logic.sldAlgorithm(logic.consult('p(1). p(2).'), 'p(X)'), {
    steps: 20,
    skip: { 'R1.never-emitted': met },
  }),
  simulationCase('sldAlgorithm:error', () => logic.sldAlgorithm(logic.consult('p(X) :- Y is X + 1.'), 'p(Z)'), {
    steps: 20,
    skip: { 'R1.never-emitted': met },
  }),
  simulationCase(
    'stableModelsAlgorithm',
    () => logic.stableModelsAlgorithm(logic.normalProgram('a :- not b. b :- not a.')),
    {
      steps: 20,
    },
  ),
  simulationCase(
    'unificationAlgorithm',
    () => logic.unificationAlgorithm([{ left: logic.parseTerm('f(X, b)'), right: logic.parseTerm('f(a, Y)') }]),
    { skip: { 'R1.never-emitted': met } },
  ),
  simulationCase(
    'unificationAlgorithm:clash',
    () => logic.unificationAlgorithm([{ left: logic.parseTerm('f(a)'), right: logic.parseTerm('g(a)') }]),
    { skip: { 'R1.never-emitted': met } },
  ),
  simulationCase('unifyAlgorithm', () =>
    logic.unifyAlgorithm(logic.parseTerm('f(X, g(Y))'), logic.parseTerm('f(a, g(X))')),
  ),
  simulationCase('unifyAlgorithm:clash', () => logic.unifyAlgorithm(logic.parseTerm('f(a)'), logic.parseTerm('g(a)'))),
  // One model, which a random start is unlikely to be: the search has to flip its way there.
  simulationCase('walksatAlgorithm', () => logic.walksatAlgorithm(logic.cnf([[1], [2], [3], [4]])), {
    startOnly: true,
    steps: 100,
  }),
  simulationCase('walksatAlgorithm:unsatisfiable', () => logic.walksatAlgorithm(impossible(), { maxFlips: 10 }), {
    steps: 100,
    skip: {
      'R1.never-emitted': met,
      R14: 'its flips are random, but its last steps are forced: on an unsatisfiable formula every run ends at the flip cap with the same verdict, whatever it flipped',
    },
  }),
  simulationCase('candidateEliminationAlgorithm', () =>
    ilp.candidateEliminationAlgorithm(
      [
        { values: ['sunny', 'warm'], positive: true },
        { values: ['rainy', 'cold'], positive: false },
      ],
      [
        ['sunny', 'rainy'],
        ['warm', 'cold'],
      ],
    ),
  ),
  simulationCase(
    'findSAlgorithm',
    () =>
      ilp.findSAlgorithm([
        { values: ['sunny', 'warm'], positive: true },
        { values: ['sunny', 'cold'], positive: true },
      ]),
    { skip: { 'R1.never-emitted': met } },
  ),
  simulationCase('foilAlgorithm', () => ilp.foilAlgorithm(coverings), { steps: 30, skip: { 'R1.never-emitted': met } }),
  simulationCase(
    'learnFromFailuresAlgorithm',
    () =>
      ilp.learnFromFailuresAlgorithm({
        background: 'q(a).',
        head: 'p/1',
        body: ['q/1'],
        positive: ['p(a)'],
        negative: [],
      }),
    { steps: 30 },
  ),
  simulationCase(
    'metagolAlgorithm',
    () =>
      ilp.metagolAlgorithm({
        background: 'q(a, b).',
        predicates: ['q/2'],
        positive: ['p(a, b)'],
        negative: [],
        metarules: ['ident'],
      }),
    { steps: 30, skip: { 'R1.never-emitted': met } },
  ),
  simulationCase(
    'progolAlgorithm',
    () =>
      ilp.progolAlgorithm({
        background: 'q(a).',
        positive: ['p(a)'],
        negative: [],
        modeh: 'modeh(1, p(+t))',
        modeb: ['modeb(1, q(+t))'],
      }),
    { steps: 30 },
  ),
]

/** The cases, one per method or configuration. */
export const cases: readonly ObservableCase[] = [...solvers, ...procedures]

/** Exports with no case, and why: none of logic's indexed methods is left out. */
export const notCovered: Readonly<Record<string, string>> = {}
