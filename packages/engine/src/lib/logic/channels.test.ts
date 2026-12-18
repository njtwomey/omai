import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { key } from '../random/index.ts'
import { stableModelsChannels } from './answer-sets.ts'
import { groundedChannels } from './argumentation.ts'
import { datalogChannels } from './datalog.ts'
import { alcTableauChannels } from './description.ts'
import { diffIlpChannels } from './diff-ilp.ts'
import { resolutionChannels } from './first-order.ts'
import { fuzzyTheoryChannels } from './fuzzy-logic.ts'
import { hingeMrfAdmmChannels } from './hinge-mrf.ts'
import { foilChannels } from './ilp/foil.ts'
import * as ilp from './ilp/index.ts'
import { learnFromFailuresChannels, metagolChannels } from './ilp/meta-interpretive.ts'
import { progolChannels } from './ilp/progol.ts'
import { candidateEliminationChannels } from './ilp/version-spaces.ts'
import * as logic from './index.ts'
import { mlnSamplerChannels, sampleSatChannels } from './markov-logic.ts'
import { maxsatChannels } from './maxsat.ts'
import { mlnPerceptronChannels, mlnPseudoLikelihoodChannels } from './mln-learning.ts'
import { ntpChannels } from './neural-theorem-prover.ts'
import { probLogEmChannels } from './problog.ts'
import { productionSystemChannels } from './production.ts'
import { quineMcCluskeyChannels } from './propositional.ts'
import { sldChannels } from './resolution.ts'
import { cdclChannels, dpllChannels, walksatChannels } from './sat.ts'
import { softLogicWeightsChannels } from './soft-logic.ts'
import { evidenceChannels } from './uncertain.ts'
import { unificationChannels, unifyChannels } from './unify.ts'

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
const pigeons = () =>
  logic.cnf([
    [1, 2],
    [3, 4],
    [5, 6],
    [-1, -3],
    [-1, -5],
    [-3, -5],
    [-2, -4],
    [-2, -6],
    [-4, -6],
    [1, 7],
  ])

describeAlgorithmChannels([
  algorithmRow(
    () => logic.stableModelsAlgorithm(logic.normalProgram('a :- not b. b :- not a.')),
    stableModelsChannels,
    20,
  ),
  algorithmRow(() => logic.groundedAlgorithm(logic.framework(['a', 'b'], [['a', 'b']])), groundedChannels, 30),
  algorithmRow(() => logic.datalogAlgorithm(logic.datalog(rules)), datalogChannels, 20),
  algorithmRow(() => logic.alcTableauAlgorithm('some R A and all R not A'), alcTableauChannels, 50),
  algorithmRow(() => logic.diffIlpAlgorithm(logic.diffIlp(dilpTask, key(0))), diffIlpChannels, 30),
  algorithmRow(
    () =>
      logic.resolutionAlgorithm(logic.clausalForm(logic.parseFol('p')), logic.clausalForm(logic.parseFol('-p')), {
        maxClauses: 1,
      }),
    resolutionChannels,
    30,
    [() => logic.resolutionAlgorithm(logic.clausalForm(logic.parseFol('p')), logic.clausalForm(logic.parseFol('-p')))],
  ),
  algorithmRow(() => logic.fuzzyTheoryAlgorithm(fuzzy()), fuzzyTheoryChannels, 30),
  algorithmRow(() => hinge(-0.5), hingeMrfAdmmChannels, 60),
  algorithmRow(
    () =>
      logic.sampleSatAlgorithm(
        [
          [1, 2],
          [-1, -2],
        ],
        2,
        key(0),
      ),
    sampleSatChannels,
    60,
  ),
  algorithmRow(() => logic.mlnGibbsAlgorithm(coin(), { burnIn: 2 }), mlnSamplerChannels, 10),
  algorithmRow(() => logic.mlnMcSatAlgorithm(coin(), { burnIn: 2, sampler: 'exact' }), mlnSamplerChannels, 10),
  algorithmRow(
    () =>
      logic.maxsatAlgorithm({
        numVars: 2,
        hard: [[1, 2]],
        soft: [
          { clause: [-1], weight: 1 },
          { clause: [-2], weight: 2 },
        ],
      }),
    maxsatChannels,
    50,
  ),
  algorithmRow(() => logic.mlnPseudoLikelihoodAlgorithm(pair(), worlds), mlnPseudoLikelihoodChannels, 30),
  algorithmRow(
    () => logic.mlnPerceptronAlgorithm(pair(), worlds, { query: ['q'], expectation: 'exact' }),
    mlnPerceptronChannels,
    10,
  ),
  algorithmRow(
    () => {
      const ntp = prover()
      return logic.ntpAlgorithm(ntp, logic.ntpTrainingSet(ntp, key(1)))
    },
    ntpChannels,
    10,
  ),
  algorithmRow(
    () =>
      logic.probLogEmAlgorithm({ facts: [[0.5, 'heads']], certain: [], rules: [] }, [
        [['heads', true]],
        [['heads', false]],
      ]),
    probLogEmChannels,
    30,
  ),
  algorithmRow(
    () => logic.productionSystemAlgorithm([logic.productionRule('r', ['p'], { add: ['q'] })], ['p']),
    productionSystemChannels,
    30,
  ),
  algorithmRow(
    () => logic.quineMcCluskeyAlgorithm(logic.parseFormula('(p & q) | (p & ~q) | (~p & q)'), { cover: 'greedy' }),
    quineMcCluskeyChannels,
    30,
  ),
  algorithmRow(() => logic.sldAlgorithm(logic.consult('p(1). p(2).'), 'p(X)'), sldChannels, 40, [
    () => logic.sldAlgorithm(logic.consult('p(X) :- Y is X + 1.'), 'p(Z)'),
    () => logic.sldAlgorithm(logic.consult('p(1). p(2). q(X) :- p(X), !, X > 1.'), 'q(Y)'),
    () => logic.sldAlgorithm(logic.consult('nat(0). nat(s(X)) :- nat(X).'), 'nat(X), fail', { maxDepth: 3 }),
  ]),
  algorithmRow(() => logic.dpllAlgorithm(cnf()), dpllChannels, 60, [() => logic.dpllAlgorithm(pigeons())]),
  algorithmRow(() => logic.cdclAlgorithm(cnf()), cdclChannels, 60, [
    () => logic.cdclAlgorithm(impossible()),
    () => logic.cdclAlgorithm(pigeons(), { restartBase: 1 }),
  ]),
  algorithmRow(() => logic.walksatAlgorithm(logic.cnf([[1], [2], [3], [4]])), walksatChannels, 60),
  algorithmRow(() => soft(1), softLogicWeightsChannels, 50),
  algorithmRow(
    () => logic.evidenceAlgorithm(['a', 'b'], [logic.massFunction(['a', 'b'], [[['a'], 1]])]),
    evidenceChannels,
    30,
  ),
  algorithmRow(
    () => logic.unifyAlgorithm(logic.parseTerm('f(X, g(Y))'), logic.parseTerm('f(a, g(X))')),
    unifyChannels,
    30,
  ),
  algorithmRow(
    () => logic.unificationAlgorithm([{ left: logic.parseTerm('f(X, b)'), right: logic.parseTerm('f(a, Y)') }]),
    unificationChannels,
    30,
    [() => logic.unificationAlgorithm([{ left: logic.parseTerm('f(X, g(X))'), right: logic.parseTerm('f(a, Y)') }])],
  ),
  algorithmRow(() => ilp.foilAlgorithm({ ...coverings, background: {} }), foilChannels, 30, [
    () => ilp.foilAlgorithm(coverings),
  ]),
  algorithmRow(
    () =>
      ilp.metagolAlgorithm(
        { background: 'q(a, b).', predicates: ['q/2'], positive: ['p(b, a)'], negative: [], metarules: ['ident'] },
        { maxClauses: 1 },
      ),
    metagolChannels,
    40,
    [
      () =>
        ilp.metagolAlgorithm({
          background: 'q(a, b).',
          predicates: ['q/2'],
          positive: ['p(a, b)'],
          negative: [],
          metarules: ['ident'],
        }),
    ],
  ),
  algorithmRow(
    () =>
      ilp.learnFromFailuresAlgorithm({
        background: 'q(a).',
        head: 'p/1',
        body: ['q/1'],
        positive: ['p(b)'],
        negative: [],
      }),
    learnFromFailuresChannels,
    40,
  ),
  algorithmRow(
    () =>
      ilp.progolAlgorithm({
        background: 'q(a).',
        positive: ['p(a)'],
        negative: [],
        modeh: 'modeh(1, p(+t))',
        modeb: ['modeb(1, q(+t))'],
      }),
    progolChannels,
    30,
  ),
  algorithmRow(
    () =>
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
    candidateEliminationChannels,
    30,
    [
      // A negative first: the specific boundary still matches nothing, its values all null.
      () =>
        ilp.candidateEliminationAlgorithm(
          [
            { values: ['rainy', 'cold'], positive: false },
            { values: ['sunny', 'warm'], positive: true },
          ],
          [
            ['sunny', 'rainy'],
            ['warm', 'cold'],
          ],
        ),
    ],
  ),
])
