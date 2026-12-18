import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { vacuumWorld } from '../problems/index.ts'
import { alphaBetaChannels, gameSearchChannels, mctsChannels } from './adversarial.ts'
import { ac3Channels, backtrackingChannels, minConflictsChannels } from './csp.ts'
import { geneticChannels } from './evolutionary/genetic.ts'
import { neatChannels } from './evolutionary/neat.ts'
import { geneticProgrammingChannels } from './evolutionary/programming.ts'
import { mapElitesChannels, noveltySearchChannels } from './evolutionary/quality-diversity.ts'
import * as search from './index.ts'
import { idaStarSearchChannels, searchChannels } from './informed.ts'
import {
  localBeamSearchChannels,
  localSearchChannels,
  randomRestartHillClimbingChannels,
  simulatedAnnealingChannels,
} from './local.ts'
import { graphplanChannels } from './planning/graphplan.ts'
import { htnPlanChannels } from './planning/htn.ts'
import { refinementChannels } from './refinement.ts'
import { stepBeamSearchChannels } from './step-beam.ts'
import { antColonyChannels, discreteParticleSwarmChannels } from './swarm.ts'
import { breadthFirstSearchChannels, depthLimitedSearchChannels } from './uninformed.ts'

// With no heuristic, the nodes of an uninformed search have no estimate: their `h` is null.
const blindWalk = {
  initial: 0,
  actions: (s: number) => (s < 6 ? [1, -1] : [-1]),
  result: (s: number, a: number) => Math.max(0, s + a),
  isGoal: (s: number) => s === 4,
}
const walk = { ...blindWalk, heuristic: (s: number) => Math.abs(4 - s) }
const twoEnds = { ...walk, goal: 4 }
const game = {
  initial: 0,
  player: (s: number) => (s % 2 === 0 ? 'A' : 'B'),
  actions: (s: number) => (s >= 4 ? [] : [1, 2]),
  result: (s: number, a: number) => s + a,
  isTerminal: (s: number) => s >= 4,
  utility: (s: number, player: string) => (s === 4 ? (player === 'A' ? 1 : -1) : 0),
  key: (s: number) => s,
}
const dice = { ...game, isChance: () => false, outcomes: () => [] }
const map = () =>
  search.csp(['a', 'b', 'c'], { a: [1, 2, 3], b: [1, 2, 3], c: [1, 2, 3] }, search.allDifferent(['a', 'b', 'c']))
const tight = () => search.csp(['a', 'b', 'c'], { a: [1, 2], b: [2, 3], c: [1] }, search.allDifferent(['a', 'b', 'c']))
const cities = [
  [0, 2, 9, 4],
  [2, 0, 6, 3],
  [9, 6, 0, 1],
  [4, 3, 1, 0],
]
const hill = {
  initial: 0,
  random: () => 0,
  neighbours: (x: number) => [x - 1, x + 1],
  value: (x: number) => -((x - 3) ** 2),
}
const ones = (bits: readonly number[]) => bits.reduce((s, x) => s + x, 0)
const square = (x: readonly number[]) => -x.reduce((a, v) => a + v * v, 0)
const patterns = {
  root: '',
  refine: (p: string) => (p.length < 3 ? [`${p}a`, `${p}b`] : []),
  quality: (p: string) => [...p].filter((c) => c === 'a').length,
}
const numbers = {
  random: () => 0,
  mutate: (_key: unknown, x: number) => (x + 1) % 4,
  fitness: (x: number) => x,
  descriptor: (x: number) => [x / 4],
}
const grid = { bins: [4], bounds: [[0, 1]] } as const
const behaviours = { random: () => 0, mutate: (_key: unknown, x: number) => x + 1, behaviour: (x: number) => [x] }
const moves = () =>
  search.strips(
    ['at-a'],
    ['at-c'],
    [
      { name: 'go-b', pre: ['at-a'], add: ['at-b'], del: ['at-a'] },
      { name: 'go-c', pre: ['at-b'], add: ['at-c'], del: ['at-b'] },
    ],
  )
const chores = {
  actions: [{ name: 'wave', pre: [], add: ['waved'], del: [] }],
  methods: [{ name: 'greet', task: 'hello', pre: [], subtasks: ['wave'] }],
}
const functions = { functions: search.arithmeticPrimitives(), variables: ['x'] }
const fit = search.regressionFitness(functions.functions, [{ x: 1 }, { x: 2 }, { x: 3 }], [2, 4, 6])
const steps = {
  expand: (s: number, count: number) => Array.from({ length: count }, (_, i) => s * 10 + i),
  score: (s: number) => s,
  width: 2,
  branching: 2,
  depth: 3,
}
const bits = () => search.bitStrings(8)
const field = () => search.motionMaps.gap()
const lattice = () => search.motionGrid(search.motionMaps.gap(), { spacing: 10 })

describeAlgorithmChannels([
  algorithmRow(() => search.minimaxAlgorithm(game, 0), gameSearchChannels, 60),
  algorithmRow(() => search.expectimaxAlgorithm(dice, 0), gameSearchChannels, 60),
  algorithmRow(() => search.alphaBetaAlgorithm(game, 0), alphaBetaChannels, 60),
  algorithmRow(() => search.negamaxAlgorithm(game, 0), alphaBetaChannels, 60),
  algorithmRow(() => search.mctsAlgorithm(game, 0), mctsChannels, 30),
  algorithmRow(() => search.ac3Algorithm(map()), ac3Channels, 60),
  algorithmRow(() => search.backtrackingAlgorithm(tight()), backtrackingChannels, 60),
  algorithmRow(() => search.minConflictsAlgorithm(map(), { initial: { a: 1, b: 1, c: 1 } }), minConflictsChannels, 60),
  algorithmRow(() => search.bestFirstSearchAlgorithm(walk, (n) => n.depth), searchChannels, 30),
  algorithmRow(() => search.aStarSearchAlgorithm(walk), searchChannels, 30),
  algorithmRow(() => search.recursiveBestFirstSearchAlgorithm(walk), searchChannels, 60),
  algorithmRow(() => search.beamSearchAlgorithm(walk), searchChannels, 30),
  algorithmRow(() => search.idaStarSearchAlgorithm(walk), idaStarSearchChannels, 60),
  algorithmRow(() => search.hillClimbingAlgorithm(hill), localSearchChannels, 30),
  algorithmRow(() => search.tabuSearchAlgorithm(hill), localSearchChannels, 30),
  algorithmRow(() => search.lateAcceptanceAlgorithm(hill), localSearchChannels, 30),
  algorithmRow(() => search.randomRestartHillClimbingAlgorithm(hill), randomRestartHillClimbingChannels, 5),
  algorithmRow(() => search.simulatedAnnealingAlgorithm(hill), simulatedAnnealingChannels, 30),
  algorithmRow(() => search.localBeamSearchAlgorithm(hill), localBeamSearchChannels, 30),
  algorithmRow(() => search.refinementExhaustiveAlgorithm(patterns), refinementChannels, 30),
  algorithmRow(() => search.refinementBestFirstAlgorithm(patterns), refinementChannels, 30),
  algorithmRow(() => search.refinementBeamSearchAlgorithm(patterns), refinementChannels, 30),
  algorithmRow(() => search.stepBeamSearchAlgorithm(0, steps), stepBeamSearchChannels, 30),
  algorithmRow(() => search.antColonyAlgorithm(cities), antColonyChannels, 30),
  algorithmRow(() => search.discreteParticleSwarmAlgorithm(ones, 8), discreteParticleSwarmChannels, 30),
  algorithmRow(() => search.breadthFirstSearchAlgorithm(walk), breadthFirstSearchChannels, 30, [
    () => search.breadthFirstSearchAlgorithm(blindWalk),
  ]),
  algorithmRow(() => search.depthFirstSearchAlgorithm(walk), breadthFirstSearchChannels, 30),
  algorithmRow(() => search.uniformCostSearchAlgorithm(walk), breadthFirstSearchChannels, 30),
  algorithmRow(() => search.bidirectionalSearchAlgorithm(twoEnds), breadthFirstSearchChannels, 30),
  algorithmRow(() => search.depthLimitedSearchAlgorithm(walk, 5), depthLimitedSearchChannels, 30),
  algorithmRow(() => search.iterativeDeepeningSearchAlgorithm(walk), depthLimitedSearchChannels, 60),
  algorithmRow(() => search.geneticAlgorithmAlgorithm(bits(), ones), geneticChannels, 30),
  algorithmRow(() => search.evolutionStrategyAlgorithm(square, [1, 1]), geneticChannels, 30),
  algorithmRow(() => search.neatAlgorithm({ populationSize: 20 }), neatChannels, 5),
  algorithmRow(() => search.geneticProgrammingAlgorithm(functions, fit), geneticProgrammingChannels, 30),
  algorithmRow(() => search.mapElitesAlgorithm(numbers, grid), mapElitesChannels, 30),
  algorithmRow(() => search.noveltySearchAlgorithm(behaviours), noveltySearchChannels, 30),
  algorithmRow(() => search.graphplanAlgorithm(moves()), graphplanChannels, 30),
  algorithmRow(() => search.htnPlanAlgorithm(chores, [], ['hello']), htnPlanChannels, 30),
  algorithmRow(() => search.rrtAlgorithm(field()), search.rrtChannels, 3000),
  algorithmRow(() => search.rrtStarAlgorithm(field(), { maxSamples: 1000 }), search.rrtStarChannels, 1000),
  algorithmRow(() => search.prmAlgorithm(field(), { maxSamples: 200 }), search.prmChannels, 200),
  algorithmRow(() => search.thetaStarSearchAlgorithm(lattice()), searchChannels, 200),
  algorithmRow(() => search.dStarLiteAlgorithm(lattice()), search.dStarLiteChannels, 500),
  algorithmRow(() => search.lrtaStarAlgorithm(lattice(), { maxTrials: 3 }), search.lrtaStarChannels, 500),
  algorithmRow(() => search.andOrSearchAlgorithm(vacuumWorld()), search.andOrChannels, 30),
])
