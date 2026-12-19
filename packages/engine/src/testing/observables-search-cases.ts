/**
 * The table of the observability test of search: one row per indexed algorithm, one for each exported algorithm without
 * a tag, and one for each function that runs one of them in a single call. The problems are a walk on the integers, a
 * counting game, a three-region map to colour, four cities, short bit strings and a two-move planning problem; the
 * failures are scores that are not numbers. Not part of the public API: `lib/search/observables.test.ts` reads it, with
 * the exemptions beside it.
 */

import { vacuumWorld } from '../lib/problems/index.ts'
import * as search from '../lib/search/index.ts'
import { failureFixture, type ObservableCase, pathCase, solverCase } from '../lib/trace/index.ts'

const walk = {
  initial: 0,
  actions: (s: number) => (s < 6 ? [1, -1] : [-1]),
  result: (s: number, a: number) => Math.max(0, s + a),
  isGoal: (s: number) => s === 4,
  heuristic: (s: number) => Math.abs(4 - s),
}
const lost = { ...walk, heuristic: () => Number.NaN, stepCost: () => Number.NaN }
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
const broken = { ...game, utility: () => Number.NaN }
const dice = { ...game, isChance: () => false, outcomes: () => [] }
const map = () =>
  search.csp(['a', 'b', 'c'], { a: [1, 2, 3], b: [1, 2, 3], c: [1, 2, 3] }, search.allDifferent(['a', 'b', 'c']))
// The first value of `a` leads to a dead end, so the search conflicts, backtracks and then solves.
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
const flat = { ...hill, value: () => Number.NaN }
const ones = (bits: readonly number[]) => bits.reduce((s, x) => s + x, 0)
const square = (x: readonly number[]) => -x.reduce((a, v) => a + v * v, 0)
const patterns = {
  root: '',
  refine: (p: string) => (p.length < 3 ? [`${p}a`, `${p}b`] : []),
  quality: (p: string) => [...p].filter((c) => c === 'a').length,
}
const dull = { ...patterns, quality: () => Number.NaN }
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
const unfit = () => Number.NaN
const steps = {
  expand: (s: number, count: number) => Array.from({ length: count }, (_, i) => s * 10 + i),
  score: (s: number) => s,
  width: 2,
  branching: 2,
  depth: 3,
}

const finite = {
  'R3.objective': 'a finite procedure: it descends no objective',
  'R3.stop': 'it ends at a goal, a solution or an empty work list',
}
const budget = {
  'R3.objective': 'it reports the best and mean found, which have no quantity (README 2.8)',
  'R3.stop': 'it runs a set number of rounds',
}
const climbing = { 'R3.stop': 'it ends where no move improves, or at its step budget' }
const bestSoFar = { 'R3.objective': 'it reports only the best state so far, which has no quantity (README 2.8)' }
const bits = () => search.bitStrings(8)
const field = () => search.motionMaps.gap()
const lattice = () => search.motionGrid(search.motionMaps.gap(), { spacing: 10 })
// A wall across the map: no planner can get by it.
const walled = () =>
  search.obstacleMap({
    width: 20,
    height: 20,
    obstacles: [{ kind: 'rectangle', x: 9, y: 0, width: 2, height: 20 }],
    start: [2, 10],
    goal: [18, 10],
  })
const barred = () => search.motionGrid(walled(), { spacing: 2 })
const slippery = () => vacuumWorld({ slippery: true, erratic: false })
const sampling = {
  'R3.objective': 'it looks for a path by sampling: it descends no objective',
  'R3.stop': 'it stops on reaching the goal or when its samples are drawn',
}
// No path exists, so these end completed (the search's own outcome, not an interruption), with the reason said.
const stuck = (make: Parameters<typeof failureFixture>[0]) => failureFixture(make, ['completed'])

const algorithms: ObservableCase[] = [
  solverCase('breadthFirstSearchAlgorithm', () => search.breadthFirstSearchAlgorithm(walk), { skip: finite }),
  solverCase('depthFirstSearchAlgorithm', () => search.depthFirstSearchAlgorithm(walk), { skip: finite }),
  solverCase('uniformCostSearchAlgorithm', () => search.uniformCostSearchAlgorithm(walk), { skip: finite }),
  solverCase('depthLimitedSearchAlgorithm', () => search.depthLimitedSearchAlgorithm(walk, 5), { skip: finite }),
  solverCase('iterativeDeepeningSearchAlgorithm', () => search.iterativeDeepeningSearchAlgorithm(walk), {
    steps: 100,
    skip: finite,
  }),
  solverCase('bidirectionalSearchAlgorithm', () => search.bidirectionalSearchAlgorithm(twoEnds), { skip: finite }),
  solverCase('bestFirstSearchAlgorithm', () => search.bestFirstSearchAlgorithm(walk, (n) => n.depth), {
    skip: finite,
  }),
  solverCase('aStarSearchAlgorithm', () => search.aStarSearchAlgorithm(walk), {
    skip: finite,
    failure: failureFixture(() => search.aStarSearchAlgorithm(lost)),
  }),
  solverCase('idaStarSearchAlgorithm', () => search.idaStarSearchAlgorithm(walk), { steps: 100, skip: finite }),
  solverCase('recursiveBestFirstSearchAlgorithm', () => search.recursiveBestFirstSearchAlgorithm(walk), {
    steps: 100,
    skip: finite,
  }),
  solverCase('beamSearchAlgorithm', () => search.beamSearchAlgorithm(walk), { skip: finite }),
  solverCase('minimaxAlgorithm', () => search.minimaxAlgorithm(game, 0), {
    steps: 200,
    skip: finite,
    failure: failureFixture(() => search.minimaxAlgorithm(broken, 0)),
  }),
  solverCase('negamaxAlgorithm', () => search.negamaxAlgorithm(game, 0), { steps: 200, skip: finite }),
  solverCase('alphaBetaAlgorithm', () => search.alphaBetaAlgorithm(game, 0), { steps: 200, skip: finite }),
  solverCase('expectimaxAlgorithm', () => search.expectimaxAlgorithm(dice, 0), { steps: 200, skip: finite }),
  solverCase('mctsAlgorithm', () => search.mctsAlgorithm(game, 0), {
    randomSteps: true,
    skip: budget,
    failure: failureFixture(() => search.mctsAlgorithm(broken, 0)),
  }),
  solverCase('ac3Algorithm', () => search.ac3Algorithm(map()), { steps: 100, skip: finite }),
  solverCase('backtrackingAlgorithm', () => search.backtrackingAlgorithm(tight()), { steps: 100, skip: finite }),
  solverCase('minConflictsAlgorithm', () => search.minConflictsAlgorithm(map(), { initial: { a: 1, b: 1, c: 1 } }), {
    randomSteps: true,
    steps: 100,
    skip: finite,
  }),
  solverCase('hillClimbingAlgorithm', () => search.hillClimbingAlgorithm(hill), {
    skip: climbing,
    failure: failureFixture(() => search.hillClimbingAlgorithm(flat)),
  }),
  solverCase('randomRestartHillClimbingAlgorithm', () => search.randomRestartHillClimbingAlgorithm(hill), {
    steps: 5,
    skip: { ...climbing, ...bestSoFar },
    failure: failureFixture(() => search.randomRestartHillClimbingAlgorithm(flat)),
  }),
  solverCase('simulatedAnnealingAlgorithm', () => search.simulatedAnnealingAlgorithm(hill), {
    randomSteps: true,
    skip: climbing,
    failure: failureFixture(() => search.simulatedAnnealingAlgorithm(flat)),
  }),
  solverCase('lateAcceptanceAlgorithm', () => search.lateAcceptanceAlgorithm(hill), {
    randomSteps: true,
    skip: climbing,
    failure: failureFixture(() => search.lateAcceptanceAlgorithm(flat)),
  }),
  solverCase('tabuSearchAlgorithm', () => search.tabuSearchAlgorithm(hill), {
    skip: climbing,
    failure: failureFixture(() => search.tabuSearchAlgorithm(flat)),
  }),
  solverCase('localBeamSearchAlgorithm', () => search.localBeamSearchAlgorithm(hill), {
    skip: { ...climbing, ...bestSoFar },
    failure: failureFixture(() => search.localBeamSearchAlgorithm(flat)),
  }),
  solverCase('refinementBeamSearchAlgorithm', () => search.refinementBeamSearchAlgorithm(patterns), {
    skip: finite,
    failure: failureFixture(() => search.refinementBeamSearchAlgorithm(dull)),
  }),
  solverCase('refinementBestFirstAlgorithm', () => search.refinementBestFirstAlgorithm(patterns), {
    skip: finite,
    failure: failureFixture(() => search.refinementBestFirstAlgorithm(dull)),
  }),
  solverCase('refinementExhaustiveAlgorithm', () => search.refinementExhaustiveAlgorithm(patterns), {
    skip: finite,
    failure: failureFixture(() => search.refinementExhaustiveAlgorithm(dull)),
  }),
  solverCase('stepBeamSearchAlgorithm', () => search.stepBeamSearchAlgorithm(0, steps), {
    skip: finite,
    failure: failureFixture(() => search.stepBeamSearchAlgorithm(0, { ...steps, score: unfit })),
  }),
  solverCase('antColonyAlgorithm', () => search.antColonyAlgorithm(cities), { randomSteps: true, skip: budget }),
  solverCase('discreteParticleSwarmAlgorithm', () => search.discreteParticleSwarmAlgorithm(ones, 8), {
    randomSteps: true,
    skip: budget,
    failure: failureFixture(() => search.discreteParticleSwarmAlgorithm(unfit, 8)),
  }),
  solverCase('geneticAlgorithmAlgorithm', () => search.geneticAlgorithmAlgorithm(bits(), ones), {
    randomSteps: true,
    skip: budget,
    failure: failureFixture(() => search.geneticAlgorithmAlgorithm(bits(), unfit)),
  }),
  solverCase('evolutionStrategyAlgorithm', () => search.evolutionStrategyAlgorithm(square, [1, 1]), {
    randomSteps: true,
    skip: budget,
    failure: failureFixture(() => search.evolutionStrategyAlgorithm(unfit, [1, 1])),
  }),
  solverCase('geneticProgrammingAlgorithm', () => search.geneticProgrammingAlgorithm(functions, fit), {
    randomSteps: true,
    skip: budget,
    failure: failureFixture(() => search.geneticProgrammingAlgorithm(functions, unfit)),
  }),
  solverCase('mapElitesAlgorithm', () => search.mapElitesAlgorithm(numbers, grid), {
    skip: budget,
    failure: failureFixture(() => search.mapElitesAlgorithm({ ...numbers, fitness: unfit }, grid)),
  }),
  solverCase('noveltySearchAlgorithm', () => search.noveltySearchAlgorithm(behaviours), {
    skip: budget,
    failure: failureFixture(() => search.noveltySearchAlgorithm({ ...behaviours, behaviour: () => [Number.NaN] })),
  }),
  solverCase('neatAlgorithm', () => search.neatAlgorithm({ populationSize: 20 }), {
    randomSteps: true,
    steps: 5,
    skip: budget,
    failure: failureFixture(() => search.neatAlgorithm({ populationSize: 20, fitness: unfit })),
  }),
  solverCase('graphplanAlgorithm', () => search.graphplanAlgorithm(moves()), { skip: finite }),
  solverCase('htnPlanAlgorithm', () => search.htnPlanAlgorithm(chores, [], ['hello']), { skip: finite }),
  solverCase('rrtAlgorithm', () => search.rrtAlgorithm(field()), {
    randomSteps: true,
    steps: 2000,
    skip: sampling,
    failure: stuck(() => search.rrtAlgorithm(walled(), { maxSamples: 20 })),
  }),
  solverCase('rrtStarAlgorithm', () => search.rrtStarAlgorithm(field(), { maxSamples: 1000 }), {
    randomSteps: true,
    steps: 1000,
    skip: { 'R3.stop': sampling['R3.stop'] },
    failure: stuck(() => search.rrtStarAlgorithm(walled(), { maxSamples: 20 })),
  }),
  solverCase('prmAlgorithm', () => search.prmAlgorithm(field(), { maxSamples: 100 }), {
    randomSteps: true,
    steps: 100,
    skip: sampling,
    failure: stuck(() => search.prmAlgorithm(walled(), { maxSamples: 20 })),
  }),
  solverCase('thetaStarSearchAlgorithm', () => search.thetaStarSearchAlgorithm(lattice()), {
    steps: 200,
    skip: finite,
    failure: stuck(() => search.thetaStarSearchAlgorithm(barred())),
  }),
  solverCase('dStarLiteAlgorithm', () => search.dStarLiteAlgorithm(lattice()), {
    steps: 500,
    skip: finite,
    failure: stuck(() => search.dStarLiteAlgorithm(barred())),
  }),
  solverCase('lrtaStarAlgorithm', () => search.lrtaStarAlgorithm(lattice(), { maxTrials: 3 }), {
    steps: 500,
    skip: finite,
  }),
  solverCase('andOrSearchAlgorithm', () => search.andOrSearchAlgorithm(vacuumWorld()), {
    skip: finite,
    failure: stuck(() => search.andOrSearchAlgorithm(slippery())),
  }),
]

const calls: ObservableCase[] = [
  pathCase('breadthFirstSearch', (tracer, policy) => search.breadthFirstSearch(walk, { tracer, policy })),
  pathCase('depthFirstSearch', (tracer, policy) => search.depthFirstSearch(walk, { tracer, policy })),
  pathCase('uniformCostSearch', (tracer, policy) => search.uniformCostSearch(walk, { tracer, policy })),
  pathCase('depthLimitedSearch', (tracer, policy) => search.depthLimitedSearch(walk, 5, { tracer, policy })),
  pathCase('iterativeDeepeningSearch', (tracer, policy) => search.iterativeDeepeningSearch(walk, { tracer, policy })),
  pathCase('bidirectionalSearch', (tracer, policy) => search.bidirectionalSearch(twoEnds, { tracer, policy })),
  pathCase('bestFirstSearch', (tracer, policy) => search.bestFirstSearch(walk, (n) => n.depth, { tracer, policy })),
  pathCase('aStarSearch', (tracer, policy) => search.aStarSearch(walk, { tracer, policy })),
  pathCase('weightedAStarSearch', (tracer, policy) => search.weightedAStarSearch(walk, 2, { tracer, policy })),
  pathCase('greedyBestFirstSearch', (tracer, policy) => search.greedyBestFirstSearch(walk, { tracer, policy })),
  pathCase('idaStarSearch', (tracer, policy) => search.idaStarSearch(walk, { tracer, policy })),
  pathCase('recursiveBestFirstSearch', (tracer, policy) => search.recursiveBestFirstSearch(walk, { tracer, policy })),
  pathCase('beamSearch', (tracer, policy) => search.beamSearch(walk, { tracer, policy })),
  pathCase('minimax', (tracer, policy) => search.minimax(game, 0, { tracer, policy })),
  pathCase('negamax', (tracer, policy) => search.negamax(game, 0, { tracer, policy })),
  pathCase('alphaBeta', (tracer, policy) => search.alphaBeta(game, 0, { tracer, policy })),
  pathCase('expectimax', (tracer, policy) => search.expectimax(dice, 0, { tracer, policy })),
  pathCase('mcts', (tracer, policy) => search.mcts(game, 0, { tracer, policy, simulations: 20 })),
  pathCase('ac3', (tracer, policy) => search.ac3(map(), { tracer, policy })),
  pathCase('backtrackingSearch', (tracer, policy) => search.backtrackingSearch(tight(), { tracer, policy })),
  pathCase('minConflicts', (tracer, policy) =>
    search.minConflicts(map(), { initial: { a: 1, b: 1, c: 1 }, tracer, policy }),
  ),
  pathCase('hillClimbing', (tracer, policy) => search.hillClimbing(hill, { tracer, policy })),
  pathCase('randomRestartHillClimbing', (tracer, policy) =>
    search.randomRestartHillClimbing(hill, { restarts: 3, tracer, policy }),
  ),
  pathCase('simulatedAnnealing', (tracer, policy) => search.simulatedAnnealing(hill, { tracer, policy })),
  pathCase('lateAcceptance', (tracer, policy) => search.lateAcceptance(hill, { tracer, policy })),
  pathCase('tabuSearch', (tracer, policy) => search.tabuSearch(hill, { tracer, policy })),
  pathCase('localBeamSearch', (tracer, policy) => search.localBeamSearch(hill, { tracer, policy })),
  pathCase('refinementBestFirst', (tracer, policy) => search.refinementBestFirst(patterns, { tracer, policy })),
  pathCase('refinementBeamSearch', (tracer, policy) => search.refinementBeamSearch(patterns, { tracer, policy })),
  pathCase('refinementExhaustive', (tracer, policy) => search.refinementExhaustive(patterns, { tracer, policy })),
  pathCase('stepBeamSearch', (tracer, policy) => search.stepBeamSearch(0, { ...steps, tracer, policy })),
  pathCase('antColonyOptimization', (tracer, policy) =>
    search.antColonyOptimization(cities, { iterations: 10, tracer, policy }),
  ),
  pathCase('discreteParticleSwarm', (tracer, policy) =>
    search.discreteParticleSwarm(ones, 8, { iterations: 10, tracer, policy }),
  ),
  pathCase('geneticAlgorithm', (tracer, policy) =>
    search.geneticAlgorithm(bits(), ones, { generations: 10, tracer, policy }),
  ),
  pathCase('evolutionStrategy', (tracer, policy) =>
    search.evolutionStrategy(square, [1, 1], { generations: 10, tracer, policy }),
  ),
  pathCase('geneticProgramming', (tracer, policy) =>
    search.geneticProgramming(functions, fit, { generations: 5, tracer, policy }),
  ),
  pathCase('mapElites', (tracer, policy) => search.mapElites(numbers, { ...grid, iterations: 10, tracer, policy })),
  pathCase('noveltySearch', (tracer, policy) => search.noveltySearch(behaviours, { generations: 5, tracer, policy })),
  pathCase('graphplan', (tracer, policy) => search.graphplan(moves(), { tracer, policy })),
  pathCase('htnPlan', (tracer, policy) => search.htnPlan(chores, [], ['hello'], { tracer, policy })),
  pathCase('forwardPlan', (tracer, policy) => search.forwardPlan(moves(), { tracer, policy })),
  pathCase('regressionPlan', (tracer, policy) => search.regressionPlan(moves(), { tracer, policy })),
  pathCase('partialOrderPlan', (tracer, policy) => search.partialOrderPlan(moves(), { tracer, policy })),
  pathCase('rrt', (tracer, policy) => search.rrt(field(), { tracer, policy })),
  pathCase('rrtStar', (tracer, policy) => search.rrtStar(field(), { maxSamples: 200, tracer, policy })),
  pathCase('prm', (tracer, policy) => search.prm(field(), { maxSamples: 100, tracer, policy })),
  pathCase('thetaStarSearch', (tracer, policy) => search.thetaStarSearch(lattice(), { tracer, policy })),
  pathCase('dStarLite', (tracer, policy) => search.dStarLite(lattice(), { tracer, policy })),
  pathCase('lrtaStar', (tracer, policy) => search.lrtaStar(lattice(), { maxTrials: 3, tracer, policy })),
  pathCase('andOrSearch', (tracer, policy) => search.andOrSearch(vacuumWorld(), { tracer, policy })),
]

/** One case per indexed algorithm of search, and one per function that runs one in a single call. */
export const cases: readonly ObservableCase[] = [...algorithms, ...calls]

/** Indexed entries of search without a case, each with the reason. */
export const notCovered: Readonly<Record<string, string>> = {}
