// The observability cases of `worlds`: the maze generators and the cave automaton, as algorithms and as one-call
// forms. Both are constructions on a discrete map, so they are simulations: there is no objective to descend.

import { key } from '../lib/random/index.ts'
import { type ObservableCase, pathCase, simulationCase } from '../lib/trace/index.ts'
import { cave, caveAlgorithm, generateMaze, type MazeAlgorithmName, mazeAlgorithm } from '../lib/worlds/index.ts'

const mazes: readonly MazeAlgorithmName[] = [
  'backtracker',
  'prim',
  'kruskal',
  'wilson',
  'aldousBroder',
  'eller',
  'binaryTree',
  'sidewinder',
  'division',
]

// The generators whose later steps still draw on the case's small grid: a fork on another seed carves another maze.
const randomMazes: readonly MazeAlgorithmName[] = ['prim', 'wilson', 'aldousBroder', 'eller', 'sidewinder', 'division']

// The generators whose randomness is at the start on the case's small grid: the steps carve what the start drew.
const startMazes: readonly MazeAlgorithmName[] = ['backtracker', 'kruskal']

export const cases: readonly ObservableCase[] = [
  // The cave's randomness is its first fill; the automaton's steps are deterministic.
  simulationCase('caveAlgorithm', () => caveAlgorithm({ rows: 10, cols: 12 }), { steps: 8, startOnly: true }),
  ...mazes.map((algorithm) =>
    simulationCase(
      algorithm === 'backtracker' ? 'mazeAlgorithm' : `mazeAlgorithm:${algorithm}`,
      () => mazeAlgorithm({ rows: 4, cols: 4, algorithm }),
      {
        steps: 2000,
        ...(randomMazes.includes(algorithm) ? { randomSteps: true } : {}),
        ...(startMazes.includes(algorithm) ? { startOnly: true } : {}),
      },
    ),
  ),
  pathCase('cave', (tracer, policy) => cave(key(2), { rows: 10, cols: 12, tracer, policy })),
  pathCase('generateMaze', (tracer, policy) => generateMaze(key(0), { rows: 4, cols: 4, tracer, policy })),
]

export const notCovered: Readonly<Record<string, string>> = {}
