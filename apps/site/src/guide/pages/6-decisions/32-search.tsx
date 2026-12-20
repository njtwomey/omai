import { gridProblem } from 'omai-engine/problems'
import { key } from 'omai-engine/random'
import type { Scene } from 'omai-engine/scene' // hide
import { aStarSearch } from 'omai-engine/search'
import { generateMaze } from 'omai-engine/worlds'
import { worldView } from 'omai-render/gym'
import type { ColourMode } from 'omai-render/theme' // hide
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Search',
  lede: 'Finding a path, a plan or a solution by exploring states in a chosen order.',
  body: [
    'A search problem has states, actions that lead from one state to another with a cost, a start and a test for the goal. `omai-engine/problems` builds them (grid worlds, puzzles, routes, planning domains), and `omai-engine/search` explores them: breadth-first, depth-first and uniform-cost search, greedy best-first and A* with a heuristic, IDA*, bidirectional search, local search (hill climbing, simulated annealing, beam search), constraint satisfaction, and classical planning. Each can record its search tree, so the order of exploration can be drawn.',
    'Below, a maze is carved by the recursive backtracker and A* finds the shortest way from the start (S) to the far corner, guided by the distance left to the goal.',
  ],
  reading: [
    'The lighter cells are the ones A* reached; the line is the path it returned. A* leaves a large part of the maze unexplored, because the heuristic tells it those cells cannot lead to a shorter path.',
  ],
  api: ['search', 'problems', 'worlds'],
  examples: ['search/maze', 'search/motion-planning'],
  next: [
    'Swap `aStarSearch` for `breadthFirstSearch` and count the cells it reaches.',
    'Carve the maze with another `algorithm` (`prim`, `kruskal`) and compare the shapes.',
    'Use `greedyBestFirstSearch`: it is fast, but is its path still the shortest?',
  ],
}

// region
export function scene(_mode: ColourMode): Scene {
  const maze = generateMaze(key(3), { rows: 15, cols: 21, algorithm: 'backtracker' })
  const problem = gridProblem(maze)
  const found = aStarSearch(problem, { recordTree: true })
  // The cells A* reached, each once, in the order it reached them.
  const reached = [...new Set((found.tree ?? []).map((node) => node.state))]
  return worldView(maze, { cell: 22, explored: reached, path: [...found.path] })
}
// endregion
