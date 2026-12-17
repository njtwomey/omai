/**
 * Any-angle path search: Theta* (Nash, Daniel, Koenig and Felner, 2007). A* over a grid whose paths are not tied to
 * the grid's edges: when a vertex's grandparent can see it, it takes the grandparent as its parent, so paths turn only
 * at the corners of obstacles and come out shorter than A*'s on the same graph. `motionGrid` gives the problem.
 */

import type { Algorithm } from '../trace/index.ts'
import { type BestFirstOptions, bestFirstEngine } from './_best-first.ts'
import { runSearch } from './_engine.ts'
import type { SearchChannels } from './informed.ts'
import { childNode, type SearchNode, type SearchProblem, type SearchResult, type SearchState } from './problem.ts'

/** A search problem whose states have positions: which see each other, and how far apart they are. */
export interface AnyAngleProblem<S, A> extends SearchProblem<S, A> {
  /** Whether one can go straight from `a` to `b`, however far apart. */
  lineOfSight(a: S, b: S): boolean
  /** The straight-line distance, the cost of going straight. */
  distance(a: S, b: S): number
}

/**
 * Theta* as a traced algorithm: A* whose successors take the expanded vertex's parent as their own when it has a line of
 * sight to them. It writes what A* writes (`searchChannels`); in the result's path consecutive states need not be
 * neighbours.
 *
 * @param problem - The problem (its heuristic should be the straight-line distance).
 * @param options - Tie-breaking, the expansion budget, tree recording and tracing.
 * @returns The algorithm.
 * @concept informed-search
 * @index algorithm Theta*, any-angle A* over a grid.
 * @reference Nash et al. (2007), Theta*: any-angle path planning on grids.
 * @example
 * ```ts
 * import { motionGrid, motionMaps, thetaStarSearchAlgorithm } from 'omai-engine/search'
 * thetaStarSearchAlgorithm(motionGrid(motionMaps.gap())).name // => 'theta-star'
 * ```
 */
export function thetaStarSearchAlgorithm<S, A>(
  problem: AnyAngleProblem<S, A>,
  options: BestFirstOptions<S> = {},
): Algorithm<SearchState<S, A>, keyof SearchChannels> {
  const h = (s: S): number => problem.heuristic?.(s) ?? 0
  const child = (node: SearchNode<S, A>, action: A): SearchNode<S, A> => {
    const near = childNode(problem, node, action)
    const over = node.parent
    if (over === null || !problem.lineOfSight(over.state, near.state)) return near
    const pathCost = over.pathCost + problem.distance(over.state, near.state)
    return pathCost <= near.pathCost ? { ...near, parent: over, pathCost, depth: over.depth + 1 } : near
  }
  return bestFirstEngine(
    'theta-star',
    problem,
    (n) => n.pathCost + h(n.state),
    options,
    { graph: options.graph ?? true },
    child,
  )
}

/**
 * Theta*: a short any-angle path (see {@link thetaStarSearchAlgorithm}). It is not always the shortest path of the
 * plane, but is usually within a fraction of a percent of it, and never longer than the grid path it could have taken.
 *
 * @param problem - The problem.
 * @param options - Tie-breaking, the expansion budget, tree recording and tracing.
 * @returns The result.
 * @concept informed-search
 * @index function Any-angle shortest path on a grid with Theta*.
 * @example
 * ```ts
 * import { aStarSearch, motionGrid, motionMaps, thetaStarSearch } from 'omai-engine/search'
 * const grid = motionGrid(motionMaps.gap())
 * thetaStarSearch(grid).cost < aStarSearch(grid).cost // => true
 * ```
 */
export function thetaStarSearch<S, A>(
  problem: AnyAngleProblem<S, A>,
  options: BestFirstOptions<S> = {},
): SearchResult<S, A> {
  return runSearch(thetaStarSearchAlgorithm(problem, options) as Parameters<typeof runSearch<S, A>>[0], options)
}
