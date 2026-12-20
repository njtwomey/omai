import { describe, expect, it } from 'vitest'
import { graph } from '../graph/index.ts'
import { recorder } from '../trace/index.ts'
import { ac3, backtrackingSearch, binaryConstraint, csp } from './csp.ts'
import { aStarSearch } from './informed.ts'
import { hillClimbing } from './local.ts'
import { motionMaps } from './motion.ts'
import { graphProblem } from './problem.ts'
import { rrt, rrtStar } from './rrt.ts'

// The end-status rule: a search's own outcomes end converged (a goal, a local optimum) or completed with the reason (an
// exhausted space, an infeasible problem, a budget); 'stopped' is only for a run stopped from outside.
const endOf = (rec: ReturnType<typeof recorder>) => rec.run().events.findLast((e) => e.type === 'end')

describe('how a search ends', () => {
  const g = graph(
    [
      [0, 1, 1],
      [1, 2, 1],
      [3, 0, 1],
    ],
    { directed: true },
  )

  it('ends completed, with the reason, when the space is exhausted or the budget is spent', () => {
    const exhausted = recorder()
    expect(aStarSearch(graphProblem(g, 0, 3), { tracer: exhausted }).status).toBe('failure')
    expect(endOf(exhausted)).toMatchObject({
      status: 'completed',
      reason: 'the search space is exhausted and no goal was found',
    })
    const budget = recorder()
    expect(aStarSearch(graphProblem(g, 0, 2), { maxExpansions: 1, tracer: budget }).status).toBe('budget')
    expect(endOf(budget)).toMatchObject({
      status: 'completed',
      reason: 'maximum number of node expansions (1) reached',
    })
  })

  it('ends converged at a local optimum, its own stop test, with the reason', () => {
    const rec = recorder()
    const p = { initial: 0, neighbours: (x: number) => [x - 1, x + 1], value: (x: number) => -Math.abs(x - 3) }
    expect(hillClimbing(p, { tracer: rec }).state).toBe(3)
    expect(endOf(rec)).toMatchObject({ status: 'converged', reason: 'no move improves on the current state' })
  })

  it('ends RRT converged at its goal test, saying the path is the first found; RRT* completed on its budget', () => {
    // RRT's own stop test is the goal test, as for depth-first and greedy search: met, it ends converged, and the
    // reason says the path is the first one found, not the shortest (13 to 43% longer on the gap map).
    const plain = recorder()
    expect(rrt(motionMaps.gap(), { maxSamples: 2000, tracer: plain }).status).toBe('solved')
    expect(endOf(plain)).toMatchObject({
      status: 'converged',
      reason: 'the tree reached the goal: the path is the first one found, not the shortest',
    })
    const star = recorder()
    expect(rrtStar(motionMaps.gap(), { maxSamples: 300, tracer: star }).status).toBe('solved')
    expect(endOf(star)).toMatchObject({ status: 'completed', reason: 'all 300 samples drawn' })
  })

  it('ends completed, with the reason, on a problem with no solution', () => {
    const p = csp(['a', 'b'], { a: [1], b: [1] }, [binaryConstraint<number>('a', 'b', (x, y) => x !== y)])
    const search = recorder()
    backtrackingSearch(p, { tracer: search })
    expect(endOf(search)).toMatchObject({ status: 'completed', reason: 'no assignment satisfies every constraint' })
    const arcs = recorder()
    ac3(p, { tracer: arcs })
    expect(endOf(arcs)).toMatchObject({
      status: 'completed',
      reason: 'a domain is empty: the constraints cannot all be met',
    })
  })
})
