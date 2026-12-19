import { expect } from 'vitest'
import { learnGolden } from '../../testing/learn.ts'
import { graph } from '../graph/index.ts'
import { aStarSearch, idaStarSearch, recursiveBestFirstSearch } from './informed.ts'
import { graphProblem } from './problem.ts'
import { bidirectionalSearch, breadthFirstSearch, uniformCostSearch } from './uninformed.ts'

learnGolden('path search over a random digraph against NetworkX', 'search/problem', {
  paths: (_inputs, p) => {
    const n = p['n'] as number
    const g = graph(p['edges'] as [number, number, number][], { directed: true, nodes: n })
    const targets = p['targets'] as number[]
    // IDA* raises its bound by the least excess each round, so real weights cost it many rounds: a larger budget.
    const cost = (search: typeof uniformCostSearch): number[] =>
      targets.map((t) => {
        const r = search(graphProblem(g, 0, t), { maxExpansions: 2_000_000 })
        expect(r.status).toBe('solved')
        return r.cost
      })
    const hops = (search: typeof breadthFirstSearch): number[] =>
      targets.map((t) => search(graphProblem(g, 0, t)).depth)
    // Every cost search reaches Dijkstra's cost, bidirectional search included (it meets in the middle on the weights).
    const least = cost(uniformCostSearch)
    for (const other of [aStarSearch, idaStarSearch, recursiveBestFirstSearch, bidirectionalSearch]) {
      for (const [i, c] of cost(other as typeof uniformCostSearch).entries())
        expect(c).toBeCloseTo(least[i] as number, 9)
    }
    // A target that cannot be reached ends in failure.
    for (const t of p['unreachable'] as number[])
      expect(uniformCostSearch(graphProblem(g, 0, t)).status).toBe('failure')
    return { cost: least, hops: hops(breadthFirstSearch) }
  },
})
