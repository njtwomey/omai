import { describe, expect, it } from 'vitest'
import { Generator, key } from '../random/index.ts'
import { iterate } from '../trace/index.ts'
import {
  aStarSearch,
  type DStarLiteState,
  dStarLite,
  dStarLiteAlgorithm,
  lrtaStar,
  lrtaStarAlgorithm,
  type MotionGrid,
  motionGrid,
  motionMaps,
  type Obstacle,
  obstacleMap,
  type SearchProblem,
} from './index.ts'

/** The problem of going from where the robot stands to the goal by what it believes: A* on it is the truth. */
function believedProblem(grid: MotionGrid, s: DStarLiteState<number>): SearchProblem<number, number> {
  const from = s.position
  return {
    initial: from,
    actions: (u) => grid.neighbours(u).filter((v) => Number.isFinite(s.believed(u, v))),
    result: (_u, v) => v,
    stepCost: (u, _a, v) => s.believed(u, v),
    isGoal: (u) => u === grid.goal,
    heuristic: (u) => grid.distance(u, grid.goal),
    key: (u) => u,
  }
}

function boxes(seed: number): MotionGrid {
  const draws = new Generator(key(seed))
  const obstacles: Obstacle[] = []
  for (let i = 0; i < 14; i++) {
    const [x = 0, y = 0, w = 0, h = 0] = draws.uniform([4]).data
    obstacles.push({ kind: 'rectangle', x: 10 + 70 * x, y: 70 * y, width: 4 + 16 * w, height: 4 + 30 * h })
  }
  const map = obstacleMap({ width: 100, height: 100, obstacles, start: [2, 50], goal: [98, 50] })
  return motionGrid(map, { spacing: 4 })
}

describe('D* Lite', () => {
  const grids = [
    ...Object.values(motionMaps).map((make) => motionGrid(make(), { spacing: 5 })),
    ...[0, 1, 2, 3, 4, 5].map(boxes),
  ]

  it('keeps the cheapest way by what it believes, and expands less than A* from scratch each time', () => {
    let incremental = 0
    let scratch = 0
    for (const grid of grids) {
      let plans = -1
      let last: DStarLiteState<number> | undefined
      for (const { state } of iterate(dStarLiteAlgorithm(grid), { maxSteps: 100_000 })) {
        last = state
        if (state.status !== 'running' || !state.settled()) continue
        const truth = aStarSearch(believedProblem(grid, state))
        const through = grid.neighbours(state.position).map((v) => state.believed(state.position, v) + state.value(v))
        expect(Math.min(...through)).toBeCloseTo(truth.cost, 9)
        // A search from scratch is needed for the first plan and after each change the robot senses.
        if (state.replans !== plans) {
          plans = state.replans
          scratch += truth.stats.expanded
        }
      }
      expect(last?.status).toBe('arrived')
      incremental += last?.expanded ?? 0
    }
    expect(incremental).toBeLessThan(scratch)
  })

  it('walks only edges that are free, and never less than the shortest path', () => {
    for (const grid of grids) {
      const walk = dStarLite(grid)
      expect(walk.status).toBe('arrived')
      for (let i = 1; i < walk.travelled.length; i++) {
        expect(grid.lineOfSight(walk.travelled[i - 1] ?? 0, walk.travelled[i] ?? 0)).toBe(true)
      }
      expect(walk.cost).toBeGreaterThanOrEqual(aStarSearch(grid).cost - 1e-9)
    }
  })

  it('walks the shortest path outright when it senses the whole map', () => {
    const grid = motionGrid(motionMaps.trap(), { spacing: 5 })
    const walk = dStarLite(grid, { range: 40 })
    expect(walk.cost).toBeCloseTo(aStarSearch(grid).cost, 9)
    expect(walk.replans).toBe(0)
  })

  it('gives up when no way is left', () => {
    const map = obstacleMap({
      width: 20,
      height: 20,
      obstacles: [{ kind: 'rectangle', x: 9, y: 0, width: 2, height: 20 }],
      start: [2, 10],
      goal: [18, 10],
    })
    expect(dStarLite(motionGrid(map, { spacing: 2 })).status).toBe('failure')
    expect(() => dStarLite(motionGrid(map), { range: -1 })).toThrow()
  })
})

describe('LRTA*', () => {
  it('learns the shortest path, raising its estimate of the start to the optimum', () => {
    for (const make of Object.values(motionMaps)) {
      const grid = motionGrid(make(), { spacing: 10 })
      const truth = aStarSearch(grid)
      const learnt = lrtaStar(grid)
      expect(learnt.status).toBe('converged')
      expect(learnt.cost).toBeCloseTo(truth.cost, 9)
      expect(learnt.estimate(grid.start)).toBeCloseTo(truth.cost, 9)
      expect(learnt.trials).toBe(learnt.trialCosts.length)
      expect(learnt.trialCosts[0]).toBeGreaterThanOrEqual(learnt.cost - 1e-9)
    }
  })

  it('never lowers an estimate', () => {
    const grid = motionGrid(motionMaps.trap(), { spacing: 10 })
    let before = 0
    for (const { state } of iterate(lrtaStarAlgorithm(grid), { maxSteps: 100_000 })) {
      const now = state.estimate(grid.start)
      expect(now).toBeGreaterThanOrEqual(before - 1e-9)
      before = now
    }
  })

  it('stops at its budgets', () => {
    const grid = motionGrid(motionMaps.trap(), { spacing: 5 })
    const two = lrtaStar(grid, { maxTrials: 2 })
    expect([two.status, two.trials]).toEqual(['budget', 2])
    expect(lrtaStar(grid, { maxMoves: 3 }).moves).toBe(3)
    expect(() => lrtaStar(grid, { maxTrials: 0 })).toThrow()
  })
})
