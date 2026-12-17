import { describe, expect, it } from 'vitest'
import { iterate } from '../trace/index.ts'
import {
  aStarSearch,
  motionGrid,
  motionMaps,
  motionScene,
  obstacleMap,
  prm,
  prmAlgorithm,
  routeLength,
  rrt,
  rrtAlgorithm,
  rrtStar,
  thetaStarSearch,
} from './index.ts'

describe('obstacle maps', () => {
  const map = obstacleMap({
    width: 10,
    height: 10,
    obstacles: [
      { kind: 'rectangle', x: 4, y: 0, width: 2, height: 6 },
      { kind: 'disc', x: 2, y: 8, radius: 1 },
      {
        kind: 'polygon',
        points: [
          [7, 7],
          [9, 7],
          [8, 9],
        ],
      },
    ],
    start: [1, 1],
    goal: [9, 1],
  })

  it('tests points and segments against every kind of obstacle and the sides of the map', () => {
    expect(map.free([5, 3])).toBe(false)
    expect(map.free([2, 8])).toBe(false)
    expect(map.free([8, 7.5])).toBe(false)
    expect(map.free([4, 3])).toBe(false)
    expect(map.free([3.9, 3])).toBe(true)
    expect(map.free([11, 3])).toBe(false)
    expect(map.freeSegment([1, 8], [3.5, 8])).toBe(false)
    expect(map.freeSegment([8, 6], [8, 10])).toBe(false)
    expect(map.freeSegment([1, 6.5], [9, 6.5])).toBe(true)
    expect(map.freeSegment([3, 3], [7, 3])).toBe(false)
  })

  it('keeps a disc robot its radius from everything', () => {
    const wide = obstacleMap({ width: 10, height: 10, radius: 0.5, start: [1, 1], goal: [9, 9] })
    expect(wide.free([0.4, 5])).toBe(false)
    expect(wide.free([0.5, 5])).toBe(true)
    const near = obstacleMap({
      width: 10,
      height: 10,
      radius: 1,
      obstacles: [{ kind: 'rectangle', x: 4, y: 4, width: 2, height: 2 }],
      start: [1, 1],
      goal: [9, 9],
    })
    expect(near.free([3.2, 5])).toBe(false)
    expect(near.free([2.9, 5])).toBe(true)
  })

  it('rejects a start in an obstacle and shapes that are not shapes', () => {
    const blocked = { kind: 'disc', x: 1, y: 1, radius: 1 } as const
    expect(() => obstacleMap({ width: 5, height: 5, obstacles: [blocked], start: [1, 1], goal: [4, 4] })).toThrow(
      /start/,
    )
    const line = {
      kind: 'polygon',
      points: [
        [0, 0],
        [1, 1],
      ],
    } as const
    expect(() => obstacleMap({ width: 5, height: 5, obstacles: [line], start: [1, 2], goal: [4, 4] })).toThrow(/three/)
    expect(() => obstacleMap({ width: 0, height: 5, start: [1, 1], goal: [2, 2] })).toThrow()
  })

  it('has named maps whose start and goal are free and not in sight of each other, but for the open one', () => {
    for (const [name, make] of Object.entries(motionMaps)) {
      const m = make()
      expect(m.freeSegment(m.start, m.goal)).toBe(name === 'open')
    }
  })

  it('draws what a planner has', () => {
    const m = motionMaps.clutter()
    const bare = motionScene(m)
    const tree = rrt(m).tree
    const drawn = motionScene(m, {
      tree,
      path: [m.start, m.goal],
      sample: [1, 1],
      robot: [2, 2],
      visited: [[3, 3]],
      roadmap: { points: [m.start, m.goal], edges: [[0, 1]] },
    })
    expect(drawn.children.length).toBeGreaterThan(bare.children.length + tree.points.length)
  })
})

describe('sampling planners', () => {
  it('grow a collision-free path step by step on every named map', () => {
    for (const make of Object.values(motionMaps)) {
      const map = make()
      const steps = [...iterate(rrtAlgorithm(map), { seed: 1, maxSteps: 100_000 })]
      const last = steps.at(-1)?.state
      expect(last?.path.length).toBeGreaterThan(1)
      const nodes = steps.map((s) => s.state.tree.points.length)
      expect(nodes).toEqual([...nodes].sort((a, b) => a - b))
      const route = last?.path ?? []
      for (let i = 1; i < route.length; i++) expect(map.freeSegment(route[i - 1] ?? [], route[i] ?? [])).toBe(true)
      expect(last?.cost).toBeCloseTo(routeLength(route), 9)
    }
  })

  it('give the same plan for the same key', () => {
    const map = motionMaps.clutter()
    expect(rrt(map, { seed: 7 }).path).toEqual(rrt(map, { seed: 7 }).path)
    expect(prm(map, { seed: 7 }).path).toEqual(prm(map, { seed: 7 }).path)
  })

  it('report failure when no path can exist', () => {
    const walled = obstacleMap({
      width: 10,
      height: 10,
      obstacles: [{ kind: 'rectangle', x: 4, y: 0, width: 2, height: 10 }],
      start: [1, 5],
      goal: [9, 5],
    })
    for (const r of [rrt(walled, { maxSamples: 200 }), rrtStar(walled, { maxSamples: 200 }), prm(walled)]) {
      expect(r.status).toBe('failure')
      expect(r.path).toEqual([])
      expect(r.cost).toBe(Number.POSITIVE_INFINITY)
    }
  })

  it('stops the roadmap once the start reaches the goal, when asked', () => {
    const map = motionMaps.gap()
    const early = prm(map, { stopWhenConnected: true })
    expect(early.status).toBe('solved')
    expect(early.samples).toBeLessThan(prm(map).samples)
    const steps = [...iterate(prmAlgorithm(map), { seed: 0, maxSteps: 100_000 })]
    const costs = steps.flatMap((s) => (s.state.connected ? [s.state.cost] : []))
    expect(costs).toEqual([...costs].sort((a, b) => b - a))
  })

  it('rejects budgets and step sizes that are not positive', () => {
    expect(() => rrt(motionMaps.open(), { maxSamples: -1 })).toThrow()
    expect(() => rrt(motionMaps.open(), { stepSize: -1 })).toThrow()
    expect(() => rrt(motionMaps.open(), { goalBias: 2 })).toThrow()
    expect(() => prm(motionMaps.open(), { neighbours: 0 })).toThrow()
  })
})

describe('any-angle search', () => {
  it('walks straight where eight directions cannot', () => {
    const open = obstacleMap({ width: 10, height: 10, start: [0, 0], goal: [10, 4] })
    const grid = motionGrid(open, { spacing: 1 })
    const any = thetaStarSearch(grid)
    expect(any.cost).toBeCloseTo(Math.hypot(10, 4), 9)
    expect(any.path).toHaveLength(2)
    expect(aStarSearch(grid).cost).toBeGreaterThan(any.cost)
  })

  it('is never longer than A* on the same lattice, with every leg in sight', () => {
    for (const make of Object.values(motionMaps)) {
      const grid = motionGrid(make(), { spacing: 5 })
      const any = thetaStarSearch(grid)
      expect(any.status).toBe('solved')
      expect(any.cost).toBeLessThanOrEqual(aStarSearch(grid).cost + 1e-9)
      for (let i = 1; i < any.path.length; i++) {
        expect(grid.lineOfSight(any.path[i - 1] ?? 0, any.path[i] ?? 0)).toBe(true)
      }
    }
  })
})
