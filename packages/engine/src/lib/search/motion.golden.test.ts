import { describe, expect, it } from 'vitest'
import { loadFixture } from '../../testing/golden.ts'
import { key } from '../random/index.ts'
import { aStarSearch, motionGrid, obstacleMap, prm, rrt, rrtStar, thetaStarSearch } from './index.ts'

type Box = readonly [number, number, number, number]

describe('motion planning against the exact shortest path (visibility graph, NetworkX)', () => {
  for (const c of loadFixture('search/motion').cases) {
    it(c.name, () => {
      const map = obstacleMap({
        width: c.params['width'] as number,
        height: c.params['height'] as number,
        obstacles: (c.params['obstacles'] as Box[]).map(([x, y, width, height]) => ({
          kind: 'rectangle' as const,
          x,
          y,
          width,
          height,
        })),
        start: c.params['start'] as [number, number],
        goal: c.params['goal'] as [number, number],
      })
      const optimum = (c.output as { data: number[] }).data[0] as number
      const least = optimum * (1 - c.rtol)

      // Grid search: A* keeps to the eight directions, Theta* cuts the corners.
      const grid = motionGrid(map, { spacing: 2 })
      const eight = aStarSearch(grid)
      const any = thetaStarSearch(grid)
      expect(any.status).toBe('solved')
      expect(any.cost).toBeGreaterThanOrEqual(least)
      expect(any.cost).toBeLessThanOrEqual(eight.cost + 1e-9)
      expect(any.cost).toBeLessThan(optimum * 1.05)
      expect(eight.cost).toBeLessThan(optimum * 1.15)

      // Sampling planners: RRT finds a path, RRT* and PRM one near the shortest. RRT* is only optimal as the samples
      // grow: on these maps 6000 are enough for it to have found the shortest route's side of every obstacle.
      const first = rrt(map, { key: key(0) })
      const refined = rrtStar(map, { key: key(0), maxSamples: 6000 })
      const roadmap = prm(map, { key: key(0), maxSamples: 600 })
      for (const r of [first, refined, roadmap]) {
        expect(r.status).toBe('solved')
        expect(r.cost).toBeGreaterThanOrEqual(least)
        for (let i = 1; i < r.path.length; i++) {
          expect(map.freeSegment(r.path[i - 1] as [number, number], r.path[i] as [number, number])).toBe(true)
        }
      }
      expect(refined.cost).toBeLessThan(optimum * 1.06)
      expect(roadmap.cost).toBeLessThan(optimum * 1.25)
      expect(refined.cost).toBeLessThan(first.cost)
    })
  }
})
