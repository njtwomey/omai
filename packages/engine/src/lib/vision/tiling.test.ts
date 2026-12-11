import { describe, expect, it } from 'vitest'
import { anyResolutionGrid } from './tiling.ts'

const TILE = 448

describe('anyResolutionGrid', () => {
  it('takes the grid of the image shape: wide, tall and square images', () => {
    const grid = (w: number, h: number, maxTiles = 12) => anyResolutionGrid(w, h, { tile: TILE, maxTiles })
    expect([grid(2 * TILE, TILE).cols, grid(2 * TILE, TILE).rows]).toEqual([2, 1])
    expect([grid(3 * TILE, TILE).cols, grid(3 * TILE, TILE).rows]).toEqual([3, 1])
    expect([grid(TILE, 2 * TILE).cols, grid(TILE, 2 * TILE).rows]).toEqual([1, 2])
    expect([grid(4 * TILE, 3 * TILE).cols, grid(4 * TILE, 3 * TILE).rows]).toEqual([4, 3])
    expect(grid(5000, 40, 6).rows).toBe(1)
    expect(grid(5000, 40, 6).cols).toBe(6)
    // One tile at most: always a single tile.
    const single = grid(900, 300, 1)
    expect([single.cols, single.rows, single.crops, single.views]).toEqual([1, 1, 1, 1])
  })

  it('breaks a tie of aspect ratio towards the largest grid the image covers more than half of', () => {
    // A square image of side s ties every square grid; m x m wins for the largest m with m^2 tile^2 / 2 < s^2.
    for (const side of [200, 448, 500, 640, 700, 896, 1100, 1344, 2000, 5000]) {
      for (const maxTiles of [4, 9, 12]) {
        const g = anyResolutionGrid(side, side, { tile: TILE, maxTiles })
        let want = 1
        for (let m = 1; m * m <= maxTiles; m++) if (0.5 * TILE * TILE * m * m < side * side) want = m
        expect([g.cols, g.rows], `side ${side}, at most ${maxTiles}`).toEqual([want, want])
      }
    }
  })

  it('has no other grid strictly closer in aspect ratio, over many shapes', () => {
    for (let w = 100; w <= 4000; w += 330) {
      for (let h = 100; h <= 3000; h += 410) {
        for (const [minTiles, maxTiles] of [
          [1, 6],
          [1, 12],
          [4, 9],
        ] as const) {
          const g = anyResolutionGrid(w, h, { tile: TILE, maxTiles, minTiles })
          expect(g.crops).toBeGreaterThanOrEqual(minTiles)
          expect(g.crops).toBeLessThanOrEqual(maxTiles)
          const gap = Math.abs(w / h - g.cols / g.rows)
          for (let cols = 1; cols <= maxTiles; cols++)
            for (let rows = 1; rows <= maxTiles; rows++) {
              if (cols * rows < minTiles || cols * rows > maxTiles) continue
              expect(Math.abs(w / h - cols / rows)).toBeGreaterThanOrEqual(gap - 1e-12)
            }
        }
      }
    }
  })

  it('lists crops that cover the resized image once, row by row, and adds a thumbnail only for several crops', () => {
    const g = anyResolutionGrid(1500, 900, { tile: 100, maxTiles: 8, thumbnail: true })
    // 1500 / 900 = 1.67: with at most 8 tiles, 3 x 2 (1.5) is the closest (5 x 3 would be exact but has 15 tiles).
    expect([g.cols, g.rows]).toEqual([3, 2])
    expect(g.resized).toEqual([g.cols * 100, g.rows * 100])
    expect(g.boxes.length).toBe(g.crops)
    const covered = g.boxes.reduce((a, [l, t, r, b]) => a + (r - l) * (b - t), 0)
    expect(covered).toBe(g.resized[0] * g.resized[1])
    expect(g.boxes[0]).toEqual([0, 0, 100, 100])
    expect(g.boxes[1]).toEqual([100, 0, 200, 100])
    expect(g.boxes[3]).toEqual([0, 100, 100, 200])
    expect(g.boxes[g.crops - 1]).toEqual([(g.cols - 1) * 100, (g.rows - 1) * 100, g.cols * 100, g.rows * 100])
    expect(g.thumbnail).toBe(true)
    expect(g.views).toBe(g.crops + 1)
    expect(anyResolutionGrid(1500, 900, { tile: 100, maxTiles: 8 }).thumbnail).toBe(false)
    const one = anyResolutionGrid(90, 90, { tile: 100, maxTiles: 8, thumbnail: true })
    expect([one.crops, one.thumbnail, one.views]).toEqual([1, false, 1])
  })

  it('refuses sizes and counts it cannot use', () => {
    expect(() => anyResolutionGrid(0, 10, { tile: 8, maxTiles: 4 })).toThrow(/must be positive/)
    expect(() => anyResolutionGrid(10, 10, { tile: 0, maxTiles: 4 })).toThrow(/must be positive/)
    expect(() => anyResolutionGrid(10, 10, { tile: 8, maxTiles: 0 })).toThrow(/1 <= minTiles <= maxTiles/)
    expect(() => anyResolutionGrid(10, 10, { tile: 8, maxTiles: 4, minTiles: 5 })).toThrow(/1 <= minTiles <= maxTiles/)
    expect(() => anyResolutionGrid(10, 10, { tile: 8, maxTiles: 2.5 })).toThrow(/integer tile counts/)
  })
})
