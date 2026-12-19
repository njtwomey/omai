import { describe, expect, it } from 'vitest'
import { fitPolygons, pathPolygons } from './_symbol.ts'

describe('pathPolygons', () => {
  it('reads absolute and relative moves and lines into one polygon per subpath', () => {
    expect(pathPolygons('path://M0,0L10,0L10,10Z')).toEqual([
      [
        [0, 0],
        [10, 0],
        [10, 10],
      ],
    ])
    expect(pathPolygons('M0 0 l10 0 v10 h-10 z M20 20 L30 30')).toEqual([
      [
        [0, 0],
        [10, 0],
        [10, 10],
        [0, 10],
      ],
      [
        [20, 20],
        [30, 30],
      ],
    ])
  })

  it('flattens curves to short segments ending at the curve end', () => {
    const [poly] = pathPolygons('M0,0C0,10 10,10 10,0Q5,-5 0,0')
    expect(poly?.length).toBe(1 + 8 + 8)
    expect(poly?.[8]).toEqual([10, 0])
    // The cubic's middle sits at three quarters of its controls' height.
    expect(poly?.[4]?.[1]).toBeCloseTo(7.5, 12)
  })
})

describe('fitPolygons', () => {
  it('centres the polygons on the origin in a box of the size, keeping the aspect', () => {
    const [poly] = fitPolygons(pathPolygons('M0,0L20,0L20,10L0,10Z'), 10)
    const xs = (poly ?? []).map((p) => p[0])
    const ys = (poly ?? []).map((p) => p[1])
    expect([Math.min(...xs), Math.max(...xs)]).toEqual([-5, 5])
    expect([Math.min(...ys), Math.max(...ys)]).toEqual([-2.5, 2.5])
  })
})
