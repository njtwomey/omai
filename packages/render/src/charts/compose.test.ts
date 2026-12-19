import { describe, expect, it } from 'vitest'
import { figure, plotArea } from '../figure/figure.ts'
import { gridSpec, layoutGrid, withMarginals } from '../figure/grid.ts'
import { pareto } from './bars.ts'
import { type Panel, subplotRects, subplots } from './compose.ts'
import { lines } from './lines.ts'
import { heatmap } from './matrices.ts'

const field = [
  [0, 1, 2],
  [1, 2, 3],
]

describe('colour bars in a grid of panels', () => {
  const fig = figure({ width: 720, height: 320 })

  it('keeps the bar of a panel out of the panel beside it', () => {
    const grid = gridSpec(1, 2, { wspace: 40 })
    const panels: Record<string, Panel> = {
      r0c0: { layers: [heatmap(field, { label: 'a' })] },
      r0c1: { layers: [heatmap(field, { label: 'b' })] },
    }
    const rects = subplotRects(grid, panels, fig)
    const o = subplots(grid, panels, { figure: fig }) as unknown as { visualMap: { left: number }[] }
    const left = rects['r0c0']
    const right = rects['r0c1']
    if (left === undefined || right === undefined) throw new Error('no rects')
    // The left panel's bar, with the room its label takes, ends before the right panel starts.
    const bar = o.visualMap[0]?.left ?? 0
    expect(bar).toBeGreaterThan(left.x + left.width)
    expect(bar + 64 - 12).toBeLessThanOrEqual(right.x)
  })

  it('narrows every panel of a column alike, so the column stays aligned', () => {
    const panels: Record<string, Panel> = {
      main: { layers: [heatmap(field)] },
      top: { layers: [lines([{ y: [1, 2] }])] },
      right: { layers: [lines([{ y: [1, 2] }])] },
    }
    const rects = subplotRects(withMarginals(), panels, fig)
    expect(rects['top']?.x).toBe(rects['main']?.x)
    expect(rects['top']?.width).toBe(rects['main']?.width)
    // The right marginal stays clear of the main panel's bar.
    const o = subplots(withMarginals(), panels, { figure: fig }) as unknown as { visualMap: { left: number }[] }
    expect((o.visualMap[0]?.left ?? 0) + 64 - 12).toBeLessThanOrEqual(rects['right']?.x ?? 0)
  })

  it('leaves a grid without colour bars as it was', () => {
    const grid = gridSpec(1, 2)
    const rects = subplotRects(grid, { r0c0: { layers: [lines([{ y: [1, 2] }])] } }, fig)
    expect(rects).toEqual(layoutGrid(grid, plotArea(fig)))
  })
})

describe('a secondary axis in a grid of panels', () => {
  it('takes the room of its labels out of the cell, as a single chart does, so they stay on the figure', () => {
    const fig = figure({ width: 860, height: 374 })
    const grid = gridSpec(1, 2, { wspace: 90 })
    const plain = layoutGrid(grid, plotArea(fig))
    const rects = subplotRects(grid, { r0c1: { layers: pareto(['a', 'b'], [3, 1]) } }, fig)
    expect(rects['r0c1']?.width).toBe((plain['r0c1']?.width ?? 0) - 40)
    expect(rects['r0c0']).toEqual(plain['r0c0'])
  })
})
