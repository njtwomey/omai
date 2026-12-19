import { arange, toFlat } from 'omai-engine/tensor'
import { heatmapSpec } from 'omai-render/charts'
import { figure, linkStore } from 'omai-render/figure'
import { FigureFrame, SpecChart, useColourMode, useLinkState } from 'omai-render/react'
import { figureClock } from 'omai-render/spec'
import { type ReactNode, useMemo } from 'react'
import type { Recipe } from '../../recipe.ts'

export const recipe: Recipe = {
  title: 'Select a range on a colour bar',
  question: 'How do I pick out the values of a field between two levels, and read a cell by hovering it?',
  explain:
    "`heatmapSpec` builds a heatmap as a figure spec. Drawn by `SpecChart`, a drag along its colour bar selects a range of values: the store's `colourRange` holds it, the field dims the values outside it and the bar marks it with a handle at each end; a click on the bar clears it. Every figure on the store whose fields use the same colour scale dims with it. `cellText` gives each cell its hover text. Toy data: a smooth bump on a 20 by 30 grid.",
}

const ROWS = toFlat(arange(20))
const COLS = toFlat(arange(30))
const Z = ROWS.map((r) => COLS.map((c) => Math.exp(-((c - 18) ** 2) / 60 - (r - 8) ** 2 / 30) + (0.3 * c) / 30))

export default function ColourBarSelectionRecipe(): ReactNode {
  const mode = useColourMode()
  const link = useMemo(() => linkStore(), [])
  const state = useLinkState(link)
  const fig = useMemo(() => figure({ width: 460, aspect: 1.4, mode }), [mode])
  const clock = useMemo(
    () =>
      figureClock(0, () =>
        heatmapSpec(
          Z,
          { label: 'height', cellText: (v, r, c) => `row ${r}, column ${c}\nheight ${v.toFixed(3)}` },
          { figure: fig, title: 'drag along the colour bar' },
        ),
      ),
    [fig],
  )
  const range = state.colourRange?.range
  return (
    <div className="flex flex-col gap-3">
      <FigureFrame figure={fig} filename="colour-bar-selection" title="Heatmap">
        <SpecChart clock={clock} link={link} />
      </FigureFrame>
      <p className="text-sm text-muted">
        selected {range === undefined ? 'nothing (drag along the bar)' : range.map((v) => v.toFixed(2)).join(' to ')}
      </p>
    </div>
  )
}
