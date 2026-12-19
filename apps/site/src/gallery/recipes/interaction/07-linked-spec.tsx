import { circle, scene, text } from 'omai-engine/scene'
import { arange, toFlat } from 'omai-engine/tensor'
import { barChart } from 'omai-render/charts'
import { figure, linkStore } from 'omai-render/figure'
import { Chart, FigureFrame, SceneView, SpecChart, useColourMode, useLinkState } from 'omai-render/react'
import { figureClock, figureSpec, pointMark } from 'omai-render/spec'
import { type ReactNode, useMemo } from 'react'
import type { Recipe } from '../../recipe.ts'

export const recipe: Recipe = {
  title: 'One link store for every figure',
  question: 'How do a chart, a figure spec and a scene share hover, selection, brush and zoom?',
  explain:
    "A `linkStore` holds what is hovered, selected, brushed and zoomed, and `Chart`, `SpecChart` and `SceneView` read and write it themselves (`link`). Data are named by id: the points carry `ids`, the scene nodes and the bars the same names, so hovering one marks it in every figure, and a click selects it. On the figure spec, drag to brush, scroll to zoom (double click resets), and the tooltip lists the marks under the pointer with each point's own text. Toy data: five named items.",
}

const NAMES = ['a', 'b', 'c', 'd', 'e']
const VALUES = toFlat(arange(5)).map((k) => 2 + ((k * 7) % 5))

export default function LinkedSpecRecipe(): ReactNode {
  const mode = useColourMode()
  const link = useMemo(() => linkStore(), [])
  const state = useLinkState(link)
  const clock = useMemo(
    () =>
      figureClock(0, () =>
        figureSpec({
          figure: figure({ width: 380, aspect: 1.3, mode }),
          title: 'items',
          scales: { x: { kind: 'linear', domain: [-0.5, 4.5] }, y: { kind: 'linear', domain: [0, 8] } },
          panels: [
            {
              id: 'p',
              marks: [
                pointMark({
                  x: toFlat(arange(5)),
                  y: VALUES,
                  ids: NAMES,
                  size: 12,
                  tooltip: NAMES.map((n, k) => `item ${n}: ${VALUES[k]}`),
                }),
              ],
            },
          ],
        }),
      ),
    [mode],
  )
  const bars = useMemo(
    () => barChart(NAMES, VALUES, { mode, figure: figure({ width: 320, aspect: 1.4, mode }) }),
    [mode],
  )
  const nodes = useMemo(
    () =>
      scene(
        320,
        90,
        NAMES.flatMap((n, k) => [
          circle(40 + k * 60, 45, 18, { id: n, fill: 'surface', stroke: 'muted' }),
          text(40 + k * 60, 50, n, { anchor: 'middle', size: 13 }),
        ]),
      ),
    [],
  )
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-4">
        <FigureFrame figure={clock.at(0).figure} filename="items" title="Figure spec">
          <SpecChart clock={clock} link={link} brush zoom />
        </FigureFrame>
        <FigureFrame figure={figure({ width: 320, aspect: 1.4, mode })} filename="bars" title="Chart">
          <Chart option={bars} link={link} />
        </FigureFrame>
      </div>
      <SceneView scene={nodes} link={link} />
      <p className="text-sm text-muted">
        hover {String(state.hover ?? '–')} · selected {state.selection.join(', ') || '–'} · brush{' '}
        {state.brush?.x === undefined ? '–' : state.brush.x.map((v) => v.toFixed(1)).join(' to ')} · zoom{' '}
        {state.zoom === undefined ? '–' : state.zoom.map((v) => v.toFixed(1)).join(' to ')}
      </p>
    </div>
  )
}
