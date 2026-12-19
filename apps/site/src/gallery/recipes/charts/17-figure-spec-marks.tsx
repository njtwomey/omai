import { add, arange, cos, div, exp, linspace, mul, neg, outer, sin, sub, toFlat } from 'omai-engine/tensor'
import { type Figure, figure } from 'omai-render/figure'
import { Chart, Choice, ControlPanel, SceneView, Select, useColourMode } from 'omai-render/react'
import {
  areaMark,
  barMark,
  cellMark,
  contourMark,
  errorBarMark,
  type FigureSpec,
  fieldMark,
  figureSpec,
  histogramMark,
  type LegendSpec,
  lineMark,
  pointMark,
  ruleMark,
  spanMark,
  specToECharts,
  specToScene,
  textMark,
  vectorMark,
} from 'omai-render/spec'
import { type ReactNode, useMemo, useState } from 'react'
import type { Recipe } from '../../recipe.ts'

export const recipe: Recipe = {
  title: 'Figure spec marks in both backends',
  question: 'Which marks, scales and guides can a figure spec draw, and do its two backends agree?',
  explain:
    'A figure spec (`omai-render/spec`) is plain data: panels, marks against named scales, and a legend and colour bars the figure owns. Its marks cover areas and steps, grouped and stacked bars with error bars and labels, histograms, points sized, shaped and coloured by value, text, spans, fields, contours, arrows and labelled cells; its scales are linear, log, time, band (categories), sequential and diverging colour, size and shape. `specToECharts` draws it as a live chart (left) and `specToScene` as a scene for export (right), from one resolved figure, so both have the same layout, ticks and colours. Pick a figure and where its legend goes.'
      .replaceAll('`', '`')
      .replaceAll('`', '`'),
}

const steps = arange(12)
const xs = toFlat(steps)
const wave = toFlat(add(sin(div(steps, 2)), 1.2))
const slow = toFlat(add(cos(div(steps, 3)), 1.2))
const fall = toFlat(sub(4.5, div(steps, 4)))
// A field over [-2, 2] by [-2, 2]: a saddle, x times y.
const axis = linspace(-2, 2, 24)
const saddle = outer(axis, axis)
const months = toFlat(add(Date.UTC(2024, 0, 1), mul(steps, 7 * 86_400_000)))
const decay = toFlat(exp(neg(div(steps, 3))))
const sample = toFlat(add(mul(sin(mul(arange(60), 2.3)), 1.5), 3))

type FigureId = 'lines' | 'bars' | 'points' | 'fields' | 'cells' | 'axes'

function specOf(id: FigureId, fig: Figure, legend: LegendSpec): FigureSpec {
  const base = { figure: fig, legend }
  switch (id) {
    case 'lines':
      return figureSpec({
        ...base,
        scales: { y: { kind: 'linear', label: 'value' } },
        panels: [
          {
            id: 'p',
            marks: [
              spanMark({ x: [3, 6], key: 'window' }),
              areaMark({ y: wave, stack: 's', key: 'first' }),
              areaMark({ y: slow, stack: 's', key: 'second' }),
              lineMark({ x: xs, y: fall, step: 'end', markers: true, key: 'steps' }),
              ruleMark({ y: 2, colour: 'muted' }),
            ],
          },
        ],
      })
    case 'bars':
      return figureSpec({
        ...base,
        cols: 2,
        scales: { y: { kind: 'linear', label: 'count' }, v: { kind: 'linear', label: 'value' } },
        panels: [
          {
            id: 'grouped',
            title: 'grouped, with errors',
            marks: [
              barMark({ at: ['a', 'b', 'c'], value: [3, 5, 2], key: '2023', labels: true }),
              barMark({
                at: ['a', 'b', 'c'],
                value: [4, 3, 6],
                key: '2024',
                errors: { lower: [3.5, 2.6, 5.4], upper: [4.5, 3.4, 6.6] },
              }),
            ],
          },
          {
            id: 'histogram',
            col: 1,
            title: 'histogram',
            x: 'v',
            marks: [histogramMark(sample, { bins: 12, key: 'sample' })],
          },
        ],
      })
    case 'points':
      return figureSpec({
        ...base,
        scales: { colour: { kind: 'diverging', label: 'change' }, size: { kind: 'size', range: [5, 20] } },
        panels: [
          {
            id: 'p',
            marks: [
              errorBarMark({ at: [1, 3, 5], lower: [0.5, 1.5, 2], upper: [1.5, 2.5, 4] }),
              pointMark({ x: [1, 3, 5], y: [1, 2, 3], key: 'estimate', shape: 'diamond', size: 9 }),
              pointMark({ x: [2, 4, 6], y: [3, 1, 2], values: [-2, 0.5, 2], sizes: [1, 2, 3] }),
              pointMark({ x: [2, 3, 4, 5], y: [0.5, 3.5, 3, 0.5], shapes: ['u', 'v', 'u', 'v'], key: 'shaped' }),
              textMark({ x: [6], y: [2], text: ['largest'], anchor: 'start', offset: [14, 0] }),
            ],
          },
        ],
      })
    case 'fields':
      return figureSpec({
        ...base,
        cols: 2,
        scales: { colour: { kind: 'diverging', label: 'x y' } },
        panels: [
          { id: 'field', title: 'field', marks: [fieldMark({ x: [-2, 2], y: [-2, 2], values: saddle })] },
          {
            id: 'lines',
            col: 1,
            title: 'contours and arrows',
            marks: [
              contourMark({
                x: [-2, 2],
                y: [-2, 2],
                values: saddle,
                levels: [-3, -2, -1, 1, 2, 3],
                colourScale: 'colour',
              }),
              vectorMark({
                x: [-1.5, -0.5, 0.5, 1.5],
                y: [1, -1, 1, -1],
                u: [1, 0, -1, 0],
                v: [0, 1, 0, -1],
                key: 'flow',
              }),
            ],
          },
        ],
      })
    case 'cells':
      return figureSpec({
        ...base,
        scales: {
          x: { kind: 'band', domain: ['cat', 'dog', 'fox'], label: 'predicted' },
          y: { kind: 'band', domain: ['cat', 'dog', 'fox'], label: 'true', reverse: true },
          colour: { kind: 'sequential', ramp: 'blues', domain: [0, 9] },
        },
        panels: [
          {
            id: 'p',
            marks: [
              cellMark([
                [5, 1, 0],
                [2, 7, 1],
                [0, 1, 9],
              ]),
            ],
          },
        ],
      })
    case 'axes':
      return figureSpec({
        ...base,
        scales: {
          t: { kind: 'time', label: 'date' },
          loss: { kind: 'log', label: 'loss' },
          rate: { kind: 'linear', label: 'rate', format: 'percent' },
        },
        panels: [
          {
            id: 'p',
            x: 't',
            y: 'loss',
            y2: 'rate',
            marks: [
              lineMark({ x: months, y: decay, key: 'loss' }),
              lineMark({ x: months, y: toFlat(div(steps, 25)), key: 'rate', secondary: true }),
            ],
          },
        ],
      })
  }
}

const FIGURES: readonly { readonly value: FigureId; readonly label: string }[] = [
  { value: 'lines', label: 'areas, steps, spans and rules' },
  { value: 'bars', label: 'bars, error bars and a histogram' },
  { value: 'points', label: 'points by value, size and shape' },
  { value: 'fields', label: 'a field, contours and arrows' },
  { value: 'cells', label: 'labelled cells on band scales' },
  { value: 'axes', label: 'time, log and a second axis' },
]

export default function FigureSpecMarks(): ReactNode {
  const mode = useColourMode()
  const [id, setId] = useState<FigureId>('bars')
  const [position, setPosition] = useState<NonNullable<LegendSpec['position']>>('top')
  const spec = useMemo(() => specOf(id, figure({ width: 460, aspect: 1.45, mode }), { position }), [id, position, mode])
  const option = useMemo(() => specToECharts(spec), [spec])
  const scene = useMemo(() => specToScene(spec), [spec])
  return (
    <div className="flex flex-col gap-3">
      <ControlPanel columns={2}>
        <Select label="figure" value={id} onChange={setId} options={FIGURES} />
        <Choice
          label="legend"
          value={position}
          onChange={setPosition}
          options={['top', 'right', 'bottom', 'inside'] as const}
        />
      </ControlPanel>
      <div className="flex flex-wrap gap-4">
        <Chart option={option} figure={spec.figure} />
        <SceneView scene={scene} mode={mode} />
      </div>
    </div>
  )
}
