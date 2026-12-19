import { arange, cos, linspace, sin, toFlat } from 'omai-engine/tensor'
import { figure } from 'omai-render/figure'
import { Chart, SceneView, useColourMode } from 'omai-render/react'
import { figureSpec, lineMark, pointMark, specToECharts, specToScene } from 'omai-render/spec'
import { type ReactNode, useMemo } from 'react'
import type { Recipe } from '../../recipe.ts'

export const recipe: Recipe = {
  title: 'Markers of your own, turned, hollow and labelled',
  question: 'How do I draw points as arrows that point somewhere, as rings, or with a name beside each?',
  explain:
    'A point mark takes a `symbol` of its own (an SVG path, or `path://` and a path), a `rotate` per point (degrees, clockwise), `hollow` markers (the outline in the colour, nothing inside) and `labels` set beside each marker (`label` gives the side, size, colour, weight and offset). Here arrows show the wind at a ring of stations, turned to where it blows and sized by its speed; calm stations are hollow rings; three stations are named. Both backends draw it the same: the live chart on the left, the scene for export on the right. Toy data.',
}

// An arrow pointing up from its middle: turned by each point's angle.
const ARROW = 'path://M0,-10 L7,8 L0,3 L-7,8 Z'
const N = 12
const at = toFlat(linspace(0, 2 * Math.PI * (1 - 1 / N), N))
const X = toFlat(cos(linspace(0, 2 * Math.PI * (1 - 1 / N), N)))
const Y = toFlat(sin(linspace(0, 2 * Math.PI * (1 - 1 / N), N)))
// The wind turns round the ring and dies away on one side.
const SPEED = at.map((a) => 1 + Math.cos(a))
// Heading along the ring, anticlockwise: clockwise degrees from up.
const TURN = at.map((a) => (-a * 180) / Math.PI)
const NAMES: Readonly<Record<number, string>> = { 0: 'east', 4: 'north west', 8: 'south west' }
const windy = toFlat(arange(N)).filter((k) => (SPEED[k] ?? 0) > 0.3)
const calm = toFlat(arange(N)).filter((k) => (SPEED[k] ?? 0) <= 0.3)
const pick = (v: readonly number[], ks: readonly number[]): number[] => ks.map((k) => v[k] ?? 0)

export default function PointMarkersRecipe(): ReactNode {
  const mode = useColourMode()
  const spec = useMemo(
    () =>
      figureSpec({
        figure: figure({ width: 400, aspect: 1.1, mode }),
        title: 'wind at twelve stations',
        legend: { position: 'top' },
        scales: {
          x: { kind: 'linear', domain: [-1.5, 1.5] },
          y: { kind: 'linear', domain: [-1.4, 1.4] },
          size: { kind: 'size', domain: [0, 2], range: [10, 26] },
        },
        panels: [
          {
            id: 'p',
            marks: [
              lineMark({ x: X.concat(X[0] ?? 0), y: Y.concat(Y[0] ?? 0), colour: 'grid' }),
              pointMark({
                x: pick(X, windy),
                y: pick(Y, windy),
                key: 'wind',
                symbol: ARROW,
                rotate: pick(TURN, windy),
                sizes: pick(SPEED, windy),
                labels: windy.map((k) => NAMES[k] ?? ''),
                label: { position: 'right', weight: 'bold' },
              }),
              pointMark({ x: pick(X, calm), y: pick(Y, calm), key: 'calm', hollow: true, size: 12 }),
            ],
          },
        ],
      }),
    [mode],
  )
  const option = useMemo(() => specToECharts(spec), [spec])
  const scene = useMemo(() => specToScene(spec), [spec])
  return (
    <div className="flex flex-wrap gap-4">
      <Chart option={option} figure={spec.figure} />
      <SceneView scene={scene} mode={mode} />
    </div>
  )
}
