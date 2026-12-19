import { stripRecord } from 'omai-engine/exposition'
import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import { specToChartSvg } from '../spec/echarts.ts'
import { specToScene } from '../spec/scene.ts'
import type { FigureSpec } from '../spec/spec.ts'
import { sceneToSvg } from '../svg/svg.ts'
import { matrixMarksSpec } from './matrix-marks.ts'
import { stripSpec } from './strips.ts'

// The reference pictures of the view families that draw through the figure spec (R7), in the dark mode, by both
// backends. A change to them is a change to what the views look like: look at the new SVG before updating it.
const REFERENCES = '../../fixtures/views'
const fig = figure({ width: 480, height: 300, mode: 'dark' })

const views: Readonly<Record<string, () => FigureSpec>> = {
  'matrix-marks': () =>
    matrixMarksSpec(
      [
        [0.9, 0.1, 0.4, 0.2],
        [0.3, 0.8, 0.5, 0.1],
        [0.2, 0.6, 0.7, 0.9],
      ],
      {
        figure: fig,
        rowLabels: ['u1', 'u2', 'u3'],
        colLabels: ['a', 'b', 'c', 'd'],
        marks: [{ cell: [1, 2] }, { row: 0 }, { colEdge: 2 }, { rowEdge: 2 }],
      },
    ),
  strip: () =>
    stripSpec(
      stripRecord({
        tokens: ['the', 'cat', 'sat', 'on', 'the', 'mat'],
        tracks: [
          { name: 'noun', values: [0.1, 0.9, 0.2, 0.05, 0.1, 0.85] },
          { name: 'verb', values: [0.1, 0.05, 0.8, 0.1, 0.1, 0.1] },
        ],
        tags: [{ name: 'tag', labels: ['DET', 'N', 'V', 'P', 'DET', 'N'] }],
        path: [1, 0, 1, 1, 1, 0],
        marks: [2],
      }),
      { figure: fig },
    ),
}

describe('reference pictures of the views on the figure spec', () => {
  for (const [name, make] of Object.entries(views))
    it(name, async () => {
      const spec = make()
      await expect(specToChartSvg(spec)).toMatchFileSnapshot(`${REFERENCES}/${name}.echarts.svg`)
      await expect(sceneToSvg(specToScene(spec))).toMatchFileSnapshot(`${REFERENCES}/${name}.scene.svg`)
    })
})
