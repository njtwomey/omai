import { describe, expect, it } from 'vitest'
import { heatmapSpec } from '../charts/heatmap.ts'
import { figure } from '../figure/figure.ts'
import { sceneToSvg } from '../svg/svg.ts'
import { decisionClock, gridClock, lossClock, multiplesClock, pairSpecs, treeClock } from './_acceptance.ts'
import { FAMILIES, families } from './_families.ts'
import { specToChartSvg } from './echarts.ts'
import { withLinks } from './links.ts'
import { specToScene } from './scene.ts'

// The reference pictures of the acceptance figures (R7), drawn by both backends at one step each. A change to them
// is a change to what figures look like: look at the new SVG before updating it with `vitest -u`.
const REFERENCES = '../../fixtures/spec'
const figures = [
  { name: '01-loss', clock: lossClock, t: 50 },
  { name: '03-decision', clock: decisionClock, t: 15 },
  { name: '07-multiples', clock: multiplesClock, t: 40 },
  // Stage 2: a chart and a scene in one figure, played (a tree growing, a gridworld episode).
  { name: '04-tree-t3', clock: treeClock, t: 3 },
  { name: '04-tree-t14', clock: treeClock, t: 14 },
  { name: '06-grid-t4', clock: gridClock, t: 4 },
] as const

describe('reference pictures of the acceptance figures', () => {
  for (const f of figures)
    it(`${f.name} at step ${f.t}`, async () => {
      const spec = f.clock().at(f.t)
      const chart = specToChartSvg(spec)
      const scene = sceneToSvg(specToScene(spec))
      expect(specToChartSvg(spec)).toBe(chart)
      await expect(chart).toMatchFileSnapshot(`${REFERENCES}/${f.name}.echarts.svg`)
      await expect(scene).toMatchFileSnapshot(`${REFERENCES}/${f.name}.scene.svg`)
    })
})

// One figure per family of marks, scales and guides, drawn by both backends.
describe('reference pictures of the mark families', () => {
  for (const [name, make] of Object.entries(FAMILIES))
    it(name, async () => {
      const spec = make()
      await expect(specToChartSvg(spec)).toMatchFileSnapshot(`${REFERENCES}/family-${name}.echarts.svg`)
      await expect(sceneToSvg(specToScene(spec))).toMatchFileSnapshot(`${REFERENCES}/family-${name}.scene.svg`)
    })
})

// The same families in the dark mode, the default since stage 4: the scene backend (what exports draw with).
describe('reference pictures of the mark families in dark mode', () => {
  for (const [name, make] of Object.entries(families('dark')))
    it(name, async () => {
      await expect(sceneToSvg(specToScene(make()))).toMatchFileSnapshot(`${REFERENCES}/family-${name}-dark.scene.svg`)
    })
})

// A played figure at several steps: the same clock read at the start, the middle and the end of the run.
describe('reference pictures of a played figure', () => {
  for (const t of [10, 99])
    it(`01-loss at step ${t}`, async () => {
      await expect(sceneToSvg(specToScene(lossClock().at(t)))).toMatchFileSnapshot(
        `${REFERENCES}/01-loss-t${t}.scene.svg`,
      )
    })
})

// A synchronised pair: two figures drawn from one link state (the pointer, the hovered and selected step, a brush).
describe('reference pictures of a synchronised pair', () => {
  it('08 left and right', async () => {
    const [left, right] = pairSpecs({
      selection: [12],
      hover: 12,
      pointer: { x: 12, scale: 'step' },
      brush: { x: [5, 10], xScale: 'step' },
    })
    await expect(sceneToSvg(specToScene(left))).toMatchFileSnapshot(`${REFERENCES}/08-left.scene.svg`)
    await expect(sceneToSvg(specToScene(right))).toMatchFileSnapshot(`${REFERENCES}/08-right.scene.svg`)
    await expect(specToChartSvg(left)).toMatchFileSnapshot(`${REFERENCES}/08-left.echarts.svg`)
  })
})

// A heatmap with a range selected on its colour bar: the values outside dimmed, the range marked on the bar.
describe('reference pictures of a colour-bar selection', () => {
  for (const mode of ['light', 'dark'] as const)
    it(`a heatmap with a selected range (${mode})`, async () => {
      const z = [
        [0, 1, 2, 3],
        [1, 2, 3, 4],
        [2, 3, 4, 5],
      ]
      const spec = heatmapSpec(
        z,
        { smooth: 'cells', label: 'value' },
        { figure: figure({ width: 320, height: 220, mode }) },
      )
      const chosen = withLinks(spec, { selection: [], colourRange: { scale: 'colour', range: [1.5, 3.5] } })
      await expect(specToChartSvg(chosen)).toMatchFileSnapshot(`${REFERENCES}/heatmap-selected-${mode}.echarts.svg`)
      await expect(sceneToSvg(specToScene(chosen))).toMatchFileSnapshot(
        `${REFERENCES}/heatmap-selected-${mode}.scene.svg`,
      )
    })
})
