import { describe, expect, it } from 'vitest'
import { sceneToSvg } from '../svg/svg.ts'
import { decisionClock, lossClock, multiplesClock } from './_acceptance.ts'
import { specToChartSvg } from './echarts.ts'
import { specToScene } from './scene.ts'

// The reference pictures of the acceptance figures (R7), drawn by both backends at one step each. A change to them
// is a change to what figures look like: look at the new SVG before updating it with `vitest -u`.
const REFERENCES = '../../fixtures/spec'
const figures = [
  { name: '01-loss', clock: lossClock, t: 50 },
  { name: '03-decision', clock: decisionClock, t: 15 },
  { name: '07-multiples', clock: multiplesClock, t: 40 },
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
