import { rect, scene } from 'omai-engine/scene'
import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import { sceneToSvg } from '../svg/svg.ts'
import { figureClock, framesClock } from './clock.ts'
import { pageClock, pageScene } from './page.ts'
import { figureSpec, lineMark } from './spec.ts'

describe('pageScene', () => {
  it('lays figures out in rows under the title and over the caption', () => {
    const a = scene(100, 50, [rect(0, 0, 10, 10, { id: 'a' })])
    const b = scene(80, 60, [rect(0, 0, 10, 10, { id: 'b' })])
    const c = scene(40, 20, [])
    const page = pageScene([a, b, c], { title: 'T', caption: 'a caption', columns: 2, gap: 10 })
    const groups = page.children.filter((n) => n.kind === 'group')
    expect(groups.map((g) => (g.kind === 'group' ? g.translate : undefined))).toEqual([
      [10, 54],
      [120, 54],
      [10, 124],
    ])
    expect(page.width).toBe(10 + 180 + 20)
    expect(page.children.some((n) => n.kind === 'text' && n.text === 'a caption')).toBe(true)
  })

  it('draws a spec with the scene backend, and the same page twice gives the same SVG', () => {
    const spec = figureSpec({
      figure: figure({ width: 200, height: 120 }),
      panels: [{ id: 'p', marks: [lineMark({ y: [1, 2] })] }],
    })
    const one = sceneToSvg(pageScene([spec, scene(50, 50, [])], { title: 'Twice' }))
    expect(sceneToSvg(pageScene([spec, scene(50, 50, [])], { title: 'Twice' }))).toBe(one)
    expect(one).toContain('Twice')
  })
})

describe('pageClock', () => {
  it('is the page at each step of its figures on one axis', () => {
    const grow = framesClock(4, (i) => scene(20 + 10 * i, 20, []))
    const spec = figureClock(3, (t) =>
      figureSpec({
        figure: figure({ width: 60, height: 40 }),
        panels: [{ id: 'p', marks: [lineMark({ y: [0, t] })] }],
      }),
    )
    const page = pageClock([grow, spec], { gap: 0 })
    expect(page.end()).toBe(3)
    expect([page.at(0).width, page.at(3).width]).toEqual([80, 110])
  })
})
