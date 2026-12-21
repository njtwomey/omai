import { describe, expect, it } from 'vitest'
import { textWidth } from '../charts/_header.ts'
import { lines } from '../charts/lines.ts'
import { cartesian } from '../charts/plot.ts'
import { points } from '../charts/points.ts'
import { chartToSvg } from './export.ts'

describe('chartToSvg', () => {
  it('places legend entries by the widths the figure measures its text with, so long names do not run together', () => {
    // Measured by zrender's fallback for want of a canvas, "population (replicator)" took 107 px of the 117 it is drawn
    // in, and the next entry's swatch sat on its last letter (the rock-paper-scissors example of December 2026).
    const names = ['population (replicator)', 'learners (fictitious play)', 'centre']
    const option = cartesian([lines(names.map((name, k) => ({ y: [k, k + 1], name })))])
    const svg = chartToSvg(option, { width: 640, height: 400 })
    const xs = names.map((name) => {
      const at = new RegExp(`translate\\(([\\d.]+) [\\d.]+\\)"[^>]*>${name.replace(/[()]/g, '\\$&')}<`).exec(svg)
      return Number(at?.[1])
    })
    for (let k = 0; k + 1 < names.length; k++) {
      const end = (xs[k] ?? 0) + 17 + textWidth(names[k] ?? '', 11)
      expect(xs[k + 1]).toBeGreaterThanOrEqual(end + 5)
    }
  })

  it('draws the same option to the same SVG text, call after call', () => {
    const option = cartesian([lines([{ y: [1, 3, 2], name: 'a' }]), points([{ x: [0, 1], y: [1, 2], name: 'b' }])], {
      title: 'twice',
    })
    const first = chartToSvg(option, { width: 320, height: 200 })
    const second = chartToSvg(option, { width: 320, height: 200 })
    expect(second).toBe(first)
  })

  it('keeps each class and clip path paired with its definition', () => {
    const svg = chartToSvg(cartesian([lines([{ y: [1, 3, 2] }])]), { width: 320, height: 200 })
    const used = new Set(svg.match(/class="([^"]+)"/g)?.map((m) => m.slice(7, -1)))
    const styled = new Set(svg.match(/\.([\w-]+):hover/g)?.map((m) => m.slice(1, -6)))
    for (const name of styled) expect(used.has(name)).toBe(true)
    for (const id of svg.match(/url\(#([\w-]+)\)/g) ?? []) expect(svg).toContain(`id="${id.slice(5, -1)}"`)
  })
  it('fits a chart built for one size into a box of another, axes, ticks and labels inside the picture', () => {
    // Built at the default figure (640 by 400) and exported at half the size: the grid lines run to x = 620 and the
    // x axis sits near y = 356 in the drawing, so the picture must scale them in, not cut them off.
    const option = cartesian([lines([{ y: [1, 3, 2] }])], { x: { label: 'step' }, y: { label: 'loss' } })
    const svg = chartToSvg(option, { width: 320, height: 200 })
    const root = /^<svg\b[^>]*>/.exec(svg)?.[0] ?? ''
    expect(root).toContain('width="320"')
    expect(root).toContain('height="200"')
    const box = (/viewBox="([^"]+)"/.exec(root)?.[1] ?? '').split(' ').map(Number)
    const [x0 = 0, y0 = 0, vw = 0, vh = 0] = box
    const inside = (x: number, y: number): boolean => {
      const px = ((x - x0) / vw) * 320
      const py = ((y - y0) / vh) * 200
      return px >= -0.5 && px <= 320.5 && py >= -0.5 && py <= 200.5
    }
    const texts = [
      ...svg.matchAll(
        /<text\b[^>]*transform="(?:translate\(([\d.-]+) ([\d.-]+)\)|matrix\([^,]+,[^,]+,[^,]+,[^,]+,([\d.-]+),([\d.-]+)\))"[^>]*>([^<]*)<\/text>/g,
      ),
    ]
    expect(texts.map((m) => m[5])).toEqual(expect.arrayContaining(['step', 'loss', '0', '3']))
    for (const m of texts) expect(inside(Number(m[1] ?? m[3]), Number(m[2] ?? m[4])), m[5]).toBe(true)
    const ends = [...svg.matchAll(/<path d="M([\d.-]+) ([\d.-]+)L([\d.-]+) ([\d.-]+)"/g)]
    expect(ends.length).toBeGreaterThan(0)
    for (const m of ends) {
      expect(inside(Number(m[1]), Number(m[2]))).toBe(true)
      expect(inside(Number(m[3]), Number(m[4]))).toBe(true)
    }
  })

  it('paints the background over the whole box when the aspects differ', () => {
    const svg = chartToSvg(cartesian([lines([{ y: [1, 3, 2] }])]), { width: 300, height: 300, background: true })
    const box = /^<svg\b[^>]*viewBox="([^"]+)"/.exec(svg)?.[1] ?? ''
    const [x0, y0, vw, vh] = box.split(' ')
    expect(svg).toContain(`<rect x="${x0}" y="${y0}" width="${vw}" height="${vh}"`)
  })

  it('draws a chart at the size it was built for unchanged', () => {
    const option = cartesian([lines([{ y: [1, 3, 2] }])])
    const svg = chartToSvg(option, { width: 640, height: 400 })
    expect(/^<svg\b[^>]*>/.exec(svg)?.[0]).toContain('viewBox="0 0 640 400"')
  })
})
