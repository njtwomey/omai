import { describe, expect, it } from 'vitest'
import { lines } from '../charts/lines.ts'
import { cartesian } from '../charts/plot.ts'
import { points } from '../charts/points.ts'
import { chartToSvg } from './export.ts'

describe('chartToSvg', () => {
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
})
