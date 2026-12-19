import { rasterise, scene, tex, text } from 'omai-engine/scene'
import { describe, expect, it } from 'vitest'
import { strokeScene, strokeText, strokeTextWidth } from './strokes.ts'

// The ink of a box of pixels: how many are darker than the white background.
function ink(px: { width: number; rgba: Uint8ClampedArray }, x0: number, y0: number, x1: number, y1: number): number {
  let n = 0
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) if ((px.rgba[(y * px.width + x) * 4] ?? 255) < 200) n++
  return n
}

describe('text as strokes', () => {
  it('writes every printable ASCII character but the space with ink, and a space with none', () => {
    for (let c = 33; c < 127; c++) expect(strokeText(String.fromCharCode(c), 0, 10).length).toBeGreaterThan(0)
    expect(strokeText(' ', 0, 10)).toEqual([])
  })

  it('places text by anchor and baseline as SVG does', () => {
    const w = strokeTextWidth('step 40', 12)
    const xs = (nodes: ReturnType<typeof strokeText>): number[] => nodes.flatMap((n) => n.points.map((p) => p[0]))
    expect(Math.min(...xs(strokeText('step 40', 100, 50, { anchor: 'end' })))).toBeCloseTo(100 - w, 0)
    expect(Math.max(...xs(strokeText('step 40', 100, 50, { anchor: 'start' })))).toBeLessThanOrEqual(100 + w + 0.01)
    const ys = strokeText('E', 0, 20, { baseline: 'top' }).flatMap((n) => n.points.map((p) => p[1]))
    expect(Math.min(...ys)).toBeCloseTo(20)
  })

  it('makes text and TeX visible to the software rasteriser', () => {
    const s = scene(120, 40, [text(4, 16, 'loss 0.25'), tex(4, 30, '\\alpha_1')])
    const bare = rasterise(s, { width: 120, height: 40, background: '#ffffff', samples: 1 })
    const stroked = rasterise(strokeScene(s), { width: 120, height: 40, background: '#ffffff', samples: 1 })
    expect(ink(bare, 0, 0, 120, 40)).toBe(0)
    expect(ink(stroked, 0, 4, 80, 20)).toBeGreaterThan(40)
    expect(ink(stroked, 0, 22, 40, 38)).toBeGreaterThan(5)
  })
})
