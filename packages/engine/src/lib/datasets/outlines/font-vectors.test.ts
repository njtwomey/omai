import { describe, expect, it } from 'vitest'
import { add, div, sliceAxis, toFlat } from '../../tensor/index.ts'
import { advance, fontGlyphs, fontInstances, fontVectors, glyphContours, glyphContoursOf } from './fonts.ts'

const row = (font: number) => sliceAxis(fontVectors(), 0, font, font + 1)

describe('font vectors', () => {
  it('has one row per font and the layout of the glyphs', () => {
    const v = fontVectors()
    expect(v.shape).toEqual([fontInstances().length, 4479])
    const last = fontGlyphs().at(-1)
    const samples = fontGlyphs().reduce((s, g) => s + g.contours.reduce((a, b) => a + b, 0), 0)
    expect(last).toBeDefined()
    expect(2 * samples + fontGlyphs().length).toBe(4479)
  })

  it('reads back the contours of every glyph of every font as glyphContours does', () => {
    for (const font of [0, 17, 40, 65])
      for (const { char } of fontGlyphs()) expect(glyphContoursOf(row(font), char)).toEqual(glyphContours(font, char))
  })

  it('reads the contours of an average of two fonts as the average of their contours', () => {
    const blend = div(add(row(3), row(50)), 2)
    const a = glyphContours(3, 'B')
    const b = glyphContours(50, 'B')
    const mixed = glyphContoursOf(blend, 'B')
    expect(mixed.map((c) => c.length)).toEqual(a.map((c) => c.length))
    mixed.forEach((contour, c) => {
      contour.forEach(([x, y], i) => {
        expect(x).toBeCloseTo((((a[c]?.[i]?.[0] ?? 0) + (b[c]?.[i]?.[0] ?? 0)) as number) / 2, 9)
        expect(y).toBeCloseTo((((a[c]?.[i]?.[1] ?? 0) + (b[c]?.[i]?.[1] ?? 0)) as number) / 2, 9)
      })
    })
  })

  it('advances are positive widths: wider for an M than an I, and one value for every letter of a monospaced font', () => {
    const fonts = fontInstances()
    const letters = fontGlyphs().map((g) => g.char)
    for (const [font, info] of fonts.entries()) {
      const widths = letters.map((c) => advance(row(font), c))
      expect(widths.every((w) => w > 0 && w < 1500)).toBe(true)
      if (info.cls === 'mono') expect(new Set(widths).size).toBe(1)
      else expect(advance(row(font), 'M')).toBeGreaterThan(advance(row(font), 'I'))
    }
  })

  it('the advance is the value stored after the contours', () => {
    const values = toFlat(row(5))
    const index = fontGlyphs().findIndex((g) => g.char === 'H')
    expect(advance(row(5), 'H')).toBe(values[4479 - fontGlyphs().length + index])
  })

  it('refuses a vector of the wrong length and a character without outlines', () => {
    expect(() => glyphContoursOf([1, 2, 3], 'A')).toThrow(/4479/)
    expect(() => advance([1, 2, 3], 'A')).toThrow(/4479/)
    expect(() => glyphContoursOf(row(0), 'K')).toThrow(/no outlines/)
    expect(() => advance(row(0), 'q')).toThrow(/no outlines/)
  })
})
