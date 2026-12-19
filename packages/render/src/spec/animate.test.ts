import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import { clockAnimatedSvg, clockGif, clockScenes } from './animate.ts'
import { figureClock } from './clock.ts'
import { figureSpec, lineMark, ruleMark } from './spec.ts'

const clock = figureClock(4, (t) =>
  figureSpec({
    figure: figure({ width: 120, height: 80 }),
    scales: { x: { kind: 'linear', domain: [0, 4] } },
    panels: [
      { id: 'p', marks: [lineMark({ x: [0, t], y: [0, 1] }), ruleMark({ x: t, colour: '#ff0000', dash: 'solid' })] },
    ],
  }),
)

describe('headless animation of a clock', () => {
  it('draws one scene per step', () => {
    expect(clockScenes(clock, [0, 2, 4]).map((s) => [s.width, s.height])).toEqual([
      [120, 80],
      [120, 80],
      [120, 80],
    ])
  })

  it('writes a self-playing SVG with a frame per step', () => {
    const svg = clockAnimatedSvg(clock, [0, 1, 2, 3], { fps: 4 })
    expect(svg.match(/class="wb-f wb-f\d+"/g)).toHaveLength(4)
    expect(clockAnimatedSvg(clock, [0, 1, 2, 3], { fps: 4 })).toBe(svg)
  })

  it('encodes a GIF whose frames show the playhead moving', async () => {
    const gif = await clockGif(clock, [0, 4])
    expect(new TextDecoder().decode(gif.slice(0, 6))).toBe('GIF89a')
    // One graphic control extension (0x21 0xf9 0x04, the frame's delay) per frame.
    expect(gif.filter((b, i) => b === 0x21 && gif[i + 1] === 0xf9 && gif[i + 2] === 0x04).length).toBe(2)
    expect(gif[gif.length - 1]).toBe(0x3b)
  })
})
