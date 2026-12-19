import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { figure } from '../../figure/figure.ts'
import { linkStore } from '../../figure/linking.ts'
import { type FigureClock, figureClock } from '../../spec/clock.ts'
import { figureSpec } from '../../spec/spec.ts'
import { type FakeFrames, fakeFrames, inAct, mountHook, resetGlobals } from '../_harness.tsx'
import { useClockPlayback } from './useClockPlayback.ts'

const empty = figureSpec({ figure: figure(), panels: [] })

// A live clock over a run that grows by the steps asked for, up to 30.
function liveClock(): FigureClock & { readonly length: () => number } {
  let end = 0
  return {
    start: 0,
    end: () => end,
    at: () => empty,
    open: () => end < 30,
    advance: (steps = 1) => {
      end = Math.min(30, end + steps)
    },
    length: () => end,
  }
}

let frames: FakeFrames
beforeEach(() => {
  frames = fakeFrames()
})
afterEach(() => {
  frames.restore()
  resetGlobals()
})

describe('useClockPlayback', () => {
  it('seeks and steps the step of the store, which every figure on it reads', async () => {
    const link = linkStore()
    const m = await mountHook(() =>
      useClockPlayback(
        link,
        figureClock(20, () => empty),
      ),
    )
    expect([m.current.frame, m.current.count]).toEqual([20, 21])
    await inAct(() => m.current.seek(5))
    expect(link.get().step).toBe(5)
    await inAct(() => m.current.step(1))
    expect([link.get().step, m.current.frame]).toEqual([6, 6])
    // Another figure (or a click on one) moving the store moves the controller.
    await inAct(() => link.set({ step: 12 }))
    expect(m.current.frame).toBe(12)
    await inAct(() => m.current.seek(99))
    expect(link.get().step).toBe(20)
  })

  it('plays a finished clock to its end and stops', async () => {
    const link = linkStore({ step: 0 })
    const m = await mountHook(() =>
      useClockPlayback(
        link,
        figureClock(5, () => empty),
        { fps: 10 },
      ),
    )
    await inAct(() => m.current.play())
    await frames.frame()
    for (let i = 0; i < 10; i++) await frames.frame(100)
    expect(link.get().step).toBe(5)
    expect(m.current.playing).toBe(false)
  })

  it('advances a live clock as play reaches its end', async () => {
    const link = linkStore()
    const clock = liveClock()
    const m = await mountHook(() => useClockPlayback(link, clock, { fps: 10, stride: 2 }))
    expect(m.current.open).toBe(true)
    await inAct(() => m.current.play())
    await frames.frame()
    for (let i = 0; i < 5; i++) await frames.frame(100)
    expect(clock.length()).toBe(10)
    expect(link.get().step).toBe(10)
    for (let i = 0; i < 20; i++) await frames.frame(100)
    expect(clock.length()).toBe(30)
    expect(m.current.open).toBe(false)
    expect(m.current.playing).toBe(false)
  })
})
