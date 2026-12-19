/**
 * The animation-frame ticker every player shares: frames due at a target rate from the display's own frame
 * timestamps, the remainder carried, so a player keeps its rate on any display and reads no clock itself.
 */

import { useEffect, useRef } from 'react'
import { framesDue } from './playhead.ts'

/**
 * Call `onFrames(n)` with the frames due while `playing`, from the display's animation frames (their timestamps are
 * the clock, so nothing here reads one). The clock does not wait for drawing: a long frame makes several frames due at
 * once (up to `cap`), so the caller can skip frames rather than fall behind.
 *
 * @param playing - Whether to tick.
 * @param fps - The target frames per second.
 * @param onFrames - Called with the frames due (the latest callback is used, so it may close over fresh state).
 * @param cap - The most frames due in one tick (default 4), so a tab back from the background does not race ahead; a
 *   caller that can skip frames cheaply passes more, so a slow frame does not slow the clock.
 * @index function React hook: frame ticks from the animation clock while playing.
 */
export function useTicker(playing: boolean, fps: number, onFrames: (n: number) => void, cap = 4): void {
  const callback = useRef(onFrames)
  callback.current = onFrames
  useEffect(() => {
    if (!playing || typeof requestAnimationFrame !== 'function') return
    let last: number | undefined
    let carry = 0
    let handle = requestAnimationFrame(function tick(now: number) {
      if (last !== undefined) {
        const due = framesDue(carry + (now - last), fps, cap)
        carry = due.carry
        if (due.frames > 0) callback.current(due.frames)
      }
      last = now
      handle = requestAnimationFrame(tick)
    })
    return () => cancelAnimationFrame(handle)
  }, [playing, fps, cap])
}
