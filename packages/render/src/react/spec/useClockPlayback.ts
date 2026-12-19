/**
 * The one player controller of every figure that plays: a figure clock driven through a link store. The step the
 * linked figures show is the store's `step`, and the controller a `Player` takes moves it (play, step, seek, scrub,
 * loop). A live clock is advanced when play reaches its end, so the run is computed as it is watched. Precomputed frames
 * (`usePlayback`) and timelines (`useTimelinePlayback`) are this controller over a clock of their frames.
 */

import { useCallback, useMemo, useRef, useState } from 'react'
import type { LinkStore } from '../../figure/linking.ts'
import type { FigureClock } from '../../spec/clock.ts'
import { prefersReducedMotion } from '../_motion.ts'
import { useActive } from '../active.tsx'
import type { PlaybackController, PlaybackOptions } from '../controller.ts'
import { useLinkState } from '../interaction/useLinkState.ts'
import { useTicker } from '../ticker.ts'

/** Options of {@link useClockPlayback}. */
export interface ClockPlaybackOptions extends PlaybackOptions {
  /** Steps of the run per frame (default 1). */
  readonly stride?: number
}

/**
 * Play a figure clock through a link store: the controller's frame is the store's `step` less the clock's start, so
 * every figure on the store shows the same step, and seeking, stepping and the scrubber all write that one step (absent
 * means the clock's end: a live run followed at its head). Play ticks from the animation frames; at the end of a live
 * clock it advances the run and waits at its head while the run computes; a finished clock stops at its end, or starts
 * again with `loop`. Playing from the end of a finished clock starts from its start.
 *
 * The store and the controller's refs are the single source of truth: `pause()`, `seek()`, `step()` and `reset()`
 * win over a tick queued before them, and a controller kept from an earlier render acts on the latest state.
 *
 * @param link - The store the linked figures share (its `step` is the playhead).
 * @param clock - The clock: the figure at each step.
 * @param options - Rate, stride, looping, autoplay and `active`.
 * @returns The controller for a `Player`.
 * @index function React hook: play a figure clock through a link store's shared step.
 */
export function useClockPlayback<F>(
  link: LinkStore,
  clock: FigureClock<F>,
  options: ClockPlaybackOptions = {},
): PlaybackController {
  const state = useLinkState(link)
  const active = useActive(options.active)
  const [playing, setPlayingState] = useState(() => (options.autoplay ?? false) && !prefersReducedMotion())
  const [fps, setFps] = useState(options.fps ?? 10)
  const stride = Math.max(1, Math.round(options.stride ?? 1))
  const loop = options.loop === true
  const start = clock.start
  const end = clock.end()
  const open = clock.open?.() ?? false
  const step = Math.min(Math.max(state.step ?? end, start), Math.max(start, end))
  // What a callback queued before the latest render must read: the playing flag set at the moment of the call, and the
  // clock and options as they are now (the step itself is the store's, read with `link.get()`).
  const playingNow = useRef(playing)
  const latest = useRef({ clock, stride, loop, active })
  latest.current = { clock, stride, loop, active }
  const setPlaying = useCallback((on: boolean): void => {
    playingNow.current = on
    setPlayingState(on)
  }, [])
  const verbs = useMemo(() => {
    const now = (): number => {
      const c = latest.current.clock
      const e = c.end()
      return Math.min(Math.max(link.get().step ?? e, c.start), Math.max(c.start, e))
    }
    const moveTo = (t: number): void => {
      const c = latest.current.clock
      link.set({ step: Math.min(Math.max(Math.round(t), c.start), Math.max(c.start, c.end())) })
    }
    // Move by `delta` steps from where the playhead is now: a live clock computes what is needed, a finished one wraps
    // with `loop`. Returns whether the move ran into the end of a finished clock (or the start, going back).
    const move = (delta: number): boolean => {
      const { clock: c, loop: wrap } = latest.current
      const from = now()
      let to = from + delta
      if (to > c.end() && c.open?.() === true) c.advance?.(to - c.end())
      const e = c.end()
      const live = c.open?.() === true
      if (wrap && !live && e >= c.start) {
        const n = e - c.start + 1
        moveTo(c.start + ((((to - c.start) % n) + n) % n))
        return false
      }
      to = Math.min(Math.max(to, c.start), Math.max(c.start, e))
      moveTo(to)
      return !live && delta > 0 && to >= e
    }
    const play = (): void => {
      const { clock: c, loop: wrap } = latest.current
      if (!wrap && c.open?.() !== true && now() >= c.end()) moveTo(c.start)
      setPlaying(true)
    }
    const pause = (): void => setPlaying(false)
    return {
      tick: (frames: number): void => {
        const { clock: c, stride: s, active: on } = latest.current
        if (!playingNow.current || !on || (c.end() <= c.start && c.open?.() !== true)) return
        if (move(frames * s)) setPlaying(false)
      },
      play,
      pause,
      toggle: (): void => (playingNow.current ? pause() : play()),
      step: (dir: 1 | -1): void => {
        setPlaying(false)
        move(dir * latest.current.stride)
      },
      seek: (frame: number): void => moveTo(latest.current.clock.start + frame),
      reset: (): void => {
        setPlaying(false)
        moveTo(latest.current.clock.start)
      },
    }
  }, [link, setPlaying])
  useTicker(playing && active && (end > start || open), fps, verbs.tick)
  return useMemo(() => {
    const { tick: _, ...controls } = verbs
    return {
      frame: Math.max(0, step - start),
      count: Math.max(end - start + 1, 0),
      playing,
      fps,
      open,
      state: open ? (playing && active ? 'preparing' : 'idle') : 'ready',
      ...controls,
      setFps,
    }
  }, [step, start, end, open, playing, active, fps, verbs])
}
