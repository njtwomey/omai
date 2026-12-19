/**
 * The playback of a figure clock through a link store: the step the linked figures show is the store's `step`, and
 * the controller a `Player` takes moves it (play, step, seek, scrub). A live clock is advanced when play reaches its
 * end, so the run is computed as it is watched.
 */

import { useCallback, useMemo, useState } from 'react'
import type { LinkStore } from '../../figure/linking.ts'
import type { FigureClock } from '../../spec/clock.ts'
import { useLinkState } from '../interaction/useLinkState.ts'
import { type PlaybackController, useTicker } from '../usePlayback.ts'

/** Options of {@link useClockPlayback}. */
export interface ClockPlaybackOptions {
  /** The target frames per second (default 10). */
  readonly fps?: number
  /** Steps of the run per frame (default 1). */
  readonly stride?: number
  /** Start over at the start when play reaches the end of a finished run (default false: stop). */
  readonly loop?: boolean
}

/**
 * Play a figure clock through a link store: the controller's frame is the store's `step` less the clock's start, so
 * every figure on the store shows the same step, and seeking, stepping and the scrubber all write that one step. Play
 * ticks from the animation frames; at the end of a live clock it advances the run instead of stopping.
 *
 * @param link - The store the linked figures share (its `step` is the playhead; absent means the clock's end).
 * @param clock - The clock: the figure at each step.
 * @param options - Rate, stride and looping.
 * @returns The controller for a `Player`.
 * @index function React hook: play a figure clock through a link store's shared step.
 */
export function useClockPlayback(
  link: LinkStore,
  clock: FigureClock,
  options: ClockPlaybackOptions = {},
): PlaybackController {
  const state = useLinkState(link)
  const [playing, setPlaying] = useState(false)
  const [fps, setFps] = useState(options.fps ?? 10)
  const stride = Math.max(1, Math.round(options.stride ?? 1))
  const end = clock.end()
  const open = clock.open?.() ?? false
  const step = Math.min(state.step ?? end, end)
  const seekStep = useCallback(
    (t: number): void => link.set({ step: Math.min(Math.max(Math.round(t), clock.start), clock.end()) }),
    [link, clock],
  )
  useTicker(playing, fps, (n) => {
    const now = link.get().step ?? clock.end()
    const next = now + n * stride
    if (next > clock.end() && clock.open?.() === true) clock.advance?.(next - clock.end())
    if (next <= clock.end()) link.set({ step: next })
    else if (options.loop === true && clock.open?.() !== true) link.set({ step: clock.start })
    else {
      link.set({ step: clock.end() })
      setPlaying(false)
    }
  })
  return useMemo(
    () => ({
      frame: step - clock.start,
      count: Math.max(end - clock.start + 1, 1),
      playing,
      fps,
      open,
      play: () => setPlaying(true),
      pause: () => setPlaying(false),
      toggle: () => setPlaying((p) => !p),
      step: (dir: 1 | -1) => {
        setPlaying(false)
        seekStep(step + dir * stride)
      },
      seek: (frame: number) => seekStep(clock.start + frame),
      setFps,
      reset: () => {
        setPlaying(false)
        seekStep(clock.start)
      },
    }),
    [step, end, open, playing, fps, stride, clock, seekStep],
  )
}
