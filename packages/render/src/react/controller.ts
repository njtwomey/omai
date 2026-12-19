/**
 * What every player drives: the controller a `Player` takes (the frame shown, the frames there are, play, pause, step,
 * seek, rate, and where the run is) and the options of a playback. `useClockPlayback` makes one over any figure clock.
 */

import type { OmaiState } from './settled.ts'

/**
 * What a `Player` drives: the same controls over a precomputed sequence of frames (`usePlayback`,
 * `useTimelinePlayback`, `useClockPlayback`) and over a live algorithm stepped as it plays (`useLiveRun`).
 *
 * @index structure The state and verbs of a playback: `c.frame`, `c.seek(n)`, `c.toggle()`
 */
export interface PlaybackController {
  /** The frame shown. */
  readonly frame: number
  /** The frames available to scrub over (for a live run, the steps computed so far). */
  readonly count: number
  readonly playing: boolean
  /** The target frames per second. */
  readonly fps: number
  /** Whether more frames may come (a live run that has not finished). */
  readonly open: boolean
  readonly play: () => void
  readonly pause: () => void
  readonly toggle: () => void
  readonly step: (dir: 1 | -1) => void
  readonly seek: (frame: number) => void
  readonly setFps: (fps: number) => void
  readonly reset: () => void
  /** Eager (the whole run computed at once and its end shown) against live, when the controller computes anything. */
  readonly eager?: boolean
  /** Switch eager on or off; absent when there is nothing to compute (precomputed frames), and so no button. */
  readonly setEager?: (on: boolean) => void
  /** Reset the page's controls to their defaults; absent when the page has none, and so no button. */
  readonly resetForm?: () => void
  /**
   * Where the run this controller drives is (see `OmaiState`): `preparing` while a live run is being computed towards its
   * end or `maxSteps` (it is playing, or a primed or eager run is filling in the background), `idle` when it is
   * incomplete and nothing is computing (never started, or play stopped: it waits for Play), `ready` once it has ended
   * (and for precomputed frames, at once), `failed` when it was let go of before it ended. The `Player` carries it as `data-omai-state` on its root, so `waitForSettled`
   * waits for the run and not only for the figure beside it. Absent on a controller that does not say: the player then
   * carries no attribute.
   */
  readonly state?: OmaiState
}

/** Options of `usePlayback` and `useClockPlayback`. */
export interface PlaybackOptions {
  /** The target frames per second (default 10). */
  readonly fps?: number
  /** Start over from the first frame at the end (default false: stop on the last frame). */
  readonly loop?: boolean
  /** Start playing at once (default false). A reader who prefers reduced motion gets a paused player whatever this says. */
  readonly autoplay?: boolean
  /**
   * Whether the clock runs (default the ambient `ActiveProvider` value, true without one), with the meaning it has on `useLiveRun` and `useSession`. While false the
   * clock is off and nothing advances; the frame, the rate and `playing` are kept (a player that was playing is still
   * `playing`), and it carries on from where it stood when this is true again, unless the caller paused it meanwhile.
   * Use it for a player on a page that is hidden (a slide that is not showing). A step or a seek by hand still moves.
   */
  readonly active?: boolean
}
