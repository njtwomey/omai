/**
 * Headless animation of a figure that plays: walk a clock's steps, draw each figure with the scene backend, and write
 * the frames as one self-playing animated SVG (text and all) or as a GIF (the engine's rasteriser, which leaves text
 * out in Node). No browser and no DOM: the frames come from the spec, not from a page.
 */

import type { Scene } from 'omai-engine/scene'
import { rasteriseScene } from '../animation/frames.ts'
import { encodeGif } from '../animation/gif.ts'
import { animatedSvg } from '../animation/svg.ts'
import type { FigureClock } from './clock.ts'
import { specToScene } from './scene.ts'

/**
 * The scenes of a clock at the given steps, one per step, drawn by the scene backend.
 *
 * @param clock - The clock.
 * @param steps - The steps (see `clockSteps`).
 * @returns The scenes.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { clockScenes, figureClock, figureSpec, ruleMark } from 'omai-render/spec'
 * const clock = figureClock(3, (t) => figureSpec({ figure: figure({ width: 200, height: 100 }), panels: [{ id: 'p', marks: [ruleMark({ x: t })] }] }))
 * clockScenes(clock, [0, 3]).length // => 2
 * ```
 */
export function clockScenes(clock: FigureClock, steps: readonly number[]): Scene[] {
  return steps.map((t) => specToScene(clock.at(t)))
}

/** Options of {@link clockAnimatedSvg} and {@link clockGif}. */
export interface ClockExportOptions {
  /** Frames per second (default 10). */
  readonly fps?: number
  /** Play once and hold the last frame (animated SVG only; default false: loop). */
  readonly once?: boolean
  /** Output width in pixels (GIF only; default the figure's). */
  readonly width?: number
}

/**
 * A clock as one self-playing animated SVG: every step's figure drawn by the scene backend and shown in turn by CSS
 * keyframes, with its text, headless.
 *
 * @param clock - The clock.
 * @param steps - The steps to show (see `clockSteps`).
 * @param options - Frames per second and looping.
 * @returns The SVG text.
 * @index function A playing figure as a self-playing animated SVG, headless: `clockAnimatedSvg(clock, steps)`.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { clockAnimatedSvg, figureClock, figureSpec, ruleMark } from 'omai-render/spec'
 * const clock = figureClock(3, (t) => figureSpec({ figure: figure({ width: 200, height: 100 }), panels: [{ id: 'p', marks: [ruleMark({ x: t })] }] }))
 * clockAnimatedSvg(clock, [0, 1, 2]).includes('@keyframes') // => true
 * ```
 */
export function clockAnimatedSvg(
  clock: FigureClock,
  steps: readonly number[],
  options: ClockExportOptions = {},
): string {
  return animatedSvg(clockScenes(clock, steps), {
    fps: options.fps ?? 10,
    ...(options.once === true ? { once: true } : {}),
  })
}

/**
 * A clock as an animated GIF: every step's figure drawn by the scene backend and rasterised (in Node by the engine's
 * rasteriser, which leaves out text; in a browser through a canvas, with text), then encoded with one palette.
 *
 * @param clock - The clock.
 * @param steps - The steps to show (see `clockSteps`).
 * @param options - Frames per second and output width.
 * @returns A promise of the GIF's bytes.
 * @index function A playing figure as a GIF, headless: `await clockGif(clock, steps)`.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { clockGif, figureClock, figureSpec, ruleMark } from 'omai-render/spec'
 * const clock = figureClock(1, (t) => figureSpec({ figure: figure({ width: 40, height: 30 }), panels: [{ id: 'p', marks: [ruleMark({ x: t })] }] }))
 * new TextDecoder().decode((await clockGif(clock, [0, 1])).slice(0, 6)) // => 'GIF89a'
 * ```
 */
export async function clockGif(
  clock: FigureClock,
  steps: readonly number[],
  options: ClockExportOptions = {},
): Promise<Uint8Array> {
  const frames = []
  for (const t of steps) {
    const spec = clock.at(t)
    const scene = specToScene(spec)
    // Fields are sampled nearest: they are painted finer than the frame already, and the rasteriser's bilinear sampling
    // costs about half a second a frame for a 200 pixel field in Node (supersampling smooths the edges anyway).
    const nearest: Scene = {
      ...scene,
      children: scene.children.map((c) => (c.kind === 'image' ? { ...c, smoothing: false } : c)),
    }
    frames.push(
      await rasteriseScene(nearest, {
        mode: spec.figure.mode,
        ...(options.width === undefined ? {} : { width: options.width }),
      }),
    )
  }
  return encodeGif(frames, { fps: options.fps ?? 10 })
}
