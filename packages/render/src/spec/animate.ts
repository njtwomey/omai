/**
 * Headless animation of a figure that plays: walk a clock's steps, draw each figure with the scene backend (a clock of
 * scenes needs no drawing), and write the frames as one self-playing animated SVG or as a GIF (in Node the engine's
 * rasteriser, with the text written as pen strokes). No browser and no DOM: the frames come from the clock, not from a
 * page. WebM needs the browser's video encoder (WebCodecs): `encodeWebm` of `omai-render/animation` takes the same
 * frames there.
 */

import type { Pixels, Scene, Timeline } from 'omai-engine/scene'
import { rasteriseScene, timelineScenes } from '../animation/frames.ts'
import { encodeGif } from '../animation/gif.ts'
import { animatedSvg } from '../animation/svg.ts'
import { type FigureClock, framesClock } from './clock.ts'
import { specToScene } from './scene.ts'
import type { FigureSpec } from './spec.ts'

/** What a clock that can be exported draws: a figure spec or a scene. */
export type Drawable = FigureSpec | Scene

/**
 * A figure as a scene: a spec through the scene backend, a scene as it is.
 *
 * @param figure - A figure spec or a scene.
 * @returns The scene.
 * @example
 * ```ts
 * import { scene } from 'omai-engine/scene'
 * import { asScene } from 'omai-render/spec'
 * asScene(scene(4, 3, [])).width // => 4
 * ```
 */
export function asScene(figure: Drawable): Scene {
  return figure.kind === 'scene' ? figure : specToScene(figure)
}

/**
 * A timeline's frames as a clock of scenes, structure frames drawn on one steady layout (`timelineScenes`): an
 * engine animation on the same contract as every figure that plays.
 *
 * @param timeline - The timeline.
 * @returns The clock of its scenes.
 * @index function An animation timeline as a clock of scenes, for players and headless export.
 * @example
 * ```ts
 * import { scene, sceneTimeline } from 'omai-engine/scene'
 * import { timelineSceneClock } from 'omai-render/spec'
 * timelineSceneClock(sceneTimeline([scene(4, 3, []), scene(8, 6, [])])).at(1).width // => 8
 * ```
 */
export function timelineSceneClock(timeline: Timeline): FigureClock<Scene> {
  const scenes = timelineScenes(timeline)
  return framesClock(
    scenes.length,
    (i) => scenes[Math.min(Math.max(0, i), scenes.length - 1)] as Scene,
    (i) => `step ${timeline.frames[i]?.step ?? i}`,
  )
}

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
export function clockScenes(clock: FigureClock<Drawable>, steps: readonly number[]): Scene[] {
  return steps.map((t) => asScene(clock.at(t)))
}

/** Options of {@link clockAnimatedSvg}, {@link clockGif} and {@link clockFrames}. */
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
  clock: FigureClock<Drawable>,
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
 * rasteriser, with text as pen strokes; in a browser through a canvas), then encoded with one palette. Frames of
 * different sizes (a scene that grows) are drawn on one canvas, each at its own scale from the top left.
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
  clock: FigureClock<Drawable>,
  steps: readonly number[],
  options: ClockExportOptions = {},
): Promise<Uint8Array> {
  return encodeGif(await clockFrames(clock, steps, options), { fps: options.fps ?? 10 })
}

/**
 * The pixel frames of a clock at the given steps, all of one size: the input of `encodeGif` and, in a browser,
 * `encodeWebm`. Each figure is drawn by the scene backend (a spec) or as it is (a scene), on the canvas of the largest.
 *
 * @param clock - The clock.
 * @param steps - The steps to draw.
 * @param options - The output width (default the largest figure's) and the colour mode of scenes (default the site's dark; a
 *   spec carries its own).
 * @returns A promise of the frames.
 * @index function The pixel frames of a figure clock, headless, for GIF or video.
 * @example
 * ```ts
 * import { figure } from 'omai-render/figure'
 * import { clockFrames, figureClock, figureSpec, ruleMark } from 'omai-render/spec'
 * const clock = figureClock(1, (t) => figureSpec({ figure: figure({ width: 40, height: 30 }), panels: [{ id: 'p', marks: [ruleMark({ x: t })] }] }))
 * (await clockFrames(clock, [0, 1])).map((f) => [f.width, f.height]) // => [[40, 30], [40, 30]]
 * ```
 */
export async function clockFrames(
  clock: FigureClock<Drawable>,
  steps: readonly number[],
  options: ClockExportOptions & { readonly mode?: 'light' | 'dark' } = {},
): Promise<Pixels[]> {
  const figures = steps.map((t) => clock.at(t))
  const scenes = figures.map(asScene)
  let width = 0
  let height = 0
  for (const s of scenes) {
    width = Math.max(width, s.width)
    height = Math.max(height, s.height)
  }
  const out: Pixels[] = []
  for (const [i, scene] of scenes.entries()) {
    const f = figures[i]
    const mode = f !== undefined && f.kind === 'figure-spec' ? f.figure.mode : (options.mode ?? 'dark')
    // Fields are sampled nearest: they are painted finer than the frame already, and the rasteriser's bilinear sampling
    // costs about half a second a frame for a 200 pixel field in Node (supersampling smooths the edges anyway).
    const nearest: Scene = {
      ...scene,
      width,
      height,
      children: scene.children.map((c) => (c.kind === 'image' ? { ...c, smoothing: false } : c)),
    }
    out.push(await rasteriseScene(nearest, { mode, ...(options.width === undefined ? {} : { width: options.width }) }))
  }
  return out
}
