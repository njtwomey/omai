// Internal: the colour mode and the size an ECharts option was built for. An option's colours are fixed when it is built
// (light or dark tokens resolved into it), so whatever draws it later (an SVG export, a PNG) must draw it in that mode:
// the theme and the background follow the colours, never the other way round. A builder that pins its plotting boxes in
// pixels (`cartesian`, `subplots`, the figure spec) also fixes the size: drawn into a smaller box, the grid would run
// off the picture, so an export draws it at its own size and scales it. Both ride on the option under symbols: ECharts and
// JSON ignore them, and a copy of the option (`{ ...option, animation: false }`) keeps them.

import type { ColourMode } from './tokens.ts'

const BUILT: unique symbol = Symbol('omai-render.built-mode')
const SIZE: unique symbol = Symbol('omai-render.built-size')

/** The size in pixels an option was laid out for. */
export interface BuiltSize {
  readonly width: number
  readonly height: number
}

/**
 * Note the mode an option was built in, and the size it was laid out for when its boxes are pinned in pixels.
 *
 * @param option - The option, returned as it is.
 * @param mode - The mode its colours were resolved in.
 * @param size - The width and height of the figure it was laid out in, if its boxes are pinned.
 * @returns The option.
 */
export function builtIn<O extends object>(option: O, mode: ColourMode, size?: BuiltSize): O {
  ;(option as { [BUILT]?: ColourMode })[BUILT] = mode
  if (size !== undefined) builtAt(option, size)
  return option
}

/**
 * Note the size an option was laid out for (its boxes pinned in pixels for a figure of that size).
 *
 * @param option - The option, returned as it is.
 * @param size - The width and height of the figure.
 * @returns The option.
 */
export function builtAt<O extends object>(option: O, size: BuiltSize): O {
  ;(option as { [SIZE]?: BuiltSize })[SIZE] = { width: size.width, height: size.height }
  return option
}

/**
 * The mode an option was built in, if a builder noted it.
 *
 * @param option - The option.
 * @returns The mode, or undefined for an option written by hand.
 */
export function builtMode(option: object): ColourMode | undefined {
  return (option as { [BUILT]?: ColourMode })[BUILT]
}

/**
 * The size an option was laid out for, if a builder noted it.
 *
 * @param option - The option.
 * @returns The size, or undefined for an option that fills whatever box it is drawn in.
 */
export function builtSize(option: object): BuiltSize | undefined {
  return (option as { [SIZE]?: BuiltSize })[SIZE]
}
