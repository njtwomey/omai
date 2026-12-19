// Internal: the colour mode an ECharts option was built in. An option's colours are fixed when it is built (light or
// dark tokens resolved into it), so whatever draws it later (an SVG export, a PNG) must draw it in that mode: the
// theme and the background follow the colours, never the other way round. The mode rides on the option under a symbol:
// ECharts and JSON ignore it, and a copy of the option (`{ ...option, animation: false }`) keeps it.

import type { ColourMode } from './tokens.ts'

const BUILT: unique symbol = Symbol('omai-render.built-mode')

/**
 * Note the mode an option was built in.
 *
 * @param option - The option, returned as it is.
 * @param mode - The mode its colours were resolved in.
 * @returns The option.
 */
export function builtIn<O extends object>(option: O, mode: ColourMode): O {
  ;(option as { [BUILT]?: ColourMode })[BUILT] = mode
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
