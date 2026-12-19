/**
 * The curve-family options of the curves and sweep panels (many runs faint with their mean in bold, bands between a
 * lower and an upper path, a truth line, log axes, reference slopes, event marks, fixed y limits) and the small readers
 * of them; `channels.ts` draws the families as figure specs.
 */

import type { Run } from 'omai-engine/trace'
import type { BandSpec, EventMarks, ReferenceSlope, TruthLine } from './layout.ts'

/** The curve-family options of a panel: the fields the layout's `curves` and `sweep` panels share, whichever apply. */
export interface FamilyOptions {
  readonly runs?: boolean
  readonly bands?: readonly BandSpec[]
  readonly truth?: TruthLine
  readonly log?: 'x' | 'y' | 'xy'
  readonly slopes?: readonly ReferenceSlope[]
  readonly events?: readonly EventMarks[]
  /** Fix the vertical axis to `[low, high]`. */
  readonly yLimits?: readonly [number, number]
}

/**
 * Whether a panel asks for any curve family beyond plain overlaid curves.
 *
 * @param options - The panel's family options.
 * @returns True when any family is asked for.
 */
export function hasFamily(options: FamilyOptions): boolean {
  return (
    options.runs === true ||
    (options.bands?.length ?? 0) > 0 ||
    options.truth !== undefined ||
    options.log !== undefined ||
    (options.slopes?.length ?? 0) > 0 ||
    (options.events?.length ?? 0) > 0 ||
    options.yLimits !== undefined
  )
}

/**
 * The axes a `log` option asks to be logarithmic.
 *
 * @param log - The panel's `log` option (`'x'`, `'y'`, `'xy'` or none).
 * @returns Whether the x axis and whether the y axis are logarithmic.
 */
export function logAxes(log: FamilyOptions['log']): { readonly x: boolean; readonly y: boolean } {
  return { x: log === 'x' || log === 'xy', y: log === 'y' || log === 'xy' }
}

/** A run with its label (the variant's), as the family builders take it. */
export interface LabelledRun {
  readonly label: string
  readonly run: Run
}
