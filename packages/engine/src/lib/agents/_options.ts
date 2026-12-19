/**
 * The ranges of the numbers an agent takes, checked where its options are read: a discount in [0, 1], a step size in
 * (0, 1], a probability in [0, 1], a learning rate above 0. The names of the options are checked by each factory
 * (`checkOptions`); these are their values.
 */

import { OmaiError } from '../base/index.ts'

/** A range: its ends and which of them it holds. */
export type OptionRange = 'discount' | 'step' | 'probability' | 'positive' | 'nonnegative'

const RANGES: Readonly<Record<OptionRange, { readonly test: (v: number) => boolean; readonly words: string }>> = {
  discount: { test: (v) => v >= 0 && v <= 1, words: 'in [0, 1]' },
  step: { test: (v) => v > 0 && v <= 1, words: 'in (0, 1]' },
  probability: { test: (v) => v >= 0 && v <= 1, words: 'in [0, 1]' },
  positive: { test: (v) => v > 0, words: 'above 0' },
  nonnegative: { test: (v) => v >= 0, words: 'at least 0' },
}

/**
 * Refuse an option whose number is out of its range (an option not given, or given as a schedule or a rule rather
 * than a number, is not checked here).
 *
 * @param name - The agent, for the message.
 * @param options - Its options.
 * @param ranges - The range of each option checked.
 * @throws OmaiError with code `value` for a number out of its range (NaN included).
 */
export function checkRanges(name: string, options: object, ranges: Readonly<Record<string, OptionRange>>): void {
  for (const [key, range] of Object.entries(ranges)) {
    const v = (options as Readonly<Record<string, unknown>>)[key]
    if (typeof v !== 'number') continue
    const { test, words } = RANGES[range]
    if (!test(v)) throw new OmaiError('value', `${name}: ${key} must be ${words}, got ${String(v)}`)
  }
}
