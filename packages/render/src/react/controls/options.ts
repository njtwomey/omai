/**
 * Options of choice controls: bare values or labelled options normalised to labelled ones, cycling to the previous or
 * next enabled option with wrap-around, and the sizing a set of labels needs: segments or a dropdown, and how wide.
 */

import { plainText } from '../../maths/inline.ts'

/** A value a choice can take. */
export type OptionValue = string | number | boolean

/** An option as given: a bare value, or a value with a label (and an optional note). */
export type OptionInput<T extends OptionValue> =
  | T
  | { readonly value: T; readonly label?: string; readonly description?: string; readonly disabled?: boolean }

/** An option with its label filled in. */
export interface ChoiceOption<T extends OptionValue> {
  readonly value: T
  readonly label: string
  readonly description?: string
  readonly disabled?: boolean
}

/**
 * Options with labels: a bare value is labelled by its text.
 *
 * @param options - The options as given.
 * @returns The options with labels.
 */
export function normaliseOptions<T extends OptionValue>(options: readonly OptionInput<T>[]): ChoiceOption<T>[] {
  return options.map((o) =>
    typeof o === 'object' ? { ...o, label: o.label ?? String(o.value) } : { value: o, label: String(o) },
  )
}

/**
 * The value `dir` places from `value` among the enabled options, wrapping around the ends (the previous and next
 * arrows of a select). A value not among the options moves to the first or last option.
 *
 * @param options - The options.
 * @param value - The current value.
 * @param dir - Next (`1`) or previous (`-1`).
 * @returns The value to move to, or `undefined` when no option is enabled.
 */
export function cycleOption<T extends OptionValue>(
  options: readonly ChoiceOption<T>[],
  value: T,
  dir: 1 | -1,
): T | undefined {
  const enabled = options.filter((o) => o.disabled !== true)
  if (enabled.length === 0) return undefined
  const at = enabled.findIndex((o) => o.value === value)
  if (at < 0) return (dir > 0 ? enabled[0] : enabled[enabled.length - 1])?.value
  return enabled[(at + dir + enabled.length) % enabled.length]?.value
}

// A segment longer than this is cut off; the segments together, with two characters of padding each, must stay under the
// second; a dropdown label up to the first fits the default width, and one past the third takes the whole row.
const MAX_SEGMENT_LABEL = 10
const MAX_SEGMENTS_TEXT = 24
const FILL_WIDTH_LABEL = 40

// The characters a label draws: TeX counts as what it typesets.
const lengths = (labels: readonly string[]): number[] => labels.map((label) => [...plainText(label)].length)

/**
 * Whether labels read well as segments side by side, which is how `Choice` draws them: none longer than 10 characters,
 * and together, counting two characters of padding each, no longer than 24. Otherwise `Choice` draws a dropdown.
 *
 * @param labels - The labels.
 * @returns True when they fit.
 * @example
 * ```ts
 * import { fitsSideBySide } from 'omai-render/react'
 * fitsSideBySide(['banana', 'two modes']) // => true
 * fitsSideBySide(['one shared start', 'spread across the plane']) // => false
 * ```
 */
export function fitsSideBySide(labels: readonly string[]): boolean {
  const n = lengths(labels)
  return n.every((l) => l <= MAX_SEGMENT_LABEL) && n.reduce((sum, l) => sum + l + 2, 0) <= MAX_SEGMENTS_TEXT
}

/**
 * The width a dropdown needs to show its longest label, when it is not given one: the default for labels up to 10
 * characters, the content's up to 40, the whole row beyond.
 *
 * @param labels - The labels.
 * @returns `undefined` (the default width), `'auto'` or `'fill'`.
 * @example
 * ```ts
 * import { dropdownWidth } from 'omai-render/react'
 * dropdownWidth(['a', 'b']) // => undefined
 * dropdownWidth(['spread across the plane']) // => 'auto'
 * ```
 */
export function dropdownWidth(labels: readonly string[]): 'auto' | 'fill' | undefined {
  const longest = Math.max(0, ...lengths(labels))
  if (longest <= MAX_SEGMENT_LABEL) return undefined
  return longest <= FILL_WIDTH_LABEL ? 'auto' : 'fill'
}
