/**
 * Holding an axis still while a figure's data change: the hook that keeps a range across renders, growing it (or not)
 * until a key says the picture is a new one, and the pure rule behind it.
 */

import { useState } from 'react'
import type { Range } from '../figure/aspect.ts'
import { unionRange } from '../figure/limits.ts'

/**
 * What a held range does as the data change: `'union'` grows to cover each new fit and never shrinks; `'initial'`
 * keeps the first fit.
 */
export type HoldMode = 'union' | 'initial'

/**
 * The range to hold after a new fit. A fit with an end that is not finite leaves the held range as it is.
 *
 * @param held - The range held so far, or `undefined` when there is none.
 * @param fit - The range that fits the data now.
 * @param mode - `'union'` (default) or `'initial'`.
 * @returns The range to hold (the same array as `held` when it does not change).
 * @index function Range an axis holds after a new fit.
 * @example
 * ```ts
 * import { heldRange } from 'omai-render/react'
 * heldRange([0, 1], [-1, 0.5]) // => [-1, 1]
 * heldRange([0, 1], [-1, 2], 'initial') // => [0, 1]
 * ```
 */
export function heldRange(held: Range | undefined, fit: Range, mode: HoldMode = 'union'): Range {
  if (held === undefined) return fit
  if (mode === 'initial' || !(Number.isFinite(fit[0]) && Number.isFinite(fit[1]))) return held
  const next = unionRange([held, fit]) ?? fit
  return next[0] === held[0] && next[1] === held[1] ? held : next
}

/**
 * An axis range that holds still while the data change, so a recomputed picture does not rescale under the reader. It
 * restarts from the current fit whenever `key` changes (a new dataset, another model).
 *
 * @param fit - The range that fits the data of this render.
 * @param key - What the held range belongs to (default: never restarts).
 * @param mode - `'union'` (default) grows with the data; `'initial'` keeps the first fit.
 * @returns The range to give the axis as its `limits`.
 * @index function React hook: an axis range that holds still while the data change.
 * @example
 * ```ts
 * import { useHeldRange } from 'omai-render/react'
 * import { fitRange } from 'omai-render/figure'
 * // In a component: const y = useHeldRange(fitRange(values), dataset)
 * typeof useHeldRange // => 'function'
 * ```
 */
export function useHeldRange(fit: Range, key: string | number = '', mode: HoldMode = 'union'): Range {
  const [state, setState] = useState<{ readonly key: string | number; readonly range: Range }>({ key, range: fit })
  const range = heldRange(state.key === key ? state.range : undefined, fit, mode)
  if (state.key !== key || range !== state.range) setState({ key, range })
  return range
}
