/**
 * Per-sample scalars shaped to broadcast against a batch of samples, for the functions that take a time or a noise level
 * per row (internal).
 */

import { OmaiError } from '../base/index.ts'
import { full, reshape, tensor, type Value } from '../tensor/index.ts'

/**
 * A column of one number per sample, shaped `[N, 1, ...]` to broadcast against samples of the given shape.
 *
 * @param values - One number for every sample, or one per sample.
 * @param shape - The shape of the samples `[N, ...]`.
 * @param fn - A function applied to each number (default the identity).
 * @returns The column.
 * @throws OmaiError with code `shape` when the numbers are not one per sample.
 */
export function sampleColumn(
  values: number | readonly number[],
  shape: readonly number[],
  fn: (v: number) => number = (v) => v,
): Value {
  const n = shape[0] ?? 1
  const tail = shape.slice(1).map(() => 1)
  if (typeof values === 'number') return full([n, ...tail], fn(values))
  if (values.length !== n) throw new OmaiError('shape', `expected one number per sample (${n}), got ${values.length}`)
  return reshape(tensor(values.map(fn)), [n, ...tail])
}
