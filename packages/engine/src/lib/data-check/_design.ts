/**
 * The features of a frame as the numeric matrix a model reads: numbers standardised by a reference frame (a gap sits at
 * the mean and has a column that says so), categories one column per level with one more for a gap or a new level.
 */

import { meanOf, varianceOf } from '../base/index.ts'
import {
  concat,
  div,
  fromStorage,
  isnan,
  oneHot,
  stack,
  sub,
  type Tensor,
  tensor,
  toFlat,
  where,
} from '../tensor/index.ts'
import { columnOf, type Frame, type FrameColumn } from './_frame.ts'

/** The columns a model may read: not the target, not text, not those left out. */
export function featureColumns(frame: Frame, skip: ReadonlySet<string>): FrameColumn[] {
  return frame.columns.filter((c) => c.type !== 'text' && c.name !== frame.target && !skip.has(c.name))
}

/** The columns of the block that one feature makes. */
function block(like: FrameColumn, own: FrameColumn): Tensor[] {
  const values = tensor(Array.from(own.values))
  if (like.type === 'categorical') {
    const other = like.levels.length
    const codes = toFlat(where(isnan(values), other, values) as Tensor).map((v) => Math.min(v, other))
    return [oneHot(tensor(codes, { dtype: 'int32' }), other + 1) as Tensor]
  }
  const present = Array.from(like.values).filter((v) => !Number.isNaN(v))
  const mean = present.length > 0 ? meanOf(present) : 0
  const sd = Math.sqrt(present.length > 0 ? varianceOf(present) : 0) || 1
  const z = where(isnan(values), 0, div(sub(values, mean), sd)) as Tensor
  const columns = [stack([z], 1) as Tensor]
  if (present.length < like.values.length) columns.push(stack([where(isnan(values), 1, 0) as Tensor], 1) as Tensor)
  return columns
}

/** The design matrix `[n, p]` of `frame`, coded and scaled as `reference` is; `p` is 0 when there is no feature. */
export function designOf(reference: Frame, frame: Frame, skip: ReadonlySet<string>): Tensor {
  const blocks = featureColumns(reference, skip).flatMap((like) => block(like, columnOf(frame, like.name) ?? like))
  return blocks.length === 0 ? fromStorage(new Float64Array(0), [frame.n, 0], 'float64') : (concat(blocks, 1) as Tensor)
}
