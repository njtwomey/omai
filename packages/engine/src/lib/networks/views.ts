/**
 * Views of a row, the raw material of learning without labels: two different corruptions of the same row that keep what
 * the row is, so that an encoder can be asked to give them the same code. What may change is knowledge the user brings.
 * A picture may be turned, scaled, shifted and dimmed a little (`image`); a row of a table may have some of its entries
 * swapped for entries of other rows (`tabular`, the corruption of SCARF, Bahri et al. 2022). The table `viewMakers`
 * holds both, so which views a method uses is a knob of the method.
 */

import { OmaiError } from '../base/index.ts'
import { affineGrid, gridSample } from '../nn/index.ts'
import { foldIn, type Key, normal, randint, uniform } from '../random/index.ts'
import { dict, int, type Option, type OptionTable, optionTable, real } from '../space/index.ts'
import {
  add,
  asTensor,
  concat,
  cos,
  div,
  less,
  mean,
  mul,
  reshape,
  sin,
  sliceAxis,
  sqrt,
  square,
  sub,
  type Tensor,
  type TensorLike,
  takeAlongAxis,
  toFlat,
  transpose,
  type Value,
  where,
} from '../tensor/index.ts'

/** One corrupted view of a batch of rows `[n, d]`, drawn from the key. */
export type ViewOfRows = (x: TensorLike, key: Key) => Tensor

/** A maker of views, told the rows the method is trained on (for their spread and their columns' values). */
export type ViewMaker = (rows: TensorLike) => ViewOfRows

/** What a kind of views asks of the data. */
export interface ViewProperties {
  /** Whether a row is read as a picture, its entries the pixels. */
  readonly images: boolean
}

/** A symmetric draw in `[-1, 1]` of the given shape. */
const around = (key: Key, shape: readonly number[]): Value => sub(mul(uniform(key, shape), 2), 1)

const rowsOf = (x: TensorLike, who: string): Tensor => {
  const t = asTensor(x) as Tensor
  if (t.shape.length !== 2)
    throw new OmaiError('shape', `${who}: the rows must be a matrix [n, d], got [${t.shape.join(', ')}]`)
  return t
}

/** The standard deviation of every entry of the rows about their common mean: the unit of the noise of a picture. */
const spreadOf = (rows: Tensor): number => Math.sqrt(Number(toFlat(mean(square(sub(rows, mean(rows)))))[0]))

/** The shape of a picture held in a row of `d` entries. */
function pictureOf(d: number, height: number, channels: number): { h: number; w: number; c: number } {
  const c = channels
  const h = height > 0 ? height : Math.round(Math.sqrt(d / c))
  const w = d / (h * c)
  if (!(Number.isInteger(w) && w >= 1))
    throw new OmaiError(
      'shape',
      `viewMakers: a row of ${d} entries is not a picture of height ${h} and ${c} channel(s); give height and channels`,
    )
  return { h, w, c }
}

const imageViews: Option<ViewMaker, ViewProperties> = {
  description: 'turn, scale, shear and shift a picture, add noise and change its brightness',
  properties: { images: true },
  space: dict({
    rotation: real(0, Math.PI, { default: 0.2, label: 'largest turn (radians)' }),
    scale: real(0, 0.9, { default: 0.1, label: 'largest change of size' }),
    shift: real(0, 16, { default: 1, label: 'largest shift (pixels)' }),
    shear: real(0, 1, { default: 0.1, label: 'largest shear' }),
    noise: real(0, 5, { default: 0.25, label: 'noise (in spreads of the data)' }),
    intensity: real(0, 1, { default: 0.3, label: 'largest change of brightness' }),
    height: int(0, 4096, { default: 0, label: 'height (0: square)' }),
    channels: int(1, 16, { default: 1, label: 'channels' }),
  }),
  make: (k) => (train) => {
    const rows = rowsOf(train, 'viewMakers')
    const d = rows.shape[1] ?? 0
    const { h, w, c } = pictureOf(d, Number(k['height']), Number(k['channels']))
    const sd = spreadOf(rows)
    const [rotation, scale, shift, shear] = [k['rotation'], k['scale'], k['shift'], k['shear']].map(Number) as [
      number,
      number,
      number,
      number,
    ]
    const [noise, intensity] = [Number(k['noise']), Number(k['intensity'])]
    return (x, key) => {
      const t = rowsOf(x, 'viewMakers')
      const n = t.shape[0] ?? 0
      const u = around(foldIn(key, 0), [n, 5])
      const draw = (i: number): Value => sliceAxis(u, 1, i, i + 1)
      const angle = mul(draw(0), rotation)
      const size = add(1, mul(draw(1), scale))
      const co = div(cos(angle), size)
      const si = div(sin(angle), size)
      const slant = mul(draw(4), shear)
      // The matrix takes output coordinates in [-1, 1] to input ones; h / w keeps a turn a turn on a wide picture.
      const theta = reshape(
        concat(
          [
            co,
            mul(sub(mul(co, slant), si), h / w),
            mul(draw(2), (2 * shift) / w),
            mul(si, w / h),
            add(co, mul(si, slant)),
            mul(draw(3), (2 * shift) / h),
          ],
          1,
        ),
        [n, 2, 3],
      )
      // Pictures are [n, channels, height, width] to the sampler; a row lists them pixel by pixel.
      const picture = transpose(reshape(t, [n, h, w, c]), [0, 3, 1, 2])
      const moved = gridSample(picture, affineGrid(theta, [n, c, h, w]))
      const flat = reshape(transpose(moved, [0, 2, 3, 1]), [n, d])
      const noisy = noise > 0 ? add(flat, mul(normal(foldIn(key, 1), [n, d]), noise * sd)) : flat
      const gain = add(1, mul(around(foldIn(key, 2), [n, 1]), intensity))
      return mul(noisy, gain) as Tensor
    }
  },
}

const tabularViews: Option<ViewMaker, ViewProperties> = {
  description: 'swap some entries of a row for those of other rows, column by column, and add noise',
  properties: { images: false },
  space: dict({
    corrupt: real(0, 1, { default: 0.3, label: 'share of entries swapped' }),
    noise: real(0, 5, { default: 0, label: 'noise (in spreads of the column)' }),
  }),
  make: (k) => (train) => {
    const rows = rowsOf(train, 'viewMakers')
    const count = rows.shape[0] ?? 0
    const corrupt = Number(k['corrupt'])
    const noise = Number(k['noise'])
    const spread = sqrt(mean(square(sub(rows, mean(rows, 0, true))), 0, true))
    return (x, key) => {
      const t = rowsOf(x, 'viewMakers')
      const shape = [t.shape[0] ?? 0, t.shape[1] ?? 0]
      // A row drawn for every entry: the value put there is one the same column takes somewhere in the training rows.
      const other = takeAlongAxis(rows, randint(foldIn(key, 0), shape, 0, count), 0)
      const swapped = where(less(uniform(foldIn(key, 1), shape), corrupt), other, t)
      return (noise > 0 ? add(swapped, mul(normal(foldIn(key, 2), shape), mul(spread, noise))) : swapped) as Tensor
    }
  },
}

/**
 * The views a method without labels learns from: `tabular` (default) swaps a share of a row's entries for the values
 * the same columns take in other rows, and suits any table of numbers; `image` reads a row as a picture (row by row,
 * channels last; a square one-channel picture unless `height` and `channels` say otherwise) and turns, scales, shears
 * and shifts it, adds noise and changes its brightness, taking what lies outside the picture as zero.
 *
 * @index table Augmented views of rows for learning without labels: tabular or image.
 * @example
 * ```ts
 * import { viewMakers } from 'omai-engine/networks'
 * import { key } from 'omai-engine/random'
 * const rows = [[0, 1], [2, 3], [4, 5]]
 * const view = viewMakers.make({ kind: 'tabular', corrupt: 0, noise: 0 })(rows)
 * Array.from(view(rows, key(0)).data) // => [0, 1, 2, 3, 4, 5]
 * viewMakers.names // => ['tabular', 'image']
 * ```
 */
export const viewMakers: OptionTable<ViewMaker, ViewProperties> = optionTable(
  { tabular: tabularViews, image: imageViews },
  { default: 'tabular', label: 'views' },
)
