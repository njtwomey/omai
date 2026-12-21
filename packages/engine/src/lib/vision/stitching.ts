/**
 * Overlapping tiles and stitching: cut a large picture into tiles of one size that share a margin, work on each, and put
 * the results back together, cross-fading where they overlap so that no seam shows. This is how segmentation of large
 * images and sliced detection are done.
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  arange,
  div,
  equal,
  full,
  minimum,
  mul,
  pad,
  primalOf,
  promoteFloat,
  reshape,
  sin,
  sliceAxis,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channelSources,
  channels,
  channelWriter,
  runAlgorithm,
  stepChannel,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  traceTarget,
  valueTypes,
  withContract,
} from '../trace/index.ts'

const concrete = (x: Value): Tensor => primalOf(x) as Tensor

/** Tiles cut from a picture. */
export interface Tiles {
  /** `[n, th, tw]` or `[n, th, tw, c]`, row by row across the picture. */
  readonly tiles: Tensor
  /** Each tile's top-left corner in the picture, `[top, left]`: a point `(x, y)` of tile `k` is `(x + left, y + top)`. */
  readonly offsets: readonly (readonly [number, number])[]
  /** The picture's `[height, width]`. */
  readonly size: readonly [number, number]
}

/** Options of {@link cutTiles}. */
export interface CutTilesOptions {
  /** A tile's side, or its `[height, width]`. */
  readonly size: number | readonly [number, number]
  /** How many pixels neighbouring tiles share (default 0). */
  readonly overlap?: number | readonly [number, number]
  /** The value of padding where a tile runs past the picture (default 0). */
  readonly fill?: number
  /**
   * The last tile of a row or column: `shift` moves it back to end at the edge (default, as SAHI's slices), `pad` keeps the
   * stride and pads what runs past the edge (as whole-slide pipelines do, so every tile is on one grid).
   */
  readonly edge?: 'shift' | 'pad'
}

const pair = (v: number | readonly [number, number]): readonly [number, number] => (typeof v === 'number' ? [v, v] : v)

/** Where the tiles start along an axis: every stride from 0, the last one flush with the far edge or (`pad`) on the stride. */
function starts(length: number, tile: number, overlap: number, edge: 'shift' | 'pad'): number[] {
  const out = [0]
  const stride = tile - overlap
  for (let at = 0; at + tile < length; ) {
    at = edge === 'pad' ? at + stride : Math.min(at + stride, length - tile)
    out.push(at)
  }
  return out
}

/**
 * Cut a picture into tiles of one size that overlap. Tiles advance by the size less the overlap; the last of a row or
 * column is moved back to end at the picture's edge, so every pixel is in some tile and none runs past the edge (only a
 * picture smaller than a tile is padded), or with `edge: 'pad'` stays on the stride and is padded past the edge.
 *
 * @param x - Image `[h, w]` or `[h, w, c]`.
 * @param options - The tile's size, the overlap, the padding value and what the last tile does at the edge.
 * @returns The tiles, their corners and the picture's size.
 * @throws OmaiError with code `shape` for a wrong rank, `value` for a size that is not a positive whole number or an
 *   overlap that is not less than it.
 * @concept tiling
 * @index function Cut a picture into overlapping tiles.
 * @example
 * ```ts
 * import { toArray } from 'omai-engine/tensor'
 * import { cutTiles } from 'omai-engine/vision'
 * const cut = cutTiles([[1, 2, 3, 4, 5]], { size: [1, 3], overlap: [0, 1] })
 * toArray(cut.tiles) // => [[[1, 2, 3]], [[3, 4, 5]]]
 * cut.offsets // => [[0, 0], [0, 2]]
 * ```
 */
export function cutTiles(x: TensorLike, options: CutTilesOptions): Tiles {
  const image = concrete((promoteFloat(x) as [Value])[0])
  const rank = image.shape.length
  if (rank !== 2 && rank !== 3) throw new OmaiError('shape', 'cutTiles: images are [h, w] or [h, w, c]')
  const [h = 0, w = 0] = image.shape
  const [th, tw] = pair(options.size)
  const [oh, ow] = pair(options.overlap ?? 0)
  const whole = (v: number): boolean => Number.isInteger(v) && v >= 0
  if (!(whole(th) && whole(tw) && th > 0 && tw > 0 && h > 0 && w > 0))
    throw new OmaiError('value', `cutTiles: sizes must be positive whole numbers, got tiles of ${th} by ${tw}`)
  if (!(whole(oh) && whole(ow) && oh < th && ow < tw))
    throw new OmaiError('value', `cutTiles: the overlap must be less than the tile, got ${oh} and ${ow}`)
  const edge = options.edge ?? 'shift'
  if (edge !== 'shift' && edge !== 'pad') throw new OmaiError('value', `cutTiles: no edge ${String(edge)}`)
  const offsets = starts(h, th, oh, edge).flatMap((top) =>
    starts(w, tw, ow, edge).map((left): [number, number] => [top, left]),
  )
  const tiles = offsets.map(([top, left]) => {
    const [kh, kw] = [Math.min(th, h - top), Math.min(tw, w - left)]
    const cut = concrete(sliceAxis(sliceAxis(image, 0, top, top + kh), 1, left, left + kw))
    const widths: [number, number][] = [
      [0, th - kh],
      [0, tw - kw],
    ]
    if (rank === 3) widths.push([0, 0])
    return pad(cut, widths, options.fill ?? 0)
  })
  return { tiles: concrete(stack(tiles, 0)), offsets, size: [h, w] }
}

/**
 * How many tiles cover each pixel of the picture: 1 where tiles do not overlap, more in the shared margins (the count a
 * plain average of the tiles divides by).
 *
 * @param cut - Tiles as {@link cutTiles} gives them.
 * @returns `[h, w]`, the number of tiles over each pixel.
 * @throws OmaiError with code `shape` for tiles of a wrong rank or not as many as the offsets.
 * @concept tiling
 * @index function How many overlapping tiles cover each pixel.
 * @example
 * ```ts
 * import { toArray } from 'omai-engine/tensor'
 * import { cutTiles, tileCoverage } from 'omai-engine/vision'
 * toArray(tileCoverage(cutTiles([[1, 2, 3, 4, 5]], { size: [1, 3], overlap: [0, 1] }))) // => [[1, 1, 2, 1, 1]]
 * ```
 */
export function tileCoverage(cut: Tiles): Tensor {
  const [n = 0, th = 0, tw = 0] = cut.tiles.shape
  if (cut.tiles.shape.length !== 3 && cut.tiles.shape.length !== 4)
    throw new OmaiError('shape', 'tileCoverage: tiles are [n, th, tw] or [n, th, tw, c]')
  if (cut.offsets.length !== n)
    throw new OmaiError('shape', `tileCoverage: ${n} tiles and ${cut.offsets.length} offsets`)
  const [h, w] = cut.size
  const each = cut.offsets.map(([top, left]) => {
    const [kh, kw] = [Math.max(0, Math.min(th, h - top)), Math.max(0, Math.min(tw, w - left))]
    return pad(full([kh, kw], 1), [
      [top, h - top - kh],
      [left, w - left - kw],
    ])
  })
  return concrete(sum(stack(each, 0), 0))
}

/** How tiles are mixed where they overlap. */
export type TileBlend = 'linear' | 'hann' | 'mean'

/**
 * The weight of each pixel of a tile when tiles are stitched: `linear` rises from the edges to the middle (a straight
 * cross-fade over an overlap of up to half a tile), `hann` is a raised cosine (a smoother one) and `mean` weighs every
 * pixel alike (an average, with a step at each tile's edge when the tiles disagree).
 *
 * @param size - The tile's `[height, width]`.
 * @param blend - The window (default 'linear').
 * @returns `[th, tw]`, all positive.
 * @throws OmaiError with code `value` for a bad size or an unknown window.
 * @concept tiling
 * @index function The blending window of a tile.
 * @example
 * ```ts
 * import { toArray } from 'omai-engine/tensor'
 * import { tileWindow } from 'omai-engine/vision'
 * toArray(tileWindow([1, 4])) // => [[1, 2, 2, 1]]
 * ```
 */
export function tileWindow(size: readonly [number, number], blend: TileBlend = 'linear'): Tensor {
  const [th, tw] = size
  if (!(Number.isInteger(th) && Number.isInteger(tw) && th > 0 && tw > 0))
    throw new OmaiError('value', `tileWindow: sizes must be positive whole numbers, got ${th} by ${tw}`)
  if (blend !== 'linear' && blend !== 'hann' && blend !== 'mean')
    throw new OmaiError('value', `tileWindow: no blend ${String(blend)}`)
  if (blend === 'mean') return concrete(full([th, tw], 1))
  const side = (n: number): Value => {
    const i = arange(n)
    return blend === 'linear' ? minimum(add(i, 1), sub(n, i)) : square(sin(mul(add(i, 0.5), Math.PI / n)))
  }
  return concrete(mul(reshape(side(th), [th, 1]), reshape(side(tw), [1, tw])))
}

/** What {@link stitchAlgorithm} stitches. */
export interface StitchOptions {
  /** `[n, th, tw]` or `[n, th, tw, c]`: the tiles, or a result for each (a mask, class probabilities). */
  readonly tiles: TensorLike
  /** Each tile's top-left corner, `[top, left]`. */
  readonly offsets: readonly (readonly [number, number])[]
  /** The picture's `[height, width]`; parts of tiles beyond it are dropped. */
  readonly size: readonly [number, number]
  /** The window (default 'linear'). */
  readonly blend?: TileBlend
}

/** Where {@link stitchAlgorithm} is. */
export interface StitchState {
  readonly step: number
  /** The weighted sum of the tiles added, `[h, w, c]`. */
  readonly total: Tensor
  /** The sum of their weights, `[h, w]`. */
  readonly weight: Tensor
}

/** What {@link stitchAlgorithm} writes. */
export interface StitchChannels {
  readonly 'stitch/tile': CountSteps
  readonly 'stitch/offset': TensorSteps<'int32'>
  readonly 'stitch/weight': TensorSteps
  readonly 'stitch/image': TensorSteps
}

/**
 * The channels of {@link stitchAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { stitchChannels } from 'omai-engine/vision'
 * Object.keys(stitchChannels)[0] // => 'stitch/tile'
 * ```
 */
export const stitchChannels: ChannelTable<StitchChannels> = {
  'stitch/tile': stepChannel('the tile added', valueTypes.integer()),
  'stitch/offset': stepChannels.int32('its top-left corner, top then left', 'coordinates'),
  'stitch/weight': stepChannels.float64('the weight each pixel has gathered', 'height', 'width'),
  'stitch/image': stepChannels.float64('the picture so far, 0 where no tile has been', 'height', 'width', 'channels'),
}

const weighted = (total: Tensor, weight: Tensor): Tensor => {
  const [h = 0, w = 0] = weight.shape
  return concrete(div(total, reshape(where(equal(weight, 0), 1, weight), [h, w, 1])))
}

/**
 * Stitch tiles back into a picture, one tile per step: each is added to a running weighted sum under its window, and the
 * picture is the sum over the weights. The tile, where it went, the weights and the picture so far are written at every
 * step.
 *
 * @param options - The tiles, their corners, the picture's size and the window.
 * @returns The algorithm; it is done when every tile has been added.
 * @throws OmaiError with code `shape` for tiles of a wrong rank or not as many as the offsets, `value` for an offset
 *   outside the picture.
 * @concept tiling
 * @index algorithm Stitch overlapping tiles, one per step.
 * @example
 * ```ts
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { cutTiles, stitchAlgorithm } from 'omai-engine/vision'
 * const cut = cutTiles([[1, 2, 3, 4, 5]], { size: [1, 3], overlap: [0, 1] })
 * runAlgorithm(stitchAlgorithm(cut), { maxSteps: 2 }).state.step // => 2
 * ```
 */
export function stitchAlgorithm(options: StitchOptions): Algorithm<StitchState, keyof StitchChannels> {
  const tiles = concrete((promoteFloat(options.tiles) as [Value])[0])
  const rank = tiles.shape.length
  if (rank !== 3 && rank !== 4) throw new OmaiError('shape', 'stitch: tiles are [n, th, tw] or [n, th, tw, c]')
  const [n = 0, th = 0, tw = 0, c = 1] = tiles.shape
  const [h, w] = options.size
  if (options.offsets.length !== n)
    throw new OmaiError('shape', `stitch: ${n} tiles and ${options.offsets.length} offsets`)
  if (!(Number.isInteger(h) && Number.isInteger(w) && h > 0 && w > 0))
    throw new OmaiError('value', `stitch: the picture's size must be positive whole numbers, got ${h} by ${w}`)
  const inside = (v: number, limit: number): boolean => Number.isInteger(v) && v >= 0 && v < limit
  const outside = options.offsets.find(([top, left]) => !(inside(top, h) && inside(left, w)))
  if (outside !== undefined) throw new OmaiError('value', `stitch: offset ${outside.join(', ')} is outside the picture`)
  const blend = options.blend ?? 'linear'
  const window = tileWindow([th, tw], blend)
  // A pixel that is not a number spreads into the sum: the run says so when it ends.
  const lost = !(toFlat(tiles) as readonly number[]).every(Number.isFinite)
  const uncovered = (weight: Tensor): number => (toFlat(weight) as readonly number[]).filter((v) => v === 0).length
  return {
    name: 'vision/stitch',
    config: { tiles: n, height: h, width: w, blend },
    schema: withContract(channels({}), channelSources(stitchChannels)),
    init: () => ({ step: 0, total: zeros([h, w, c]), weight: zeros([h, w]) }),
    step: (state, ctx) => {
      if (state.step >= n) return state
      const k = state.step
      const [top, left] = options.offsets[k] as readonly [number, number]
      const [kh, kw] = [Math.min(th, h - top), Math.min(tw, w - left)]
      const part = (x: Value): Value => sliceAxis(sliceAxis(x, 0, 0, kh), 1, 0, kw)
      const into: [number, number][] = [
        [top, h - top - kh],
        [left, w - left - kw],
      ]
      const tile = reshape(sliceAxis(tiles, 0, k, k + 1), [th, tw, c])
      const gain = concrete(part(window))
      const next: StitchState = {
        step: k + 1,
        total: concrete(add(state.total, pad(mul(part(tile), reshape(gain, [kh, kw, 1])), [...into, [0, 0]]))),
        weight: concrete(add(state.weight, pad(gain, into))),
      }
      const write = channelWriter(ctx, stitchChannels)
      write('stitch/tile', () => k)
      write('stitch/offset', () => tensor([top, left], { dtype: 'int32' }) as Tensor<'int32'>)
      write('stitch/weight', () => next.weight as Tensor<'float64'>)
      write('stitch/image', () => weighted(next.total, next.weight) as Tensor<'float64'>)
      return next
    },
    done: (state) => (state.step < n ? undefined : lost ? 'diverged' : 'completed'),
    reason: (state, _trace, status) => {
      if (status === 'diverged') return 'a pixel of a tile is not finite'
      const bare = uncovered(state.weight)
      return bare === 0 ? `all ${state.step} tiles were added` : `${state.step} tiles leave ${bare} pixels uncovered`
    },
  }
}

/**
 * Stitch tiles (or a result for each tile) into one picture: {@link stitchAlgorithm} run to its end. Tiles that agree
 * where they overlap give the picture back exactly, whatever the window.
 *
 * @param tiles - `[n, th, tw]` or `[n, th, tw, c]`.
 * @param offsets - Each tile's top-left corner, `[top, left]`.
 * @param size - The picture's `[height, width]`.
 * @param options - The window, and where to record the run.
 * @returns `[h, w]` or `[h, w, c]`, following the tiles.
 * @throws OmaiError with code `value` when some pixel is in no tile, and as {@link stitchAlgorithm}.
 * @concept tiling
 * @index function Blend overlapping tiles back into one picture.
 * @example
 * ```ts
 * import { toArray } from 'omai-engine/tensor'
 * import { cutTiles, stitchTiles } from 'omai-engine/vision'
 * const cut = cutTiles([[1, 2, 3, 4, 5]], { size: [1, 3], overlap: [0, 1] })
 * toArray(stitchTiles(cut.tiles, cut.offsets, cut.size)) // => [[1, 2, 3, 4, 5]]
 * ```
 */
export function stitchTiles(
  tiles: TensorLike,
  offsets: readonly (readonly [number, number])[],
  size: readonly [number, number],
  options: { readonly blend?: TileBlend } & TraceTarget = {},
): Tensor {
  const given = concrete((promoteFloat(tiles) as [Value])[0])
  const algorithm = stitchAlgorithm({ tiles: given, offsets, size, ...(options.blend ? { blend: options.blend } : {}) })
  const { state } = runAlgorithm(algorithm, { maxSteps: offsets.length + 1, ...traceTarget(options) })
  const bare = (toFlat(state.weight) as readonly number[]).filter((v) => v === 0).length
  if (bare > 0) throw new OmaiError('value', `stitchTiles: ${bare} pixels are in no tile`)
  const picture = weighted(state.total, state.weight)
  return given.shape.length === 3 ? concrete(reshape(picture, [...size])) : picture
}
