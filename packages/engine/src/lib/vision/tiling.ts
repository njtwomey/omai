/**
 * Any-resolution image tiling for vision-language models (InternVL 1.5, LLaVA-NeXT style): choose how many fixed-size
 * tiles an image of any shape is cut into, so each tile is the input size of the vision encoder, and give the crop boxes
 * of the resized image. The grid is the one of at most a given number of tiles whose aspect ratio is closest to the
 * image's.
 */

import { OmaiError } from '../base/index.ts'

/** The tiling of an image: the grid, the size it is resized to, and the crops. */
export interface TileGrid {
  /** Tiles across. */
  readonly cols: number
  /** Tiles down. */
  readonly rows: number
  /** The size the image is resized to before cutting: `[cols tile, rows tile]`. */
  readonly resized: readonly [width: number, height: number]
  /** The number of crops, `cols rows`. */
  readonly crops: number
  /** The crops as `[left, top, right, bottom]` in the resized image, row by row. */
  readonly boxes: readonly (readonly [number, number, number, number])[]
  /** Whether a thumbnail (the whole image resized to one tile) is added: asked for, and more than one crop. */
  readonly thumbnail: boolean
  /** The views fed to the encoder: the crops, plus the thumbnail. */
  readonly views: number
}

/** Options of {@link anyResolutionGrid}. */
export interface TileOptions {
  /** The side of a tile in pixels (the vision encoder's input size). */
  readonly tile: number
  /** The most tiles (a positive integer). */
  readonly maxTiles: number
  /** The fewest tiles (default 1). */
  readonly minTiles?: number
  /** Add a thumbnail view when the image is cut into more than one tile (default false). */
  readonly thumbnail?: boolean
}

/**
 * The tile grid of an image under InternVL 1.5's rule: among the grids of `cols x rows` tiles with between `minTiles` and
 * `maxTiles` tiles, ordered by tile count, take the one whose aspect ratio cols / rows is closest to the image's; on a tie
 * the later (larger) grid wins when the image covers more than half of its area. The image is resized to the grid's size
 * and cut into `cols rows` tiles, with an optional thumbnail of the whole image.
 *
 * @param width - Image width in pixels.
 * @param height - Image height in pixels.
 * @param options - `tile`, `maxTiles`, `minTiles` and `thumbnail`.
 * @returns The grid, the resized size, the crop boxes and the number of views.
 * @throws OmaiError (`value`) for a non-positive size, or tile counts that are not integers with
 *   `1 <= minTiles <= maxTiles`.
 * @reference Chen et al. (2024), How far are we to GPT-4V? Closing the gap to commercial multimodal models with open-source
 *   suites (InternVL 1.5).
 * @index function Choose the tile grid and crops for an image of any resolution.
 * @example
 * ```ts
 * import { anyResolutionGrid } from 'omai-engine/vision'
 * const g = anyResolutionGrid(1344, 448, { tile: 448, maxTiles: 6, thumbnail: true })
 * [g.cols, g.rows, g.resized, g.views] // => [3, 1, [1344, 448], 4]
 * ```
 */
export function anyResolutionGrid(width: number, height: number, options: TileOptions): TileGrid {
  const { tile, maxTiles } = options
  const minTiles = options.minTiles ?? 1
  if (!(width > 0 && height > 0 && tile > 0 && Number.isFinite(width + height + tile)))
    throw new OmaiError('value', 'anyResolutionGrid: the width, the height and the tile must be positive')
  if (!(Number.isInteger(minTiles) && Number.isInteger(maxTiles) && minTiles >= 1 && minTiles <= maxTiles))
    throw new OmaiError(
      'value',
      `anyResolutionGrid: need integer tile counts with 1 <= minTiles <= maxTiles, got ${minTiles} and ${maxTiles}`,
    )
  const aspect = width / height
  const area = width * height
  let best: readonly [number, number] = [1, 1]
  let bestGap = Number.POSITIVE_INFINITY
  // Tile counts from the smallest up, and within a count the narrowest grid first.
  for (let count = minTiles; count <= maxTiles; count++) {
    for (let cols = 1; cols <= count; cols++) {
      if (count % cols !== 0) continue
      const rows = count / cols
      const gap = Math.abs(aspect - cols / rows)
      if (gap < bestGap) {
        bestGap = gap
        best = [cols, rows]
      } else if (gap === bestGap && area > 0.5 * tile * tile * count) best = [cols, rows]
    }
  }
  const [cols, rows] = best
  const boxes: (readonly [number, number, number, number])[] = []
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) boxes.push([c * tile, r * tile, (c + 1) * tile, (r + 1) * tile])
  const crops = cols * rows
  const thumbnail = options.thumbnail === true && crops > 1
  return {
    cols,
    rows,
    resized: [cols * tile, rows * tile],
    crops,
    boxes,
    thumbnail,
    views: crops + (thumbnail ? 1 : 0),
  }
}
