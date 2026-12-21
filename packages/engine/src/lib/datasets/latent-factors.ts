/**
 * Images rendered from a few independent latent factors on a grid of levels, in the style of dSprites: a blob or a
 * square at a position, scale and orientation. The factor levels of every image are the truth, and the renderer is in the
 * truth too, so a figure can draw the whole grid of one factor with the others fixed (a latent traversal) and a
 * disentanglement metric can intervene on one factor and observe the images.
 */

import { type DatasetGenerator, type ImageData, images, type Truth } from '../data/index.ts'
import { foldIn, type Key, randint } from '../random/index.ts'
import { choice, dict, int } from '../space/index.ts'
import {
  abs,
  add,
  arange,
  asTensor,
  cast,
  cos,
  div,
  equal,
  exp,
  full,
  mul,
  primalOf,
  reshape,
  sigmoid,
  sin,
  sliceAxis,
  square,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  type Value,
  where,
} from '../tensor/index.ts'
import { stamp } from './_util.ts'

/** The names of the factors, in the order of the columns of the level matrices. */
export const latentFactorNames: readonly ['positionX', 'positionY', 'scale', 'orientation'] = [
  'positionX',
  'positionY',
  'scale',
  'orientation',
]

/** The level of a factor as a number: positions and scale on a grid between fixed ends, orientation in [0, pi). */
function levelValue(level: Value, levels: number, low: number, high: number): Value {
  return levels === 1
    ? full(level.shape, (low + high) / 2)
    : add(mul(div(cast(level, 'float64'), levels - 1), high - low), low)
}

/** Render images `[n, size, size, 1]` from level rows `[n, 4]` (integers, one column per factor in {@link latentFactorNames}). */
function renderLevels(levels: TensorLike, counts: readonly number[], size: number, shape: 'blob' | 'square'): Tensor {
  const rows = asTensor(levels)
  const column = (j: number): Value => reshape(sliceAxis(rows, 1, j, j + 1), [-1, 1, 1])
  const cx = levelValue(column(0), counts[0] as number, 0.25, 0.75)
  const cy = levelValue(column(1), counts[1] as number, 0.25, 0.75)
  const radius = levelValue(column(2), counts[2] as number, 0.08, 0.2)
  const angle = mul(div(cast(column(3), 'float64'), counts[3] as number), Math.PI)
  const grid = div(add(arange(size), 0.5), size)
  const dx = sub(reshape(grid, [1, 1, size]), cx)
  const dy = sub(reshape(grid, [1, size, 1]), cy)
  const along = add(mul(dx, cos(angle)), mul(dy, sin(angle)))
  const across = sub(mul(dy, cos(angle)), mul(dx, sin(angle)))
  // The shape is twice as long as wide, so the orientation shows.
  const pixels =
    shape === 'blob'
      ? exp(mul(add(div(square(along), square(radius)), div(square(across), square(mul(radius, 0.5)))), -0.5))
      : mul(
          sigmoid(div(sub(mul(radius, 1.5), abs(along)), 0.5 / size)),
          sigmoid(div(sub(mul(radius, 0.75), abs(across)), 0.5 / size)),
        )
  return primalOf(reshape(pixels, [-1, size, size, 1])) as Tensor
}

/** The truth of {@link latentFactors}. */
export type LatentFactorsTruth = Truth<
  {
    readonly levels: Tensor<'int32'>
  },
  {
    readonly factors: readonly ['positionX', 'positionY', 'scale', 'orientation']
    readonly levelCounts: number[]
    readonly render: (rows: TensorLike) => Tensor
    readonly sampleWithFixed: (
      key: Key,
      count: number,
      factor: (typeof latentFactorNames)[number],
      level: number,
    ) => {
      readonly images: Tensor
      readonly levels: Tensor<'int32'>
    }
  }
>

/**
 * Images from latent factors on a grid: the horizontal and vertical position, the scale and the orientation of a blob or
 * a square (twice as long as wide), each with its own number of levels and drawn uniformly and independently per image.
 * `x` is the images `[n, size, size, 1]`. The truth holds the level of every factor per image (`latents.levels`, `[n, 4]` int32,
 * columns `positionX`, `positionY`, `scale`, `orientation`), and in `extra` the level counts, `render(levels)` (images
 * for any level rows) and `sampleWithFixed(key, n, factor, level)` (images and levels with one factor held at a level).
 *
 * @index dataset Blobs or squares from position, scale and orientation factors with the grid of levels.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { latentFactors } from 'omai-engine/datasets'
 * generate(latentFactors, { knobs: { n: 6, size: 16 } }).data.images.shape // => [6, 16, 16, 1]
 * ```
 */
export const latentFactors: DatasetGenerator<ImageData, LatentFactorsTruth> = {
  name: 'latentFactors',
  kind: 'image',
  description: 'Blobs or squares rendered from position, scale and orientation factors on a grid of levels.',
  knobs: dict({
    n: int(1, 100_000, { label: 'images', description: 'The number of images.', default: 200 }),
    size: int(8, 128, { label: 'image side', description: 'The side of each square image in pixels.', default: 24 }),
    positionLevels: int(1, 32, {
      label: 'position levels',
      description: 'The number of levels of each of the two position factors.',
      default: 8,
    }),
    scaleLevels: int(1, 16, { label: 'scale levels', description: 'The number of sizes.', default: 4 }),
    orientationLevels: int(1, 32, {
      label: 'orientation levels',
      description: 'The number of orientations in [0, pi).',
      default: 8,
    }),
    render: choice(['blob', 'square'], {
      label: 'shape',
      description: 'A Gaussian blob or a soft-edged rectangle.',
      default: 'blob',
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const size = knobs['size'] as number
    const position = knobs['positionLevels'] as number
    const counts = [position, position, knobs['scaleLevels'] as number, knobs['orientationLevels'] as number]
    const shape = knobs['render'] as 'blob' | 'square'
    const draw = (key: Key, rows: number): Tensor<'int32'> =>
      primalOf(
        stack(
          counts.map((c, j) => randint(foldIn(key, j), [rows], 0, c)),
          1,
        ),
      ) as Tensor<'int32'>
    const levels = draw(k, n)
    const render = (rows: TensorLike): Tensor => renderLevels(rows, counts, size, shape)
    const sampleWithFixed = (
      key: Key,
      count: number,
      factor: (typeof latentFactorNames)[number],
      level: number,
    ): { images: Tensor; levels: Tensor<'int32'> } => {
      const j = latentFactorNames.indexOf(factor)
      if (j < 0) throw new Error(`latentFactors: unknown factor ${factor}`)
      if (!(Number.isInteger(level) && level >= 0 && level < (counts[j] as number)))
        throw new Error(`latentFactors: level ${level} is outside 0..${(counts[j] as number) - 1} of ${factor}`)
      const drawn = draw(key, count)
      const fixed = primalOf(where(equal(reshape(arange(4), [1, 4]), j), full([count, 4], level), drawn)) as Tensor
      const rows = primalOf(cast(fixed, 'int32')) as Tensor<'int32'>
      return { images: render(rows), levels: rows }
    }
    return {
      data: images(render(levels), { meta: stamp('latentFactors', latentFactors.description, knobs) }),
      truth: {
        latents: { levels },
        extra: { factors: latentFactorNames, levelCounts: counts, render, sampleWithFixed },
      },
    }
  },
}
