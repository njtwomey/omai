/**
 * Handwriting-like digits drawn from pen paths: each class is a polyline through a few control points, each sample
 * moves the control points a little (the writer), slants, scales and shifts the whole glyph, draws it with a pen of its
 * own width, and rasterises it by distance to the path. The truth is the pen path of every image and the clean image,
 * so a generative model of glyphs can be compared with the strokes that made them, not only with the pixels.
 */

import { type DatasetGenerator, type ImageData, images, type Truth } from '../data/index.ts'
import { foldIn, normal, permutation, uniform } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  cast,
  clip,
  concat,
  div,
  expandDims,
  linspace,
  maximum,
  meshgrid,
  min,
  mul,
  repeat,
  reshape,
  sliceAxis,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  take,
  tensor,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import { stamp } from './_util.ts'

/** The pen path of each digit, as points in the unit square (y down). */
const PATHS: readonly (readonly (readonly [number, number])[])[] = [
  [
    [0.5, 0.1],
    [0.8, 0.25],
    [0.85, 0.5],
    [0.8, 0.75],
    [0.5, 0.9],
    [0.2, 0.75],
    [0.15, 0.5],
    [0.2, 0.25],
    [0.5, 0.1],
  ],
  [
    [0.35, 0.25],
    [0.55, 0.1],
    [0.55, 0.9],
  ],
  [
    [0.2, 0.25],
    [0.4, 0.1],
    [0.7, 0.15],
    [0.8, 0.35],
    [0.2, 0.9],
    [0.85, 0.9],
  ],
  [
    [0.2, 0.15],
    [0.7, 0.12],
    [0.5, 0.45],
    [0.8, 0.6],
    [0.7, 0.85],
    [0.2, 0.88],
  ],
  [
    [0.65, 0.9],
    [0.65, 0.1],
    [0.15, 0.65],
    [0.85, 0.65],
  ],
  [
    [0.8, 0.1],
    [0.25, 0.1],
    [0.2, 0.45],
    [0.6, 0.4],
    [0.8, 0.6],
    [0.65, 0.88],
    [0.2, 0.85],
  ],
  [
    [0.75, 0.12],
    [0.35, 0.3],
    [0.2, 0.6],
    [0.35, 0.88],
    [0.7, 0.85],
    [0.8, 0.62],
    [0.55, 0.5],
    [0.25, 0.6],
  ],
  [
    [0.15, 0.12],
    [0.85, 0.12],
    [0.45, 0.9],
  ],
  [
    [0.5, 0.1],
    [0.75, 0.25],
    [0.5, 0.48],
    [0.22, 0.7],
    [0.5, 0.9],
    [0.78, 0.7],
    [0.5, 0.48],
    [0.25, 0.25],
    [0.5, 0.1],
  ],
  [
    [0.75, 0.4],
    [0.45, 0.5],
    [0.2, 0.35],
    [0.45, 0.1],
    [0.78, 0.28],
    [0.75, 0.9],
  ],
]

/**
 * The pen path of each digit, 0 to 9, as points in the unit square (y down): the strokes the generator wobbles, and a
 * single-stroke figure of each digit (omai-render writes the digits of headless raster frames with them).
 *
 * @example
 * ```ts
 * import { digitPenPaths } from 'omai-engine/datasets'
 * [digitPenPaths.length, digitPenPaths[1]?.length] // => [10, 3]
 * ```
 */
export const digitPenPaths: readonly (readonly (readonly [number, number])[])[] = PATHS

/** The points every path is padded to, by repeating its last point (which adds zero-length segments, no ink). */
const MAX_POINTS = 9

/** A path batch `[m, points, 2]` padded to `MAX_POINTS` points by repeating the last one. */
function padded(points: Tensor): Tensor {
  const count = points.shape[1] ?? 1
  if (count >= MAX_POINTS) return points
  const last = sliceAxis(points, 1, count - 1, count)
  return concat([points, repeat(last, MAX_POINTS - count, 1)], 1) as Tensor
}

/** The ink of a pen of width `width` (`[m]`, in the unit square) along paths `[m, MAX_POINTS, 2]`, on a `side` grid. */
function inkOf(points: Tensor, width: Tensor, side: number): Tensor {
  const m = points.shape[0] ?? 0
  const segments = MAX_POINTS - 1
  const centres = linspace(0.5 / side, 1 - 0.5 / side, side)
  const [gx, gy] = meshgrid([centres, centres]) as [Tensor, Tensor]
  const pixels = reshape(concat([reshape(gx, [-1, 1]), reshape(gy, [-1, 1])], 1), [1, side * side, 1, 2])
  const from = reshape(sliceAxis(points, 1, 0, segments), [m, 1, segments, 2])
  const to = reshape(sliceAxis(points, 1, 1, MAX_POINTS), [m, 1, segments, 2])
  const along = sub(to, from)
  const rel = sub(pixels, from)
  const t = clip(div(sum(mul(rel, along), 3), maximum(sum(square(along), 3), 1e-12)), 0, 1)
  const off = sub(rel, mul(expandDims(t, 3), along))
  const distance = min(sqrt(sum(square(off), 3)), 2)
  return clip(add(div(sub(reshape(mul(width, 0.5), [m, 1]), distance), 1 / side), 0.5), 0, 1) as Tensor
}

/** The truth of {@link strokeGlyphs}. */
export type StrokeGlyphsTruth = Truth<
  {
    readonly paths: Tensor
    readonly penWidth: Tensor
    readonly clean: Tensor
  },
  {
    readonly templates: Value
    readonly pointCounts: number[]
  }
>

/**
 * Handwriting-like digit images drawn from pen paths. Each digit is a polyline of a few control points; each image
 * moves them by Gaussian wobble, slants, scales and shifts the glyph, draws it with its own pen width, and rasterises
 * it by distance to the path with a soft edge of one pixel, then adds pixel noise. `jitter` scales the wobble, the slant
 * and the scale, shift and pen variation together. The truth has the pen path of every image (`latents.paths`, in the
 * unit square, y down), its pen width (`latents.penWidth`), the clean image, and the templates of the classes.
 *
 * @index dataset Digits drawn from jittered pen paths, with the path of each image as truth.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { strokeGlyphs } from 'omai-engine/datasets'
 * generate(strokeGlyphs, { knobs: { perClass: 2, size: 16 } }).data.images.shape // => [20, 16, 16, 1]
 * ```
 */
export const strokeGlyphs: DatasetGenerator<ImageData, StrokeGlyphsTruth> = {
  name: 'strokeGlyphs',
  kind: 'image',
  description: 'Digits drawn from jittered pen paths, with the path of each image as truth.',
  knobs: dict({
    perClass: int(1, 10_000, { default: 50, label: 'images per class', description: 'The images of each digit.' }),
    classes: int(2, 10, { default: 10, label: 'digits', description: 'How many digits, from 0.' }),
    size: int(8, 64, { default: 16, label: 'image side', description: 'The side of each square image in pixels.' }),
    jitter: real(0, 2, {
      default: 0.5,
      label: 'writer variation',
      description: 'The wobble of the path, the slant, scale, shift and pen width.',
    }),
    penWidth: real(0.04, 0.25, {
      default: 0.1,
      label: 'pen width',
      description: 'The width of the pen as a fraction of the image.',
    }),
    noise: real(0, 1, {
      default: 0.05,
      label: 'pixel noise',
      description: 'The standard deviation of the pixel noise.',
    }),
  }),
  generate: (k, knobs) => {
    const per = knobs['perClass'] as number
    const c = knobs['classes'] as number
    const side = knobs['size'] as number
    const j = knobs['jitter'] as number
    const pen = knobs['penWidth'] as number
    const noise = knobs['noise'] as number
    const n = per * c
    const blocks = PATHS.slice(0, c).map((path, d) => {
      const base = tensor(path as unknown as number[][])
      const wobble = mul(normal(foldIn(foldIn(k, 0), d), [per, path.length, 2]), 0.05 * j)
      return padded(add(base, wobble) as Tensor)
    })
    const drawn = concat(blocks, 0) as Tensor
    const classOf = cast(repeat(arange(c), per), 'int32') as Tensor<'int32'>
    const u = uniform(foldIn(k, 1), [n, 5], { low: -1, high: 1 })
    const param = (i: number, scale: number): Value => reshape(mul(sliceAxis(u, 1, i, i + 1), scale * j), [n, 1, 1])
    const px = sliceAxis(drawn, 2, 0, 1)
    const py = sliceAxis(drawn, 2, 1, 2)
    const stretch = add(1, param(1, 0.15))
    const x = add(add(mul(stretch, add(sub(px, 0.5), mul(param(0, 0.25), sub(0.5, py)))), 0.5), param(2, 0.06))
    const y = add(add(mul(stretch, sub(py, 0.5)), 0.5), param(3, 0.06))
    const order = permutation(foldIn(k, 9), n)
    const paths = take(concat([x, y], 2), order, 0) as Tensor
    const penWidth = take(reshape(mul(add(1, mul(sliceAxis(u, 1, 4, 5), 0.4 * j)), pen), [n]), order, 0) as Tensor
    const clean = [] as Tensor[]
    for (let start = 0; start < n; start += 64) {
      const stop = Math.min(n, start + 64)
      clean.push(inkOf(sliceAxis(paths, 0, start, stop) as Tensor, sliceAxis(penWidth, 0, start, stop) as Tensor, side))
    }
    const cleanImages = reshape(concat(clean, 0), [n, side, side, 1]) as Tensor
    const noisy = clip(add(cleanImages, mul(normal(foldIn(k, 2), cleanImages.shape), noise)), 0, 1) as Tensor
    return {
      data: images(noisy, {
        labels: take(classOf, order) as Tensor<'int32'>,
        classes: toFlat(arange(c)).map(String),
        meta: stamp('strokeGlyphs', strokeGlyphs.description, knobs),
      }),
      truth: {
        latents: { paths, penWidth, clean: cleanImages },
        noiseScale: noise,
        extra: {
          templates: stack(
            PATHS.slice(0, c).map((path) =>
              reshape(padded(reshape(tensor(path as unknown as number[][]), [1, path.length, 2]) as Tensor), [
                MAX_POINTS,
                2,
              ]),
            ),
            0,
          ),
          pointCounts: PATHS.slice(0, c).map((path) => path.length),
        },
      },
    }
  },
}
