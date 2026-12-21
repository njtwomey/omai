/**
 * Images of shapes drawn from their parameters by tensor operations, and two tasks built on that renderer: shapes
 * filled with a texture that agrees with the shape to a chosen degree (does a classifier read the shape or the
 * texture?), and pairs of shapes at independent poses with the label "same shape" (a relation no pixel-wise comparison
 * can read). The renderer takes the shapes' parameters as a tensor, so it can be run inside a gradient to fit them.
 */

import { OmaiError } from '../base/index.ts'
import { type DatasetGenerator, type ImageData, images, type Truth } from '../data/index.ts'
import { foldIn, type Key, normal, randint, uniform } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  asTensor,
  cast,
  clip,
  concat,
  cos,
  div,
  equal,
  less,
  max,
  maximum,
  mod,
  mul,
  ones,
  primalOf,
  reshape,
  sigmoid,
  sin,
  sliceAxis,
  sqrt,
  square,
  sub,
  type Tensor,
  type TensorLike,
  tensor,
  type Value,
  where,
} from '../tensor/index.ts'
import { stamp } from './_util.ts'

/** The shapes the renderer draws, in the order of the `kind` column of the specs (0, 1 and 2). */
export const SHAPE_KINDS: readonly ['circle', 'square', 'triangle'] = ['circle', 'square', 'triangle']

/** The columns of a shape's specs: its kind, centre, radius, the angle of its first corner and its brightness. */
export const SHAPE_SPEC_COLUMNS: readonly ['kind', 'centreX', 'centreY', 'radius', 'angle', 'brightness'] = [
  'kind',
  'centreX',
  'centreY',
  'radius',
  'angle',
  'brightness',
]

/** The textures of {@link shapeTexture}, in the order of its texture labels. */
export const SHAPE_TEXTURES: readonly ['stripes', 'checks', 'dots'] = ['stripes', 'checks', 'dots']

/** How far outside a regular polygon with `sides` sides a point is, in pixels (negative inside): the largest of the distances past its sides' lines. */
function polygonDistance(dx: Value, dy: Value, radius: Value, angle: Value, sides: number): Value {
  // The outward normals point at the middles of the sides, half a side past each corner.
  let farthest: Value | undefined
  for (let m = 0; m < sides; m++) {
    const turn = add(angle, ((2 * m + 1) * Math.PI) / sides)
    const along = add(mul(dx, cos(turn)), mul(dy, sin(turn)))
    farthest = farthest === undefined ? along : maximum(farthest, along)
  }
  return sub(farthest as Value, mul(radius, Math.cos(Math.PI / sides)))
}

/**
 * Draw shapes from their parameters: circles, squares and triangles (regular polygons of circumradius `radius` with the
 * first corner at `angle`), in pixel units with y down, each with a brightness; where shapes overlap the brighter one
 * shows. An edge is a ramp of `softness` pixels around the outline (one pixel is a box-filtered anti-alias, more is a
 * blur), so the image depends smoothly on the parameters and a gradient with respect to them exists wherever an edge
 * crosses a pixel. It is the renderer behind `shapeTexture` and `pairedShapes`; it agrees with the supersampled
 * rasteriser of `shapes` to a few hundredths of a grey level on average.
 *
 * @param specs - The shapes, `[n, shapes, 6]` (or `[n, 6]` for one each), columns {@link SHAPE_SPEC_COLUMNS}, the kind 0, 1 or 2.
 * @param size - The side of the square images in pixels.
 * @param softness - The width of the edge ramp in pixels (default 1).
 * @returns The images `[n, size, size, 1]` with values in [0, 1].
 * @throws OmaiError with code `shape` for specs without six columns.
 * @index function Render circles, squares and triangles from their parameters, by tensor operations.
 * @example
 * ```ts
 * import { renderShapes } from 'omai-engine/datasets'
 * import { item, sum, tensor } from 'omai-engine/tensor'
 * // A circle of radius 10 centred in a 32 by 32 image has the area pi 10^2, here to the nearest pixel.
 * Math.round(item(sum(renderShapes(tensor([[0, 16, 16, 10, 0, 1]]), 32)))) // => 314
 * ```
 */
export function renderShapes(specs: TensorLike, size: number, softness = 1): Value {
  const raw = asTensor(specs)
  const rows = raw.shape.length === 2 ? reshape(raw, [raw.shape[0] ?? 0, 1, raw.shape[1] ?? 0]) : raw
  if (rows.shape.length !== 3 || rows.shape[2] !== SHAPE_SPEC_COLUMNS.length)
    throw new OmaiError('shape', `renderShapes: expected specs [n, shapes, 6], got [${raw.shape}]`)
  const [n = 0, per = 0] = rows.shape
  const column = (j: number): Value => reshape(sliceAxis(rows, 2, j, j + 1), [n, per, 1, 1])
  const centres = add(arange(size), 0.5)
  const dx = sub(reshape(centres, [1, 1, 1, size]), column(1))
  const dy = sub(reshape(centres, [1, 1, size, 1]), column(2))
  const radius = column(3)
  const angle = column(4)
  const kind = column(0)
  const circle = sub(sqrt(add(square(dx), square(dy))), radius)
  const squares = polygonDistance(dx, dy, radius, angle, 4)
  const triangles = polygonDistance(dx, dy, radius, angle, 3)
  const distance = where(equal(kind, 0), circle, where(equal(kind, 1), squares, triangles))
  const coverage = clip(sub(0.5, mul(distance, 1 / softness)), 0, 1)
  return reshape(max(mul(coverage, column(5)), 1), [n, size, size, 1])
}

/** One shape per image as specs `[n, 1, 6]`: the given kinds, a centre near the middle, a radius, an angle, brightness one. */
function randomSpecs(key: Key, kinds: Value, size: number, smallest: number): Value {
  const n = kinds.shape[0] ?? 0
  const low = tensor([0.35 * size, 0.35 * size, smallest * size, 0])
  const high = tensor([0.65 * size, 0.65 * size, 0.3 * size, 2 * Math.PI])
  const pose = add(low, mul(uniform(key, [n, 4]), sub(high, low)))
  return concat([reshape(cast(kinds, 'float64'), [n, 1, 1]), reshape(pose, [n, 1, 4]), ones([n, 1, 1])], 2)
}

/** A different kind from each of the given ones, one of the two others with equal chances. */
function otherKinds(key: Key, kinds: Value): Value {
  const step = cast(randint(key, [kinds.shape[0] ?? 0], 1, 3), 'float64')
  return mod(add(cast(kinds, 'float64'), step), 3)
}

/** The pattern of a texture (0 stripes, 1 checks, 2 dots) with a random period, phase and tilt, as soft values in [0, 1], `[n, size, size, 1]`. */
function texturePattern(key: Key, texture: Value, size: number): Value {
  const n = texture.shape[0] ?? 0
  const draws = uniform(key, [n, 4])
  const draw = (j: number, low: number, high: number): Value =>
    reshape(add(mul(sliceAxis(draws, 1, j, j + 1), high - low), low), [n, 1, 1])
  const wave = div(2 * Math.PI, draw(0, 3.5, 5))
  const phase = draw(1, 0, 2 * Math.PI)
  const phaseY = draw(2, 0, 2 * Math.PI)
  const tilt = draw(3, 0, Math.PI)
  const x = reshape(add(arange(size), 0.5), [1, 1, size])
  const y = reshape(add(arange(size), 0.5), [1, size, 1])
  const stripes = sin(add(mul(add(mul(x, cos(tilt)), mul(y, sin(tilt))), wave), phase))
  const checks = mul(sin(add(mul(x, wave), phase)), sin(add(mul(y, wave), phaseY)))
  const dots = sub(add(cos(add(mul(x, wave), phase)), cos(add(mul(y, wave), phaseY))), 0.6)
  const kind = reshape(texture, [n, 1, 1])
  const value = where(equal(kind, 0), stripes, where(equal(kind, 1), checks, dots))
  return reshape(sigmoid(mul(value, 4)), [n, size, size, 1])
}

/** The shape kinds and, for two shapes, whether they are the same: n draws. */
function kindsOf(key: Key, n: number): Value {
  return randint(key, [n], 0, 3)
}

/** The truth of {@link shapeTexture}. */
export type ShapeTextureTruth = Truth<
  {
    readonly clean: Tensor
    readonly mask: Tensor
    readonly texture: Tensor<'int32'>
    readonly specs: Tensor
  },
  {
    readonly agreement: number
    readonly agrees: Tensor<'int32'>
    readonly textureNames: ('checks' | 'dots' | 'stripes')[]
  }
>

/**
 * Shapes filled with a texture, to ask whether a classifier reads the shape or the texture. Each image has one circle,
 * square or triangle (the label) at a random place, size and angle, filled with stripes, checks or dots (the texture) on
 * a dark background. With probability `agreement` the texture is the one that goes with the shape (circle with stripes,
 * square with checks, triangle with dots), otherwise one of the other two: at 1 the texture alone gives the label, at one
 * third it tells nothing, at 0 it always points to the wrong shape. A model trained on agreeing images and tested on
 * conflicting ones shows which cue it learned. The truth has the texture of every image, whether it agrees, the shape
 * mask, the shape specs (for {@link renderShapes}) and the clean images.
 *
 * @index dataset Textured shapes whose texture agrees with the shape to a chosen degree.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { shapeTexture } from 'omai-engine/datasets'
 * generate(shapeTexture, { knobs: { n: 6, size: 16 } }).data.images.shape // => [6, 16, 16, 1]
 * ```
 */
export const shapeTexture: DatasetGenerator<ImageData, ShapeTextureTruth> = {
  name: 'shapeTexture',
  kind: 'image',
  description:
    'Circles, squares and triangles filled with stripes, checks or dots that agree with the shape to a degree.',
  knobs: dict({
    n: int(1, 100_000, { label: 'images', description: 'The number of images.', default: 300 }),
    size: int(12, 128, { label: 'image side', description: 'The side of each square image in pixels.', default: 28 }),
    agreement: real(0, 1, {
      label: 'agreement',
      description: 'The chance that the texture is the one that goes with the shape.',
      default: 0.9,
    }),
    noise: real(0, 1, {
      label: 'pixel noise',
      description: 'The standard deviation of the pixel noise.',
      default: 0.02,
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const size = knobs['size'] as number
    const noise = knobs['noise'] as number
    const kinds = kindsOf(foldIn(k, 0), n)
    const agrees = less(uniform(foldIn(k, 1), [n]), knobs['agreement'] as number)
    const texture = cast(
      where(agrees, cast(kinds, 'float64'), otherKinds(foldIn(k, 2), kinds)),
      'int32',
    ) as Tensor<'int32'>
    const specs = randomSpecs(foldIn(k, 3), kinds, size, 0.22)
    const mask = primalOf(renderShapes(specs, size)) as Tensor
    const pattern = texturePattern(foldIn(k, 4), texture, size)
    const clean = mul(mask, add(0.3, mul(pattern, 0.7))) as Tensor
    const noisy = clip(add(clean, mul(normal(foldIn(k, 5), clean.shape), noise)), 0, 1) as Tensor
    return {
      data: images(noisy, {
        labels: kinds as Tensor<'int32'>,
        classes: [...SHAPE_KINDS],
        meta: stamp('shapeTexture', shapeTexture.description, knobs),
      }),
      truth: {
        latents: { clean, mask, texture, specs: primalOf(specs) as Tensor },
        noiseScale: noise,
        extra: {
          agreement: knobs['agreement'] as number,
          agrees: cast(agrees, 'int32') as Tensor<'int32'>,
          textureNames: [...SHAPE_TEXTURES],
        },
      },
    }
  },
}

/** The truth of {@link pairedShapes}. */
export type PairedShapesTruth = Truth<
  {
    readonly clean: Tensor
    readonly kinds: Tensor<'int32'>
    readonly specs: Tensor
  },
  {
    readonly shapeNames: ('circle' | 'square' | 'triangle')[]
  }
>

/**
 * Pairs of shapes with the label "same shape": two channels per example, each a circle, square or triangle at its own
 * random place, size and angle, labelled 1 when the two are of the same kind and 0 when they differ. The poses are
 * independent, so the overlap of the two channels is no clearer for the same kind than for different ones and a model
 * has to compare the shapes themselves, not the pixels. The truth has the kind of each shape, the specs of both (for
 * {@link renderShapes}) and the clean pair.
 *
 * @index dataset Pairs of shapes in different poses labelled same or different.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { pairedShapes } from 'omai-engine/datasets'
 * generate(pairedShapes, { knobs: { n: 5, size: 16 } }).data.images.shape // => [5, 16, 16, 2]
 * ```
 */
export const pairedShapes: DatasetGenerator<ImageData, PairedShapesTruth> = {
  name: 'pairedShapes',
  kind: 'image',
  description: 'Two shapes in independent poses per example, labelled the same kind or not.',
  knobs: dict({
    n: int(1, 100_000, { label: 'pairs', description: 'The number of pairs.', default: 300 }),
    size: int(12, 128, { label: 'image side', description: 'The side of each square image in pixels.', default: 28 }),
    sameFraction: real(0, 1, {
      label: 'fraction the same',
      description: 'The chance that the two shapes are of the same kind.',
      default: 0.5,
    }),
    noise: real(0, 1, {
      label: 'pixel noise',
      description: 'The standard deviation of the pixel noise.',
      default: 0.02,
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const size = knobs['size'] as number
    const noise = knobs['noise'] as number
    const first = kindsOf(foldIn(k, 0), n)
    const same = less(uniform(foldIn(k, 1), [n]), knobs['sameFraction'] as number)
    const second = cast(where(same, cast(first, 'float64'), otherKinds(foldIn(k, 2), first)), 'int32')
    const specsA = randomSpecs(foldIn(k, 3), first, size, 0.15)
    const specsB = randomSpecs(foldIn(k, 4), second, size, 0.15)
    const clean = concat([primalOf(renderShapes(specsA, size)), primalOf(renderShapes(specsB, size))], 3) as Tensor
    const noisy = clip(add(clean, mul(normal(foldIn(k, 5), clean.shape), noise)), 0, 1) as Tensor
    return {
      data: images(noisy, {
        labels: cast(same, 'int32') as Tensor<'int32'>,
        classes: ['different', 'same'],
        meta: stamp('pairedShapes', pairedShapes.description, knobs),
      }),
      truth: {
        latents: {
          clean,
          kinds: concat([reshape(first, [n, 1]), reshape(second, [n, 1])], 1) as Tensor<'int32'>,
          specs: concat([primalOf(specsA), primalOf(specsB)], 1) as Tensor,
        },
        noiseScale: noise,
        extra: { shapeNames: [...SHAPE_KINDS] },
      },
    }
  },
}
