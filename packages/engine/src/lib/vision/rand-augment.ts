/**
 * RandAugment (Cubuk et al. 2020): a fixed number of operations, each picked at random from one list and applied at one
 * shared strength, so the whole augmentation has two knobs. The operations and their strengths are torchvision's. It
 * runs as an algorithm of one operation per step, with the operation and the pictures of every step on the tape; boxes
 * and masks move with the geometric ones.
 */

import { OmaiError } from '../base/index.ts'
import { type Generated, type ImageData, imageDims, requireImages, withLatents } from '../data/index.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import {
  primalOf,
  promoteFloat,
  stack,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channelSources,
  channels,
  channelWriter,
  onlyWhen,
  runAlgorithm,
  type Stepped,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  traceTarget,
  valueTypes,
  withContract,
} from '../trace/index.ts'
import { type AnnotatedImage, annotatedData, annotatedImage, warpAnnotated } from './_annotated.ts'
import { affineMatrix } from './affine.ts'
import {
  adjustBrightness,
  adjustContrast,
  adjustSaturation,
  adjustSharpness,
  autoContrast,
  equalizeChannels,
  posterize,
  solarize,
} from './enhance.ts'

const concrete = (x: Value): Tensor => primalOf(x) as Tensor

/** The operations of {@link augmentOperations}. */
export type AugmentOperation =
  | 'identity'
  | 'shearX'
  | 'shearY'
  | 'translateX'
  | 'translateY'
  | 'rotate'
  | 'brightness'
  | 'color'
  | 'contrast'
  | 'sharpness'
  | 'posterize'
  | 'solarize'
  | 'autoContrast'
  | 'equalize'

/** One operation of the list: how strong a level makes it, and whether it works both ways. */
export interface AugmentOperationSpec {
  /** Whether the strength takes a random sign (turning either way, darker or brighter). */
  readonly signed: boolean
  /** The strength at level `level` of `bins` levels (0 the weakest), for images of size `[height, width]`. */
  magnitude(level: number, bins: number, size: readonly [number, number]): number
}

const up =
  (top: number) =>
  (level: number, bins: number): number =>
    (top * level) / (bins - 1)

const none = (): number => 0

/**
 * The operations RandAugment picks from, with torchvision's strengths: shears up to 0.3, shifts up to 150/331 of the
 * side, turns up to 30 degrees, brightness, colour, contrast and sharpness changes up to 0.9, posterising down to 4
 * bits and solarising from a threshold of 1 down to 0.
 *
 * @concept data-augmentation
 * @index table The operations of RandAugment and their strengths.
 * @example
 * ```ts
 * import { augmentOperations } from 'omai-engine/vision'
 * augmentOperations.rotate.magnitude(9, 31, [32, 32]) // => 9
 * ```
 */
export const augmentOperations: Readonly<Record<AugmentOperation, AugmentOperationSpec>> = {
  identity: { signed: false, magnitude: none },
  shearX: { signed: true, magnitude: up(0.3) },
  shearY: { signed: true, magnitude: up(0.3) },
  translateX: { signed: true, magnitude: (level, bins, [, w]) => up((150 / 331) * w)(level, bins) },
  translateY: { signed: true, magnitude: (level, bins, [h]) => up((150 / 331) * h)(level, bins) },
  rotate: { signed: true, magnitude: up(30) },
  brightness: { signed: true, magnitude: up(0.9) },
  color: { signed: true, magnitude: up(0.9) },
  contrast: { signed: true, magnitude: up(0.9) },
  sharpness: { signed: true, magnitude: up(0.9) },
  posterize: { signed: false, magnitude: (level, bins) => 8 - Math.round(level / ((bins - 1) / 4)) },
  solarize: { signed: false, magnitude: (level, bins) => 1 - level / (bins - 1) },
  autoContrast: { signed: false, magnitude: none },
  equalize: { signed: false, magnitude: none },
}

/** The warp of a geometric operation on an image of size `[h, w]`, or null for one that changes colours. */
function warpOf(operation: AugmentOperation, m: number, size: readonly [number, number]): Tensor | null {
  const degrees = (slope: number): number => (Math.atan(slope) * 180) / Math.PI
  switch (operation) {
    case 'shearX':
      return affineMatrix(size, { shear: [degrees(m), 0], center: [0, 0] })
    case 'shearY':
      return affineMatrix(size, { shear: [0, degrees(m)], center: [0, 0] })
    case 'translateX':
      return affineMatrix(size, { translate: [Math.trunc(m), 0] })
    case 'translateY':
      return affineMatrix(size, { translate: [0, Math.trunc(m)] })
    case 'rotate':
      return affineMatrix(size, { angle: -m })
    default:
      return null
  }
}

/** The colours of an image after a photometric operation. */
function recolour(image: Tensor, operation: AugmentOperation, m: number): Tensor {
  switch (operation) {
    case 'brightness':
      return adjustBrightness(image, 1 + m)
    case 'color':
      return adjustSaturation(image, 1 + m)
    case 'contrast':
      return adjustContrast(image, 1 + m)
    case 'sharpness':
      return adjustSharpness(image, 1 + m)
    case 'posterize':
      return posterize(image, m)
    case 'solarize':
      return solarize(image, m)
    case 'autoContrast':
      return autoContrast(image)
    case 'equalize':
      return equalizeChannels(image)
    default:
      return image
  }
}

/** Options of {@link augmentImage}. */
export interface AugmentImageOptions {
  /** 1 bilinear (default) or 0 nearest, for the geometric operations. */
  readonly order?: 0 | 1
  /** The value outside the image for the geometric operations (default 0). */
  readonly fill?: number
}

/**
 * Apply one operation of {@link augmentOperations} to one image at a given strength.
 *
 * @param x - Image `[h, w, c]` with values in [0, 1].
 * @param operation - The operation.
 * @param magnitude - Its strength, signed where it works both ways: a slope for the shears, pixels for the shifts,
 *   degrees anticlockwise for `rotate`, the change of the factor for the enhancements, bits for `posterize`, the
 *   threshold for `solarize`; ignored by the others.
 * @param options - Interpolation and fill of the geometric operations.
 * @returns The new image and, for a geometric operation, its input-to-output matrix (else null).
 * @throws OmaiError with code `value` for an unknown operation.
 * @concept data-augmentation
 * @index function Apply one augmentation operation to an image.
 * @example
 * ```ts
 * import { augmentImage } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(augmentImage([[[0.25], [0.75]]], 'solarize', 0.5).image) // => [[[0.25], [0.25]]]
 * ```
 */
export function augmentImage(
  x: TensorLike,
  operation: AugmentOperation,
  magnitude: number,
  options: AugmentImageOptions = {},
): { readonly image: Tensor; readonly matrix: Tensor | null } {
  if (!(operation in augmentOperations)) throw new OmaiError('value', `augmentImage: no operation ${String(operation)}`)
  const item: AnnotatedImage = { image: tensorOf(x), boxes: null, boxLabels: null, mask: null }
  const out = applyTo(item, operation, magnitude, options)
  return { image: out.item.image, matrix: out.matrix }
}

const tensorOf = (x: TensorLike): Tensor => {
  const image = concrete((promoteFloat(x) as [Value])[0])
  if (image.shape.length !== 3) throw new OmaiError('shape', 'augmentImage: the image is [h, w, c]')
  return image
}

/** One operation on an image with its boxes and mask. */
function applyTo(
  item: AnnotatedImage,
  operation: AugmentOperation,
  magnitude: number,
  options: AugmentImageOptions & { readonly minVisibility?: number },
): { item: AnnotatedImage; matrix: Tensor | null; kept: readonly number[] | null } {
  const [h = 0, w = 0] = item.image.shape
  const matrix = warpOf(operation, magnitude, [h, w])
  if (matrix === null)
    return { item: { ...item, image: recolour(item.image, operation, magnitude) }, matrix, kept: null }
  const { kept, ...moved } = warpAnnotated(item, matrix, options)
  return { item: moved, matrix, kept: item.boxes === null ? null : kept }
}

/** Options of {@link randAugmentAlgorithm} and {@link withRandAugment}. */
export interface RandAugmentOptions extends AugmentImageOptions {
  /** The number of operations applied to each image, one per step (default 2). */
  readonly operations?: number
  /** The strength level, 0 to `bins - 1` (default 9). */
  readonly magnitude?: number
  /** The number of strength levels (default 31). */
  readonly bins?: number
  /** The operations picked from (default all of {@link augmentOperations}). */
  readonly choices?: readonly AugmentOperation[]
  /** The least share of a moved box that must stay in the picture (default 0). */
  readonly minVisibility?: number
  readonly key: Key
}

/** The state of {@link randAugmentAlgorithm}. */
export interface RandAugmentState {
  /** Operations applied so far. */
  readonly step: number
  readonly items: readonly AnnotatedImage[]
  /** Per image, the operations applied and their signed strengths. */
  readonly operations: readonly (readonly AugmentOperation[])[]
  readonly magnitudes: readonly (readonly number[])[]
  /** Per image, the indices of the original boxes still in the picture. */
  readonly kept: readonly (readonly number[])[]
}

/** What {@link randAugmentAlgorithm} writes. */
export interface RandAugmentChannels {
  readonly 'augment/operation': Stepped<readonly (readonly string[])[]>
  readonly 'augment/magnitude': TensorSteps
  readonly 'augment/images': TensorSteps
  readonly 'augment/boxes': TensorSteps
}

/**
 * The channels of {@link randAugmentAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { randAugmentChannels } from 'omai-engine/vision'
 * Object.keys(randAugmentChannels)[0] // => 'augment/operation'
 * ```
 */
export const randAugmentChannels: ChannelTable<RandAugmentChannels> = {
  'augment/operation': stepChannel('the operation applied to each image', valueTypes.list(valueTypes.text())),
  'augment/magnitude': stepChannels.float64('its signed strength for each image', 'images'),
  'augment/images': stepChannels.float64('the images after the step', 'images', 'height', 'width', 'channels'),
  'augment/boxes': onlyWhen(
    'images with boxes',
    stepChannels.float64('the boxes after the step, each as image, x0, y0, x1, y1', 'boxes', 'fields'),
  ),
}

/** Every box of every image as rows `[image, x0, y0, x1, y1]`. */
function boxRows(items: readonly AnnotatedImage[]): Tensor<'float64'> {
  const rows = items.flatMap((item, i) => {
    if (item.boxes === null) return []
    const flat = toFlat(item.boxes) as readonly number[]
    return Array.from({ length: item.boxes.shape[0] ?? 0 }, (_, k) => [i, ...flat.slice(4 * k, 4 * k + 4)])
  })
  return (rows.length === 0 ? zeros([0, 5]) : tensor(rows)) as Tensor<'float64'>
}

/**
 * RandAugment as a stepped algorithm: each step applies one operation, drawn for each image from the list, at the
 * shared strength level (with a random sign for the operations that work both ways). The operation, its strength, the
 * images and their boxes are written at every step, and the state serialises.
 *
 * @param input - Images with values in [0, 1], with any boxes and masks.
 * @param options - Operations per image, strength, list and key.
 * @returns The algorithm; it is done after `options.operations` steps.
 * @throws OmaiError with code `value` for a level outside the bins, an empty or unknown list, or a count below 0.
 * @concept data-augmentation
 * @reference Cubuk et al. (2020), RandAugment: practical automated data augmentation with a reduced search space.
 * @index algorithm RandAugment, one operation per step.
 * @example
 * ```ts
 * import { asGenerated, images } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { randAugmentAlgorithm } from 'omai-engine/vision'
 * const d = asGenerated(images([[[0, 1], [1, 0]]]))
 * runAlgorithm(randAugmentAlgorithm(d, { operations: 3, key: key(0) }), { maxSteps: 3 }).state.operations[0].length // => 3
 * ```
 */
export function randAugmentAlgorithm(
  input: Generated,
  options: RandAugmentOptions,
): Algorithm<RandAugmentState, keyof RandAugmentChannels> {
  const { data } = requireImages(input, 'randAugment')
  const { n, h, w } = imageDims(data)
  const count = options.operations ?? 2
  const bins = options.bins ?? 31
  const level = options.magnitude ?? 9
  const choices = options.choices ?? (Object.keys(augmentOperations) as AugmentOperation[])
  if (!(Number.isInteger(count) && count >= 0))
    throw new OmaiError('value', `randAugment: operations must be a whole number, got ${count}`)
  if (!(Number.isInteger(bins) && bins > 1 && level >= 0 && level <= bins - 1))
    throw new OmaiError('value', `randAugment: magnitude ${level} is not one of ${bins} levels`)
  const unknown = choices.find((c) => !(c in augmentOperations))
  if (choices.length === 0 || unknown !== undefined)
    throw new OmaiError('value', `randAugment: no operation ${unknown ?? 'to choose from'}`)
  // A pixel that is not a number passes through every operation: the run says so when it ends.
  const lost = !(toFlat(data.images) as readonly number[]).every(Number.isFinite)
  return {
    name: 'vision/rand-augment',
    config: { operations: count, magnitude: level, bins, choices: [...choices] },
    schema: withContract(channels({}), channelSources(randAugmentChannels)),
    init: () => {
      const items = Array.from({ length: n }, (_, i) => annotatedImage(data, i))
      return {
        step: 0,
        items,
        operations: items.map(() => []),
        magnitudes: items.map(() => []),
        kept: items.map((item) => Array.from({ length: item.boxes?.shape[0] ?? 0 }, (_, k) => k)),
      }
    },
    step: (state, ctx) => {
      if (state.step >= count) return state
      const draws = toFlat(uniform(foldIn(options.key, state.step), [n, 2])) as readonly number[]
      const picked = state.items.map((_, i) => {
        const operation = choices[Math.min(choices.length - 1, Math.floor((draws[2 * i] as number) * choices.length))]
        const name = operation as AugmentOperation
        const spec = augmentOperations[name]
        const sign = spec.signed && (draws[2 * i + 1] as number) < 0.5 ? -1 : 1
        return { operation: name, magnitude: sign * spec.magnitude(level, bins, [h, w]) || 0 }
      })
      const done = state.items.map((item, i) => {
        const { operation, magnitude } = picked[i] as (typeof picked)[number]
        return applyTo(item, operation, magnitude, options)
      })
      const next: RandAugmentState = {
        step: state.step + 1,
        items: done.map((d) => d.item),
        operations: state.operations.map((o, i) => [...o, (picked[i] as (typeof picked)[number]).operation]),
        magnitudes: state.magnitudes.map((m, i) => [...m, (picked[i] as (typeof picked)[number]).magnitude]),
        kept: state.kept.map((k, i) => {
          const left = done[i]?.kept
          return left === null || left === undefined ? k : left.map((at) => k[at] as number)
        }),
      }
      const write = channelWriter(ctx, randAugmentChannels)
      write('augment/operation', () => picked.map((p) => p.operation))
      write('augment/magnitude', () => tensor(picked.map((p) => p.magnitude)) as Tensor<'float64'>)
      write(
        'augment/images',
        () =>
          concrete(
            stack(
              next.items.map((item) => item.image),
              0,
            ),
          ) as Tensor<'float64'>,
      )
      if (data.boxes !== undefined) write('augment/boxes', () => boxRows(next.items))
      return next
    },
    done: (state) => (state.step < count ? undefined : lost ? 'diverged' : 'completed'),
    reason: (state, _trace, status) =>
      status === 'diverged' ? 'a pixel of the input is not finite' : `all ${state.step} operations were applied`,
    serialise: (state) => stateToJson(state),
    deserialise: (json) => stateFromJson(json) as RandAugmentState,
  }
}

/**
 * RandAugment (torchvision's `RandAugment`) as a data modifier: {@link randAugmentAlgorithm} run to its end.
 *
 * @param input - Images with values in [0, 1], with any boxes and masks.
 * @param options - Operations per image (2), strength level (9 of 31), list, interpolation, fill and key.
 * @returns The augmented images; `truth.latents` holds `operations` and `magnitudes` (per image, in order) and
 *   `keptBoxes`.
 * @concept data-augmentation
 * @index function RandAugment with two knobs, moving boxes and masks.
 * @example
 * ```ts
 * import { asGenerated, images } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * import { withRandAugment } from 'omai-engine/vision'
 * const d = asGenerated(images([[[0, 1], [1, 0]]]))
 * withRandAugment(d, { choices: ['identity'], key: key(0) }).truth.latents?.['operations'] // => [['identity', 'identity']]
 * ```
 */
export function withRandAugment(input: Generated, options: RandAugmentOptions & TraceTarget): Generated<ImageData> {
  const { data } = requireImages(input, 'withRandAugment')
  const state = runAlgorithm(randAugmentAlgorithm(input, options), {
    maxSteps: (options.operations ?? 2) + 1,
    ...traceTarget(options),
  }).state
  return {
    data: annotatedData(data, state.items),
    truth: withLatents(input, {
      operations: state.operations,
      magnitudes: tensor(state.magnitudes.map((m) => [...m])),
      keptBoxes: state.kept,
    }),
  }
}
