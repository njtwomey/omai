/**
 * Mask samplers for masked prediction, each drawing from an explicit key: which patches of an image to hide (random,
 * block-wise and grid-wise, as in MAE, BEiT and SimMIM) with the helpers a vision encoder needs (the pixel mask and
 * the indices of the visible patches), which tokens of a text to corrupt (BERT's 80/10/10 rule) and which stretches of
 * a sequence to hide (the spans of wav2vec 2.0 and the geometric runs of time-series transformers). Masks are boolean
 * tensors, true where the position is hidden.
 *
 * @index function Mask samplers: image patches, BERT tokens and spans of a sequence.
 */

import { OmaiError } from '../base/index.ts'
import { foldIn, geometric, type Key, randint, uniform } from '../random/index.ts'
import {
  add,
  arange,
  argsort,
  asTensor,
  cast,
  concat,
  cumsum,
  equal,
  greater,
  greaterEqual,
  item,
  less,
  logicalAnd,
  logicalNot,
  logicalOr,
  mod,
  nonzero,
  primalOf,
  repeat,
  reshape,
  searchsorted,
  sliceAxis,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'

/** The rank of every entry of a vector along an axis (0 for the smallest), by two argsorts: a random permutation of ranks from random draws. */
function ranks(x: TensorLike, axis: number): Value {
  return argsort(argsort(x, axis), axis)
}

/** The patches of a grid as a bool `[rows, cols]` tensor, true inside the rectangle of the given corner and size. */
function rectangle(rows: number, cols: number, top: number, height: number, left: number, width: number): Value {
  const r = reshape(arange(rows), [rows, 1])
  const c = reshape(arange(cols), [1, cols])
  const inRows = logicalAnd(greaterEqual(r, top), less(r, top + height))
  const inCols = logicalAnd(greaterEqual(c, left), less(c, left + width))
  return logicalAnd(inRows, inCols)
}

/** The 4 by 4 Bayer matrix of ordered dithering, as sixteenths: any threshold on it keeps an evenly spread subset. */
const BAYER = tensor([
  [0, 8, 2, 10],
  [12, 4, 14, 6],
  [3, 11, 1, 9],
  [15, 7, 13, 5],
])

/** How patches are chosen by {@link patchMask}. */
export type PatchMaskStrategy = 'random' | 'block' | 'grid'

/** Options of {@link patchMask}. */
export interface PatchMaskOptions {
  /** Patches per side of a square grid, or `[rows, columns]`. */
  readonly grid: number | readonly [number, number]
  /** The share of patches to hide, in [0, 1]. */
  readonly ratio: number
  /**
   * `random` hides round(ratio N) patches drawn without replacement (MAE); `block` hides rectangles of patches
   * (BEiT) until round(ratio N) are hidden; `grid` keeps a regular lattice of patches by thresholding a tiled Bayer
   * matrix, so the hidden share is a multiple of 1/16 on grids whose sides are multiples of 4 (default `random`).
   */
  readonly strategy?: PatchMaskStrategy
  /** Block: the fewest patches of one rectangle (default 4, as BEiT). */
  readonly minBlock?: number
  /** Block: the range of the rectangles' aspect ratio, log-uniform (default `[0.3, 1 / 0.3]`). */
  readonly aspect?: readonly [number, number]
}

/**
 * A mask over a grid of image patches, true where a patch is hidden. `random` and `block` hide exactly
 * round(ratio N) of the N patches. Block sampling is BEiT's: rectangles of random area and aspect ratio are added while
 * they fit under the target, and any shortfall left when no rectangle fits is filled with random patches.
 *
 * @param key - Key of every draw (the grid strategy uses it for the offset of the lattice).
 * @param options - grid, ratio, strategy, minBlock and aspect.
 * @returns A bool tensor `[rows, cols]`, true for hidden patches.
 * @index function Patch masks for masked image modelling: random, block-wise, grid-wise.
 * @example
 * ```ts
 * import { patchMask } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * import { item, sum, cast } from 'omai-engine/tensor'
 * item(sum(cast(patchMask(key(0), { grid: 4, ratio: 0.75, strategy: 'block' }), 'int32'))) // => 12
 * ```
 */
export function patchMask(key: Key, options: PatchMaskOptions): Tensor<'bool'> {
  const [rows, cols] = typeof options.grid === 'number' ? [options.grid, options.grid] : options.grid
  if (!Number.isInteger(rows) || !Number.isInteger(cols) || rows < 1 || cols < 1)
    throw new OmaiError('value', `patchMask: grid must be positive integers, got ${String(options.grid)}`)
  const { ratio } = options
  if (!(ratio >= 0 && ratio <= 1)) throw new OmaiError('value', `patchMask: ratio must be in [0, 1], got ${ratio}`)
  const n = rows * cols
  const target = Math.round(ratio * n)
  const strategy = options.strategy ?? 'random'
  if (strategy === 'grid') {
    const [rowShift, colShift] = toFlat(randint(key, [2], 0, 4))
    const rowIndex = mod(add(arange(rows), rowShift ?? 0), 4)
    const colIndex = mod(add(arange(cols), colShift ?? 0), 4)
    const threshold = take(take(BAYER, rowIndex, 0), colIndex, 1)
    return primalOf(greaterEqual(threshold, Math.ceil(16 * (1 - ratio)))) as Tensor<'bool'>
  }
  if (strategy === 'random') {
    return primalOf(reshape(less(ranks(uniform(key, [n]), 0), target), [rows, cols])) as Tensor<'bool'>
  }
  if (strategy !== 'block') throw new OmaiError('value', `patchMask: unknown strategy ${String(strategy)}`)
  const minBlock = options.minBlock ?? 4
  const [aspectLow, aspectHigh] = options.aspect ?? [0.3, 1 / 0.3]
  if (!(minBlock >= 1) || !(aspectLow > 0) || !(aspectHigh >= aspectLow))
    throw new OmaiError('value', 'patchMask: minBlock must be at least 1 and aspect a positive range')
  let hidden: Value = zeros([rows, cols], { dtype: 'bool' })
  let count = 0
  const attempts = 20 * n
  for (let attempt = 0; attempt < attempts && count < target; attempt++) {
    const remaining = target - count
    const [u0 = 0, u1 = 0, u2 = 0, u3 = 0] = toFlat(uniform(foldIn(key, attempt + 1), [4]))
    const area = Math.min(minBlock, remaining) + u0 * (remaining - Math.min(minBlock, remaining))
    const aspect = Math.exp(Math.log(aspectLow) + u1 * (Math.log(aspectHigh) - Math.log(aspectLow)))
    const height = Math.round(Math.sqrt(area * aspect))
    const width = Math.round(Math.sqrt(area / aspect))
    if (height < 1 || width < 1 || height > rows || width > cols) continue
    const top = Math.floor(u2 * (rows - height + 1))
    const left = Math.floor(u3 * (cols - width + 1))
    const block = rectangle(rows, cols, top, height, left, width)
    const added = item(sum(cast(logicalAnd(block, logicalNot(hidden)), 'int32')))
    if (added < 1 || added > remaining) continue
    hidden = logicalOr(hidden, block)
    count += added
  }
  if (count === target) return primalOf(hidden) as Tensor<'bool'>
  // The shortfall: keep what is hidden and add the unhidden patches with the smallest draws.
  const score = where(reshape(hidden, [n]), -1, uniform(foldIn(key, 0), [n]))
  return primalOf(reshape(less(ranks(score, 0), target), [rows, cols])) as Tensor<'bool'>
}

/**
 * The pixel mask of a patch mask: each patch becomes a `patch` by `patch` square of its value.
 *
 * @param mask - Patch mask `[rows, cols]`.
 * @param patch - Pixels per patch side.
 * @returns A bool tensor `[rows * patch, cols * patch]`.
 * @example
 * ```ts
 * import { maskToPixels } from 'omai-engine/data'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * toArray(maskToPixels(tensor([[true, false]], { dtype: 'bool' }), 2)) // => [[1, 1, 0, 0], [1, 1, 0, 0]]
 * ```
 */
export function maskToPixels(mask: TensorLike, patch: number): Tensor<'bool'> {
  if (!Number.isInteger(patch) || patch < 1)
    throw new OmaiError('value', `maskToPixels: patch must be a positive integer, got ${patch}`)
  const m = asTensor(mask)
  if (m.shape.length !== 2) throw new OmaiError('shape', 'maskToPixels: the mask must be [rows, cols]')
  return primalOf(greater(repeat(repeat(cast(m, 'int32'), patch, 0), patch, 1), 0)) as Tensor<'bool'>
}

/**
 * The flat (row-major) indices of the visible patches of a patch mask, in increasing order: the tokens a ViT encoder
 * keeps when it drops the masked ones.
 *
 * @param mask - Patch mask `[rows, cols]`, true where hidden.
 * @returns The indices of the false entries, an int tensor.
 * @example
 * ```ts
 * import { visibleIndices } from 'omai-engine/data'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * toArray(visibleIndices(tensor([[true, false], [false, true]], { dtype: 'bool' }))) // => [1, 2]
 * ```
 */
export function visibleIndices(mask: TensorLike): Tensor<'int32'> {
  const m = asTensor(mask)
  return (nonzero(logicalNot(reshape(m, [-1]))) as Tensor<'int32'>[])[0] as Tensor<'int32'>
}

/** Options of {@link maskTokens}. */
export interface MaskTokensOptions {
  /** The share of positions to select (independently, but at least one per row). */
  readonly rate: number
  /** The id that replaces a selected token. */
  readonly maskId: number
  /** The vocabulary size: random replacements are uniform on [0, vocabulary) without the ids in `exclude`. */
  readonly vocabulary: number
  /**
   * Ids that a random replacement never takes (default `[maskId]`, as BERT draws ordinary words: a replacement that
   * equals the mask id would be an unmasked-looking mask). Add the other special ids (padding, separators) here; `[]`
   * draws uniformly from the whole vocabulary. Ids outside [0, vocabulary) are ignored. A draw that lands on an excluded
   * id is redrawn uniformly from the others, so every other draw is the one the whole vocabulary would have given.
   */
  readonly exclude?: readonly number[]
  /** The probability that a selected token stays as it is (default 0.1). */
  readonly keep?: number
  /** The probability that a selected token becomes a uniform random token (default 0.1). */
  readonly random?: number
  /** The target at positions that were not selected (default -1, which `crossEntropy` takes as `ignoreIndex`). */
  readonly ignoreIndex?: number
  /** Select exactly this many positions in every row instead of by `rate`. */
  readonly perSequence?: number
}

/** The corrupted input of {@link maskTokens}, the targets to predict and the selected positions. */
export interface MaskedTokens {
  /** The token ids with the selected positions corrupted, in the shape and type of the input. */
  readonly input: Tensor
  /** The original id at the selected positions and `ignoreIndex` elsewhere. */
  readonly targets: Tensor
  /** The selected positions as flat row-major indices into the input, in increasing order. */
  readonly positions: number[]
}

/**
 * BERT's masking of a batch of token ids (Devlin et al., 2019): positions are selected with probability `rate` (and
 * every row gets at least one), and each selected token is replaced by `maskId` with probability 1 - keep - random
 * (0.8), by a uniform random token with probability `random` (0.1) or left as it is with probability `keep` (0.1).
 * The random token is uniform over the vocabulary without the excluded ids (the mask id unless `exclude` says
 * otherwise). The targets hold the original token at the selected positions and `ignoreIndex` elsewhere.
 *
 * @param ids - Token ids `[L]` or `[B, L]`.
 * @param options - rate, maskId, vocabulary, exclude, keep, random, ignoreIndex and perSequence.
 * @param key - Key of the draws.
 * @returns The corrupted input, the targets and the selected positions.
 * @index function BERT-style token masking with the 80/10/10 replacement rule.
 * @example
 * ```ts
 * import { maskTokens } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * import { toArray } from 'omai-engine/tensor'
 * const { input, targets } = maskTokens([[5, 6, 7]], { rate: 0, maskId: 0, vocabulary: 10, keep: 0, random: 0, perSequence: 1 }, key(1))
 * toArray(input).flat().filter((id) => id === 0).length // => 1
 * toArray(targets).flat().filter((id) => id === -1).length // => 2
 * ```
 */
export function maskTokens(ids: TensorLike, options: MaskTokensOptions, key: Key): MaskedTokens {
  const x = asTensor(ids)
  if (x.shape.length < 1 || x.shape.length > 2) throw new OmaiError('shape', 'maskTokens: ids must be [L] or [B, L]')
  const { rate, maskId, vocabulary, perSequence } = options
  const keep = options.keep ?? 0.1
  const random = options.random ?? 0.1
  const ignoreIndex = options.ignoreIndex ?? -1
  if (!(rate >= 0 && rate <= 1)) throw new OmaiError('value', `maskTokens: rate must be in [0, 1], got ${rate}`)
  if (!(keep >= 0) || !(random >= 0) || keep + random > 1)
    throw new OmaiError('value', 'maskTokens: keep and random must be non-negative and sum to at most 1')
  if (!Number.isInteger(vocabulary) || vocabulary < 1)
    throw new OmaiError('value', `maskTokens: vocabulary must be a positive integer, got ${vocabulary}`)
  const excluded = [...new Set(options.exclude ?? [maskId])].sort((a, b) => a - b)
  if (excluded.some((id) => !Number.isInteger(id)))
    throw new OmaiError('value', 'maskTokens: exclude must hold integer ids')
  const kept = excluded.filter((id) => id >= 0 && id < vocabulary)
  if (random > 0 && kept.length >= vocabulary)
    throw new OmaiError(
      'value',
      'maskTokens: every id of the vocabulary is excluded, so there is no random token to draw',
    )
  const length = x.shape[x.shape.length - 1] ?? 0
  if (perSequence !== undefined && (!Number.isInteger(perSequence) || perSequence < 0 || perSequence > length))
    throw new OmaiError('value', `maskTokens: perSequence must be an integer in [0, ${length}], got ${perSequence}`)
  const rowsOf = reshape(x, [-1, length])
  const shape = [rowsOf.shape[0] ?? 0, length]
  const draw = uniform(foldIn(key, 0), shape)
  const rank = ranks(draw, 1)
  const selected = perSequence === undefined ? logicalOr(less(draw, rate), equal(rank, 0)) : less(rank, perSequence)
  const split = uniform(foldIn(key, 1), shape)
  const toMask = logicalAnd(selected, less(split, 1 - keep - random))
  const toRandom = logicalAnd(selected, logicalAnd(greaterEqual(split, 1 - keep - random), less(split, 1 - keep)))
  const drawn = randint(foldIn(key, 2), shape, 0, vocabulary)
  const replacement =
    kept.length === 0 || kept.length >= vocabulary ? drawn : redrawn(key, shape, vocabulary, kept, drawn)
  const corrupted = where(toMask, maskId, where(toRandom, replacement, rowsOf))
  const targets = where(selected, rowsOf, ignoreIndex)
  const positions = toFlat(nonzero(reshape(selected, [-1]))[0] as Tensor<'int32'>)
  return {
    input: primalOf(reshape(cast(corrupted, x.dtype), x.shape)),
    targets: primalOf(reshape(cast(targets, x.dtype), x.shape)),
    positions: Array.from(positions),
  }
}

/**
 * Draws of the vocabulary that land on an excluded id, replaced by a uniform draw from the other ids; the rest are kept.
 * Each other id then has probability 1 / V + (e / V) (1 / (V - e)) = 1 / (V - e).
 */
function redrawn(key: Key, shape: number[], vocabulary: number, excluded: readonly number[], drawn: Value): Value {
  // An index among the V - e allowed ids, turned into the id: skip each excluded id at or below it, in increasing order.
  let again: Value = randint(foldIn(key, 3), shape, 0, vocabulary - excluded.length)
  for (const id of excluded) again = where(greaterEqual(again, id), add(again, 1), again)
  const hit = excluded.map((id) => equal(drawn, id)).reduce((a, b) => logicalOr(a, b))
  return where(hit, again, drawn)
}

/** Options of {@link spanMask}: starts that each hide a fixed span, or alternating runs of geometric length. */
export type SpanMaskOptions =
  | {
      /** The probability that each position starts a span (0.065 in wav2vec 2.0). */
      readonly startRate: number
      /** The length of every span (10 in wav2vec 2.0); overlapping spans merge. */
      readonly span: number
    }
  | {
      /** The expected share of masked positions, in (0, 1). */
      readonly rate: number
      /** The mean length of a masked run (3 in Zerveas et al., 2021): runs are geometric, so are the gaps. */
      readonly meanSpan: number
    }

/**
 * A mask of contiguous spans over a sequence, true where hidden. With `startRate` and `span`, each position starts
 * a span of `span` positions with the given probability and the spans are united (wav2vec 2.0, HuBERT: the masked share
 * is about 1 - (1 - startRate)^span). With `rate` and `meanSpan`, masked runs and the unmasked runs between them
 * have geometric lengths with means `meanSpan` and `meanSpan (1 - rate) / rate`, so every position is masked with
 * probability `rate` (Zerveas et al., 2021).
 *
 * @param length - The sequence length.
 * @param options - startRate and span, or rate and meanSpan.
 * @param key - Key of the draws.
 * @returns A bool tensor `[length]`, true for hidden positions.
 * @index function Span masks for sequences: fixed spans from random starts or geometric runs.
 * @example
 * ```ts
 * import { spanMask } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(spanMask(6, { startRate: 1, span: 6 }, key(0))) // => [1, 1, 1, 1, 1, 1]
 * ```
 */
export function spanMask(length: number, options: SpanMaskOptions, key: Key): Tensor<'bool'> {
  if (!Number.isInteger(length) || length < 1)
    throw new OmaiError('value', `spanMask: length must be a positive integer, got ${length}`)
  if ('span' in options) {
    const { startRate, span } = options
    if (!(startRate >= 0 && startRate <= 1) || !Number.isInteger(span) || span < 1)
      throw new OmaiError('value', 'spanMask: startRate must be in [0, 1] and span a positive integer')
    // Position t is hidden when some start lies in [t - span + 1, t]: a difference of running counts.
    const running = cumsum(cast(less(uniform(key, [length]), startRate), 'int32'))
    const lag = Math.min(span, length)
    const before = concat([zeros([lag], { dtype: 'int32' }), sliceAxis(running, 0, 0, length - lag)])
    return primalOf(greater(sub(running, before), 0)) as Tensor<'bool'>
  }
  const { rate, meanSpan } = options
  if (!(rate > 0 && rate < 1) || !(meanSpan >= 1))
    throw new OmaiError('value', 'spanMask: rate must be in (0, 1) and meanSpan at least 1')
  const leaveMasked = 1 / meanSpan
  const leaveVisible = rate / ((1 - rate) * meanSpan)
  if (leaveVisible > 1)
    throw new OmaiError(
      'value',
      'spanMask: meanSpan is too short for the rate (gaps would be shorter than one position)',
    )
  const masked = geometric(foldIn(key, 0), leaveMasked, [length])
  const visible = geometric(foldIn(key, 1), leaveVisible, [length])
  const startsMasked = item(cast(uniform(foldIn(key, 2), [1]), 'float64')) < rate
  // Runs alternate starting with a masked one; 2 L runs of at least one position cover the sequence.
  const runs = reshape(startsMasked ? stack([masked, visible], 1) : stack([visible, masked], 1), [-1])
  const index = searchsorted(cumsum(runs), arange(length), 'right')
  return primalOf(equal(mod(index, 2), startsMasked ? 0 : 1)) as Tensor<'bool'>
}
