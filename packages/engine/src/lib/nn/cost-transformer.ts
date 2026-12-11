/**
 * The cost of attention and of the token-wise layers of a transformer from numbers alone, no module built: the
 * query-key pairs, multiply-adds and score memory of full, flash, windowed, block-local, factorised (space then time),
 * low-rank and kernelised attention, and the multiply-adds of a block's projections and feed-forward layer. Counts are
 * multiply-adds as in `cost.ts`, per layer for one sequence.
 */

import { OmaiError } from '../base/index.ts'

/** The attention patterns {@link attentionCost} counts. */
export type AttentionPattern = 'full' | 'flash' | 'window' | 'block' | 'factorised' | 'linformer' | 'linear' | 'lsh'

/** Options of {@link attentionCost}; each pattern reads the ones named in its description. */
export interface AttentionCostOptions {
  /** The total width of the heads (heads times head width), which multiplies every count (default 1). */
  readonly width?: number
  /** 'window': keys per query (a query sees the most recent `window` positions, itself included). */
  readonly window?: number
  /** 'block' and 'flash': the block (tile) side. */
  readonly blockSize?: number
  /** 'factorised': frames and tokens per frame; the sequence is `frames * perFrame` tokens in frame-major order. */
  readonly frames?: number
  readonly perFrame?: number
  /** 'linformer': the rank the keys and values are projected to. */
  readonly rank?: number
  /** 'linear': the feature dimension of the kernel feature map. */
  readonly features?: number
  /** 'lsh': buckets per round and rounds. */
  readonly buckets?: number
  readonly rounds?: number
}

/** What {@link attentionCost} returns. */
export interface AttentionCost {
  /** Query-key pairs scored per head (for the kernelised pattern, n times the features, the work in place of pairs). */
  readonly pairs: number
  /** Multiply-adds of the scores and the weighted sum of values: 2 * pairs * width. */
  readonly multiplyAdds: number
  /** Score entries held at once per head: the pairs, except for flash (one tile) and linear (the feature state). */
  readonly scoreMemory: number
}

const integer = (name: string, v: number | undefined, min = 1): number => {
  if (v === undefined || !Number.isInteger(v) || v < min)
    throw new OmaiError('value', `attentionCost: ${name} must be an integer of at least ${min}, got ${v}`)
  return v
}

/**
 * The work of one attention layer by pattern, for a sequence of n tokens. A pair is one scored query-key entry; the
 * scores and the weighted sum cost two multiply-adds per pair and unit of width.
 *
 * - 'full': every query sees every key, n^2 pairs.
 * - 'flash': the same pairs and multiply-adds, but only one `blockSize` by `blockSize` tile of scores is held (n entries
 *   of running statistics are kept besides).
 * - 'window': each query sees the `window` latest positions (fewer at the start): n w - w (w - 1) / 2 pairs.
 * - 'block': attention inside blocks of `blockSize`: floor(n / b) b^2 + (n mod b)^2 pairs.
 * - 'factorised': tokens in `frames` frames of `perFrame` tokens, attention within each frame and then, across
 *   frames, at each position: F P^2 + P F^2 pairs (the two layers added).
 * - 'linformer': keys and values projected to `rank` positions: n r pairs.
 * - 'linear': a kernel feature map of `features` dimensions replaces the softmax, so cost grows as n features (the
 *   'pairs' are n features and the state held is features by width).
 * - 'lsh': `rounds` rounds of attention inside `buckets` equal buckets: rounds n^2 / buckets pairs (Reformer).
 *
 * @param pattern - The attention pattern.
 * @param n - The number of tokens.
 * @param options - The width and the pattern's parameters.
 * @returns Pairs, multiply-adds and score memory.
 * @throws OmaiError with code `value` for a missing or non-integer parameter of the pattern.
 * @concept transformer-cost
 * @index function Attention pairs, multiply-adds and score memory by pattern: full, flash, window, factorised.
 * @example
 * ```ts
 * import { attentionCost } from 'omai-engine/nn'
 * attentionCost('full', 4096).pairs // => 16777216
 * // 16 frames of 256 tokens: attending within frames then across them.
 * attentionCost('factorised', 4096, { frames: 16, perFrame: 256 }).pairs // => 1114112
 * ```
 */
export function attentionCost(pattern: AttentionPattern, n: number, options: AttentionCostOptions = {}): AttentionCost {
  integer('n', n)
  const width = options.width ?? 1
  const done = (pairs: number, memory: number = pairs): AttentionCost => ({
    pairs,
    multiplyAdds: 2 * pairs * width,
    scoreMemory: memory,
  })
  switch (pattern) {
    case 'full':
      return done(n * n)
    case 'flash': {
      const b = Math.min(n, integer('blockSize', options.blockSize))
      return done(n * n, b * b + n)
    }
    case 'window': {
      const w = Math.min(n, integer('window', options.window))
      return done(n * w - (w * (w - 1)) / 2)
    }
    case 'block': {
      const b = Math.min(n, integer('blockSize', options.blockSize))
      return done(Math.floor(n / b) * b * b + (n % b) ** 2)
    }
    case 'factorised': {
      const [frames, perFrame] = [integer('frames', options.frames), integer('perFrame', options.perFrame)]
      if (frames * perFrame !== n)
        throw new OmaiError('value', `attentionCost: ${frames} frames of ${perFrame} tokens are not ${n} tokens`)
      return done(frames * perFrame * perFrame + perFrame * frames * frames)
    }
    case 'linformer':
      return done(n * Math.min(n, integer('rank', options.rank)))
    case 'linear': {
      const features = integer('features', options.features)
      return done(n * features, features * width)
    }
    case 'lsh': {
      const [buckets, rounds] = [integer('buckets', options.buckets), integer('rounds', options.rounds ?? 1)]
      return done((rounds * n * n) / buckets)
    }
    default:
      throw new OmaiError('value', `attentionCost: unknown pattern ${String(pattern)}`)
  }
}

/**
 * The multiply-adds of a transformer block's token-wise linear layers for n tokens at width d: four d by d projections
 * (queries, keys, values, output) and a feed-forward layer of hidden width rho d with two matrices, (4 + 2 rho) n d^2.
 *
 * @param n - The number of tokens.
 * @param width - The model width d.
 * @param ffnRatio - The feed-forward hidden width over d (default 4).
 * @returns The multiply-adds of one block's linear layers.
 * @concept transformer-cost
 * @index function Multiply-adds of a transformer block's projections and feed-forward layer.
 * @example
 * ```ts
 * import { layerLinearCost } from 'omai-engine/nn'
 * layerLinearCost(256, 1152) // => 4076863488
 * ```
 */
export function layerLinearCost(n: number, width: number, ffnRatio = 4): number {
  return (4 + 2 * ffnRatio) * n * width * width
}
