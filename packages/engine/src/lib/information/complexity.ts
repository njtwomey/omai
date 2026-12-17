/**
 * Measures of how complex or unpredictable a sequence is: the normalised compression distance (similarity by how well
 * two items compress together) and its distance matrix, Lempel-Ziv complexity, block entropies and entropy-rate
 * estimates including the exact rate of a Markov chain, and the approximate and sample entropies used on physiological
 * time series.
 */

import { argsortOf, meanOf, OmaiError, pairwiseSum, varianceOf } from '../base/index.ts'
import { nextAfter } from '../numerics/approximation/index.ts'
import { solve } from '../numerics/linalg/index.ts'
import { add, div, fromStorage, log, type TensorLike, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  contractSchema,
  type RealSteps,
  runAlgorithm,
  stateFromJson,
  stateToJson,
  stepChannels,
} from '../trace/index.ts'
import { countsOf, entropyOfCounts, float, type Labels, labelCodes, logOfBase } from './_shared.ts'
import { asBytes, type ByteInput, deflate, gzipCompress, zlibCompress } from './deflate.ts'
import { type LzPath, lzContract } from './dictionary-coding.ts'

/** A compressor for the compression distance: a named format, or any function giving the compressed length. */
export type Compressor = 'zlib' | 'gzip' | 'deflate' | ((bytes: Uint8Array) => number)

function compressedLength(bytes: Uint8Array, compressor: Compressor, level: number): number {
  if (typeof compressor === 'function') return compressor(bytes)
  if (compressor === 'gzip') return gzipCompress(bytes, { level }).length
  if (compressor === 'deflate') return deflate(bytes, { level }).length
  return zlibCompress(bytes, { level }).length
}

/** Options of the compression distances. */
export interface CompressionOptions {
  /** The compressor (default `'zlib'`). */
  readonly compressor?: Compressor
  /** Compression level of the named compressors (default 9). */
  readonly level?: number
}

/**
 * The normalised compression distance (Cilibrasi and Vitanyi 2005), a computable stand-in for the normalised
 * information distance: NCD(x, y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y)), with C the compressed length. Near 0
 * for objects that share most of their information, near 1 (or slightly above) for unrelated ones.
 *
 * @param x - The first object (bytes, byte values or a string).
 * @param y - The second.
 * @param options - Compressor and level.
 * @returns The distance.
 * @concept compression-distance
 * @example
 * ```ts
 * import { normalisedCompressionDistance } from 'omai-engine/information'
 * const a = 'the quick brown fox jumps over the lazy dog. '.repeat(8)
 * normalisedCompressionDistance(a, a) < 0.1 // => true
 * ```
 */
export function normalisedCompressionDistance(x: ByteInput, y: ByteInput, options: CompressionOptions = {}): number {
  const a = asBytes(x)
  const b = asBytes(y)
  const compressor = options.compressor ?? 'zlib'
  const level = options.level ?? 9
  const ab = new Uint8Array(a.length + b.length)
  ab.set(a)
  ab.set(b, a.length)
  const ca = compressedLength(a, compressor, level)
  const cb = compressedLength(b, compressor, level)
  return (compressedLength(ab, compressor, level) - Math.min(ca, cb)) / Math.max(ca, cb)
}

/**
 * The matrix of normalised compression distances between items (each item compressed once), for clustering or k-NN
 * classification by compression.
 *
 * @param items - The objects.
 * @param options - Compressor and level.
 * @returns The `[n, n]` distances (zero on the diagonal).
 * @concept compression-distance
 * @example
 * ```ts
 * import { compressionDistanceMatrix } from 'omai-engine/information'
 * compressionDistanceMatrix(['abcabcabc', 'abcabcabc'])[0][0] // => 0
 * ```
 */
export function compressionDistanceMatrix(items: readonly ByteInput[], options: CompressionOptions = {}): number[][] {
  const bytes = items.map(asBytes)
  const compressor = options.compressor ?? 'zlib'
  const level = options.level ?? 9
  const single = bytes.map((b) => compressedLength(b, compressor, level))
  return bytes.map((a, i) =>
    bytes.map((b, j) => {
      if (i === j) return 0
      const ab = new Uint8Array(a.length + b.length)
      ab.set(a)
      ab.set(b, a.length)
      const ca = single[i] ?? 0
      const cb = single[j] ?? 0
      return (compressedLength(ab, compressor, level) - Math.min(ca, cb)) / Math.max(ca, cb)
    }),
  )
}

/**
 * The state of {@link lempelZivComplexityAlgorithm}: the variables of the Kaspar-Schuster scan and the ends of the
 * phrases found so far. Steps update it in place; keep a copy of a state you want to look at later.
 */
export interface LzComplexityState {
  /** The symbols, as integer codes. */
  readonly codes: readonly number[]
  /** The number of distinct symbols. */
  readonly alphabet: number
  complexity: number
  /** The start of the phrase being matched. */
  prefix: number
  /** The length matched so far. */
  length: number
  /** The longest match tried for this phrase. */
  longest: number
  /** The start of the candidate earlier occurrence. */
  pointer: number
  /** The end of each phrase found, in order. */
  readonly phrases: number[]
  /** True once the scan has run out and the last, partial phrase was counted. */
  finished: boolean
}

/** What {@link lempelZivComplexityAlgorithm} writes. */
export interface LempelZivComplexityChannels {
  readonly 'lz/position': RealSteps
  readonly 'lz/match': CountSteps
  readonly 'lz/offset': RealSteps
  readonly 'lz/phrase': CountSteps
  readonly 'lz/ratio': RealSteps
}

/**
 * The channels of {@link lempelZivComplexityAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { lempelZivComplexityChannels } from 'omai-engine/information'
 * Object.keys(lempelZivComplexityChannels).length // => 5
 * ```
 */
export const lempelZivComplexityChannels: ChannelTable<LempelZivComplexityChannels> = {
  'lz/position': stepChannels.real(lzContract['lz/position'].description),
  'lz/match': stepChannels.integer(lzContract['lz/match'].description),
  'lz/offset': stepChannels.real(lzContract['lz/offset'].description),
  'lz/phrase': stepChannels.integer(lzContract['lz/phrase'].description),
  'lz/ratio': stepChannels.real(lzContract['lz/ratio'].description, 'lower'),
}

/**
 * The Lempel-Ziv (1976) complexity of a sequence as a stepped algorithm (the Kaspar-Schuster scan), one phrase per
 * step: the scan compares the current phrase with earlier starting points until a phrase is found that has not
 * occurred before. It logs the position reached, the longest earlier match for the phrase, the phrases so far and their
 * ratio to the symbols consumed, and is done (`completed`) when the sequence is consumed. The state serialises; the
 * normalised complexity is read with {@link lempelZivComplexity}.
 *
 * @param sequence - The symbols (a string is taken character by character).
 * @returns The algorithm.
 * @concept lempel-ziv-complexity
 * @index algorithm Lempel-Ziv complexity of a sequence.
 * @example
 * ```ts
 * import { lempelZivComplexityAlgorithm } from 'omai-engine/information'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const run = runAlgorithm(lempelZivComplexityAlgorithm('1001111011000010'), { maxSteps: 40 })
 * [run.state.complexity, run.state.phrases] // => [6, [1, 2, 4, 8, 12, 16]]
 * ```
 */
export function lempelZivComplexityAlgorithm(sequence: string | Labels): Algorithm<LzComplexityState, LzPath> {
  const s0 = typeof sequence === 'string' ? Array.from(sequence, (c) => c.codePointAt(0) ?? 0) : sequence
  const { codes, m } = labelCodes(s0 as Labels, 'lempelZivComplexity')
  const n = codes.length
  return {
    name: 'information/lempel-ziv-complexity',
    schema: contractSchema(lzContract),
    config: { n, alphabet: m },
    init: () => ({
      codes: Array.from(codes),
      alphabet: m,
      complexity: 1,
      prefix: 1,
      length: 1,
      longest: 1,
      pointer: 0,
      phrases: [1],
      finished: false,
    }),
    step: (s, ctx) => {
      const before = s.complexity
      while (s.prefix + s.length <= n && s.complexity === before) {
        if (codes[s.pointer + s.length - 1] === codes[s.prefix + s.length - 1]) s.length++
        else {
          s.longest = Math.max(s.length, s.longest)
          s.pointer++
          if (s.pointer === s.prefix) {
            s.complexity++
            s.prefix += s.longest
            s.pointer = 0
            s.phrases.push(s.prefix)
            ctx.log('lz/match', s.longest)
            s.longest = 1
          }
          s.length = 1
        }
      }
      if (s.complexity === before && !(s.prefix + s.length <= n)) {
        if (s.length !== 1) {
          s.complexity++
          s.phrases.push(n)
        }
        s.finished = true
      }
      ctx.log('lz/position', Math.min(s.prefix, n))
      ctx.log('lz/offset', s.pointer)
      ctx.log('lz/phrase', s.complexity)
      ctx.log('lz/ratio', s.complexity / Math.max(1, Math.min(s.prefix, n)))
      return s
    },
    done: (s) => (s.finished ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? `all ${n} symbols are parsed` : undefined),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as LzComplexityState,
  }
}

/**
 * The Lempel-Ziv (1976) complexity of a sequence: the number of new phrases met when the sequence is parsed from left
 * to right, each phrase the shortest one that has not occurred before (the Kaspar-Schuster algorithm, as antropy's
 * `lziv_complexity`). Normalised, c / (n / log_b n) with b the number of distinct symbols, it estimates the entropy
 * rate in base-b units for ergodic sources. {@link lempelZivComplexityAlgorithm} run to the end.
 *
 * @param sequence - The symbols (a string is taken character by character).
 * @param options - `normalise` (default false).
 * @returns The complexity (an integer unless normalised).
 * @concept lempel-ziv-complexity
 * @example
 * ```ts
 * import { lempelZivComplexity } from 'omai-engine/information'
 * // Phrases 1 / 0 / 01 / 1110 / 1100 / 0010.
 * lempelZivComplexity('1001111011000010') // => 6
 * lempelZivComplexity('1001111011000010', { normalise: true }) // => 1.5
 * ```
 */
export function lempelZivComplexity(sequence: string | Labels, options: { readonly normalise?: boolean } = {}): number {
  const { state } = runAlgorithm(lempelZivComplexityAlgorithm(sequence), { maxSteps: Number.MAX_SAFE_INTEGER })
  if (options.normalise !== true) return state.complexity
  const n = state.codes.length
  const base = Math.max(2, state.alphabet)
  return state.complexity / (n / (Math.log(n) / Math.log(base)))
}

/**
 * The plug-in block entropy H_L: the entropy of the empirical distribution of the overlapping blocks of L consecutive
 * symbols.
 *
 * @param sequence - The symbols.
 * @param length - The block length L >= 1.
 * @param options - The base (default e).
 * @returns H_L.
 * @concept entropy-rate
 * @example
 * ```ts
 * import { blockEntropy } from 'omai-engine/information'
 * blockEntropy([0, 1, 0, 1, 0, 1, 0, 1, 0], 2, { base: 2 }) // => 1
 * ```
 */
export function blockEntropy(sequence: Labels, length: number, options: { readonly base?: number } = {}): number {
  const { codes } = labelCodes(sequence, 'blockEntropy')
  if (!Number.isInteger(length) || length < 1 || length > codes.length)
    throw new OmaiError('value', 'blockEntropy: the block length must lie in [1, n]')
  const blocks = Array.from({ length: codes.length - length + 1 }, (_, i) =>
    Array.from(codes.subarray(i, i + length)).join(','),
  )
  const { codes: blockCodes, m } = labelCodes(blocks, 'blockEntropy')
  return entropyOfCounts(countsOf(blockCodes, m)) / logOfBase(options.base)
}

/**
 * The plug-in entropy-rate estimate H(X_(k+1) | X_1 ... X_k): the conditional entropy of the symbol that follows each
 * context of k symbols, from the counts of the (k + 1)-blocks and of their k-symbol prefixes (so it is never negative
 * and is zero for a sequence whose next symbol is determined by the last k). It decreases towards the entropy rate as k
 * grows, until the sample runs out.
 *
 * @param sequence - The symbols.
 * @param options - The context length k (default 1) and the base.
 * @returns The estimate.
 * @concept entropy-rate
 * @example
 * ```ts
 * import { entropyRate } from 'omai-engine/information'
 * // A periodic sequence is fully predictable from its last symbol.
 * entropyRate([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]) // => 0
 * ```
 */
export function entropyRate(
  sequence: Labels,
  options: { readonly order?: number; readonly base?: number } = {},
): number {
  const k = options.order ?? 1
  const { codes } = labelCodes(sequence, 'entropyRate')
  if (!Number.isInteger(k) || k < 0 || k >= codes.length)
    throw new OmaiError('value', 'entropyRate: order must be an integer in [0, n)')
  const starts = codes.length - k
  const key = (i: number, l: number): string => Array.from(codes.subarray(i, i + l)).join(',')
  const h = (l: number): number => {
    const { codes: c, m } = labelCodes(
      Array.from({ length: starts }, (_, i) => key(i, l)),
      'entropyRate',
    )
    return entropyOfCounts(countsOf(c, m))
  }
  return (h(k + 1) - (k === 0 ? 0 : h(k))) / logOfBase(options.base)
}

/**
 * The entropy rate of a stationary Markov chain, -sum_i pi_i sum_j P_ij log P_ij, with pi the stationary
 * distribution (solved from pi P = pi, sum pi = 1).
 *
 * @param transition - The transition matrix `[states, states]` (rows sum to one; the chain must be irreducible).
 * @param options - The base (default e).
 * @returns The entropy rate.
 * @concept entropy-rate
 * @example
 * ```ts
 * import { markovEntropyRate } from 'omai-engine/information'
 * markovEntropyRate([[0.5, 0.5], [0.5, 0.5]], { base: 2 }) // => 1
 * ```
 */
export function markovEntropyRate(transition: TensorLike, options: { readonly base?: number } = {}): number {
  const v = float(transition)
  const n = v.shape[0] ?? 0
  if (v.shape.length !== 2 || v.shape[1] !== n || n === 0)
    throw new OmaiError('shape', 'markovEntropyRate: expected a square transition matrix')
  const p = toFlat(v)
  for (let i = 0; i < n; i++) {
    const row = p.slice(i * n, (i + 1) * n)
    if (row.some((x) => !(x >= 0)) || Math.abs(pairwiseSum(row) - 1) > 1e-9)
      throw new OmaiError('value', `markovEntropyRate: row ${i} is not a distribution`)
  }
  // (P^T - I) pi = 0 with the last equation replaced by sum pi = 1.
  const a = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === n - 1 ? 1 : (p[j * n + i] ?? 0) - (i === j ? 1 : 0))),
  )
  const b = Array.from({ length: n }, (_, i) => (i === n - 1 ? 1 : 0))
  const pi = toFlat(solve(a, b))
  const terms: number[] = []
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const pij = p[i * n + j] ?? 0
      if (pij > 0) terms.push(-(pi[i] ?? 0) * pij * Math.log(pij))
    }
  return pairwiseSum(terms) / logOfBase(options.base)
}

/** Options of approximate and sample entropy. */
export interface TemplateEntropyOptions {
  /** The embedding dimension m (default 2). */
  readonly order?: number
  /** The tolerance r (default 0.2 times the population standard deviation, as antropy). */
  readonly tolerance?: number
}

function templateSetup(
  x: TensorLike,
  options: TemplateEntropyOptions,
  name: string,
): { xs: number[]; m: number; r: number } {
  const xs = toFlat(float(x))
  const m = options.order ?? 2
  if (!Number.isInteger(m) || m < 1 || xs.length < m + 2)
    throw new OmaiError('value', `${name}: need an integer order >= 1 and at least order + 2 samples`)
  const r = options.tolerance ?? 0.2 * Math.sqrt(varianceOf(xs))
  if (!(r >= 0)) throw new OmaiError('value', `${name}: the tolerance must be non-negative`)
  return { xs, m, r }
}

/** The series as a Float64Array, refused when a sample is missing or infinite (a tolerance cannot compare it). */
function finiteSeries(xs: ArrayLike<number>, name: string): Float64Array {
  for (let i = 0; i < xs.length; i++) {
    const v = xs[i] as number
    if (v - v !== 0)
      throw new OmaiError(
        'value',
        `${name}: the series has a non-finite entry (${Number.isNaN(v) ? 'NaN' : v > 0 ? 'Infinity' : '-Infinity'} at index ${i}); the routine needs finite numbers`,
      )
  }
  return xs instanceof Float64Array ? xs : Float64Array.from(xs)
}

/**
 * For each template of length m (starting at 0 to `shorter` - 1) and of length m + 1 (starting at 0 to `longer` - 1, at most
 * `shorter`), how many other templates lie within `r` of it in the max norm: the matches of the longer templates are among
 * those of the shorter. The starting values are sorted once, and a template compares itself only with those whose first
 * value is within `r` of its own (the scan stops at the first that is not), so the work follows the number of such pairs
 * and no tree is built or searched. The counts are integers, so the entropies made of them do not depend on how they were
 * counted.
 */
function templateMatches(
  xs: Float64Array,
  m: number,
  shorter: number,
  longer: number,
  r: number,
): { readonly shorter: Int32Array; readonly longer: Int32Array } {
  const short = new Int32Array(shorter)
  const long = new Int32Array(longer)
  const order = argsortOf(xs.subarray(0, shorter))
  for (let p = 0; p < shorter; p++) {
    const i = order[p] as number
    const xi = xs[i] as number
    for (let q = p + 1; q < shorter; q++) {
      const j = order[q] as number
      if ((xs[j] as number) - xi > r) break
      let k = 1
      while (k < m && Math.abs((xs[i + k] as number) - (xs[j + k] as number)) <= r) k++
      if (k < m) continue
      short[i] = (short[i] as number) + 1
      short[j] = (short[j] as number) + 1
      if (i < longer && j < longer && Math.abs((xs[i + m] as number) - (xs[j + m] as number)) <= r) {
        long[i] = (long[i] as number) + 1
        long[j] = (long[j] as number) + 1
      }
    }
  }
  return { shorter: short, longer: long }
}

/** The mean over the templates of the log of the fraction of the `count` templates within the tolerance of each (itself included). */
function meanLogFraction(others: Int32Array, count: number): number {
  const matched = fromStorage(Float64Array.from(others), [others.length], 'float64')
  return meanOf(toFlat(log(div(add(matched, 1), count))))
}

/**
 * Pincus's approximate entropy ApEn(m, r) = phi_m - phi_(m+1), with phi_m the average log fraction of length-m
 * templates within max-norm distance r of each template (self-matches included, so the log is defined): a regularity
 * statistic, low for predictable series. Neighbours are counted directly in the embedded space (the counts antropy's
 * `app_entropy` gets from a KD tree).
 *
 * @param x - The series.
 * @param options - Order m and tolerance r.
 * @returns ApEn in nats.
 * @concept approximate-entropy
 * @index function Approximate entropy of a series.
 * @example
 * ```ts
 * import { approximateEntropy } from 'omai-engine/information'
 * // A period-two series is perfectly regular.
 * Math.abs(approximateEntropy([1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2])) < 0.05 // => true
 * ```
 */
export function approximateEntropy(x: TensorLike, options: TemplateEntropyOptions = {}): number {
  const { xs, m, r } = templateSetup(x, options, 'approximateEntropy')
  const series = finiteSeries(xs, 'approximateEntropy')
  const { shorter, longer } = templateMatches(series, m, series.length - m + 1, series.length - m, r)
  return meanLogFraction(shorter, series.length - m + 1) - meanLogFraction(longer, series.length - m)
}

/**
 * Richman and Moorman's sample entropy SampEn(m, r) = -log(A / B), with B the number of pairs of length-m templates
 * closer than r in the max norm and A the number of those pairs that still match at length m + 1 (self-matches
 * excluded; the same N - m templates for both, as antropy's `sample_entropy`). Infinity when no pair matches at
 * length m + 1; NaN when none matches at length m.
 *
 * @param x - The series.
 * @param options - Order m and tolerance r.
 * @returns SampEn in nats.
 * @concept sample-entropy
 * @index function Sample entropy of a series.
 * @example
 * ```ts
 * import { sampleEntropy } from 'omai-engine/information'
 * sampleEntropy([1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2]) // => 0
 * ```
 */
export function sampleEntropy(x: TensorLike, options: TemplateEntropyOptions = {}): number {
  const { xs, m, r } = templateSetup(x, options, 'sampleEntropy')
  // Pairs closer than r: at most the largest number below it, and none at all when r is zero.
  if (!(r > 0)) return Number.NaN
  const series = finiteSeries(xs, 'sampleEntropy')
  const count = series.length - m
  const { shorter, longer } = templateMatches(series, m, count, count, nextAfter(r, 0))
  const b = pairwiseSum(shorter) / 2
  const a = pairwiseSum(longer) / 2
  if (b === 0) return Number.NaN
  if (a === 0) return Number.POSITIVE_INFINITY
  return -Math.log(a / b)
}
