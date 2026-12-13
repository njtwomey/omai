/**
 * Samplers: the order in which rows are visited in each epoch, as in torch's `Sampler` classes, as functions of the
 * epoch so random orders are reshuffled reproducibly. Sequential, random, weighted, subset-random and batch samplers,
 * plus `balancedWeights` for inverse-frequency class weights and, for mixtures of sources, `temperatureWeights`,
 * `unimaxWeights` and `epochsPerSource`.
 */

import { OmaiError } from '../base/index.ts'
import { categorical, foldIn, type Key, permutation, randint, uniform } from '../random/index.ts'
import { fromStorage, type Tensor, type TensorLike, toVector } from '../tensor/index.ts'

/**
 * The order in which rows are visited in one epoch (a torch `Sampler`): a function of the epoch number, so each epoch
 * of a random sampler is reshuffled from its own derived key and every epoch is reproducible.
 *
 * @concept datasets
 */
export type RowOrder = (epoch: number) => Int32Array

/**
 * Visit rows `0, 1, ..., n - 1` in order every epoch.
 *
 * @param n - The number of rows.
 * @returns The sampler.
 * @example
 * ```ts
 * import { sequentialSampler } from 'omai-engine/data'
 * Array.from(sequentialSampler(3)(0)) // => [0, 1, 2]
 * ```
 */
export function sequentialSampler(n: number): RowOrder {
  return () => Int32Array.from({ length: n }, (_, i) => i)
}

/** Options of {@link randomSampler}. */
export interface RandomSamplerOptions {
  /** Draw with replacement (default false: a permutation). */
  readonly replacement?: boolean
  /** Rows per epoch (default `n`; more than `n` needs replacement). */
  readonly numSamples?: number
}

/**
 * Visit rows in a random order, reshuffled every epoch (torch `RandomSampler`).
 *
 * @param n - The number of rows.
 * @param key - The base key; epoch `e` uses `foldIn(key, e)`.
 * @param options - Replacement and samples per epoch.
 * @returns The sampler.
 * @throws OmaiError with code `value` when more samples than rows are asked for without replacement, the number of
 *   samples is not a whole number, or samples are drawn with replacement from no rows.
 * @example
 * ```ts
 * import { randomSampler } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * Array.from(randomSampler(4, key(0))(0)).sort() // => [0, 1, 2, 3]
 * ```
 */
export function randomSampler(n: number, key: Key, options: RandomSamplerOptions = {}): RowOrder {
  const m = options.numSamples ?? n
  if (!Number.isInteger(m) || m < 0)
    throw new OmaiError('value', `randomSampler: the number of samples must be a whole number, got ${m}`)
  if (options.replacement !== true && m > n)
    throw new OmaiError('value', `randomSampler: ${m} samples from ${n} rows need replacement`)
  if (m > 0 && n === 0) throw new OmaiError('value', `randomSampler: cannot draw ${m} samples from no rows`)
  return (epoch) => {
    const k = foldIn(key, epoch)
    if (options.replacement === true) return Int32Array.from(randint(k, [m], 0, n).data)
    return permutation(k, n).data.slice(0, m)
  }
}

/**
 * Draw rows with probability proportional to their weights (torch `WeightedRandomSampler`), for example inverse class
 * frequencies to balance classes. Takes tensors (migration, D-009: `weights` was `readonly number[]`; nested arrays
 * still work, and so does the tensor {@link balancedWeights} returns).
 *
 * @param weights - A non-negative weight per row: a vector (a tensor, a typed array or a nested array).
 * @param numSamples - Rows per epoch.
 * @param key - The base key.
 * @param options - Whether to draw with replacement (default true).
 * @returns The sampler.
 * @throws OmaiError with code `value` when too few rows have positive weight for sampling without replacement or no row
 * has positive weight, and `shape` unless `weights` is a vector.
 * @example
 * ```ts
 * import { weightedRandomSampler } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * Array.from(weightedRandomSampler([0, 1, 0], 3, key(0))(0)) // => [1, 1, 1]
 * ```
 */
export function weightedRandomSampler(
  weights: TensorLike,
  numSamples: number,
  key: Key,
  options: { readonly replacement?: boolean } = {},
): RowOrder {
  const score = toVector(weights, 'weightedRandomSampler')
  const positive = score.filter((w) => w > 0).length
  if (numSamples > 0 && positive === 0)
    throw new OmaiError('value', 'weightedRandomSampler: the weights have no positive entry to draw from')
  if (options.replacement === false && numSamples > positive)
    throw new OmaiError('value', `weightedRandomSampler: ${numSamples} draws from ${positive} rows without replacement`)
  return (epoch) => {
    const k = foldIn(key, epoch)
    if (options.replacement !== false) return Int32Array.from(categorical(k, score, [numSamples]).data)
    // Without replacement: Efraimidis-Spirakis keys u^(1/w), the largest numSamples.
    const u = uniform(k, [score.length]).data
    const scored = score.map((w, i) => [w > 0 ? Math.log(u[i] ?? 0) / w : -Infinity, i] as const)
    scored.sort((a, b) => b[0] - a[0] || a[1] - b[1])
    return Int32Array.from(scored.slice(0, numSamples), (s) => s[1])
  }
}

/**
 * Visit a fixed subset of rows in a random order every epoch (torch `SubsetRandomSampler`).
 *
 * @param indices - The rows to visit.
 * @param key - The base key.
 * @returns The sampler.
 * @example
 * ```ts
 * import { subsetRandomSampler } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * Array.from(subsetRandomSampler([5, 7], key(0))(0)).sort() // => [5, 7]
 * ```
 */
export function subsetRandomSampler(indices: readonly number[], key: Key): RowOrder {
  return (epoch) => {
    const p = permutation(foldIn(key, epoch), indices.length).data
    return Int32Array.from(p, (i) => indices[i] ?? 0)
  }
}

/**
 * Inverse-frequency weights per row, `n / (k * count(class))` (sklearn's `compute_sample_weight('balanced')`), for
 * class-balanced sampling or weighting. Takes and returns tensors (migration, D-009: `labels` was `readonly number[]` and
 * the weights a `number[]`; nested arrays still work as input, and the result feeds {@link weightedRandomSampler}).
 *
 * @param labels - The class of each row: a vector (a tensor such as a dataset's `y`, a typed array or a nested array).
 * @returns A float64 tensor of shape `[n]`, a weight per row.
 * @throws OmaiError with code `shape` unless `labels` is a vector.
 * @index function Inverse-frequency weights per row, n /, for class-balanced sampling or weighting.
 * @example
 * ```ts
 * import { balancedWeights } from 'omai-engine/data'
 * Array.from(balancedWeights([0, 0, 0, 1]).data) // => [0.6666666666666666, 0.6666666666666666, 0.6666666666666666, 2]
 * ```
 */
export function balancedWeights(labels: TensorLike): Tensor<'float64'> {
  const classes = toVector(labels, 'balancedWeights')
  const counts = new Map<number, number>()
  for (const c of classes) counts.set(c, (counts.get(c) ?? 0) + 1)
  const k = counts.size
  return fromStorage(
    Float64Array.from(classes, (c) => classes.length / (k * (counts.get(c) ?? 1))),
    [classes.length],
    'float64',
  )
}

/**
 * Sampling weights for a mixture of sources by temperature (Raffel et al., 2020): each source's weight is proportional
 * to its size to the power 1/T, so T = 1 samples by size and a large T samples the sources equally.
 *
 * @param sizes - The number of examples in each source.
 * @param temperature - The temperature T > 0.
 * @returns The weights, summing to 1.
 * @throws OmaiError with code `value` for a temperature that is not positive.
 * @index function Temperature-scaled sampling weights for a mixture of data sources.
 * @example
 * ```ts
 * import { temperatureWeights } from 'omai-engine/data'
 * Array.from(temperatureWeights([100, 10, 1], 2).data, (w) => Number(w.toFixed(4))) // => [0.7061, 0.2233, 0.0706]
 * ```
 */
export function temperatureWeights(sizes: TensorLike, temperature: number): Tensor<'float64'> {
  if (!(temperature > 0))
    throw new OmaiError('value', `temperatureWeights: temperature must be > 0, got ${temperature}`)
  const scaled = toVector(sizes, 'temperatureWeights').map((n) => n ** (1 / temperature))
  const total = scaled.reduce((a, b) => a + b, 0)
  return fromStorage(
    Float64Array.from(scaled, (w) => w / total),
    [scaled.length],
    'float64',
  )
}

/**
 * UniMax sampling weights (Chung et al., 2023): share a budget of examples as evenly as possible over the sources
 * while no source is repeated more than `maxEpochs` times. Sources are filled from the smallest, each taking the
 * smaller of an equal share of what is left and its cap.
 *
 * @param sizes - The number of examples in each source.
 * @param budget - The number of examples to draw in all.
 * @param maxEpochs - The most times any source may be repeated.
 * @returns The weights: each source's share of the budget (they sum to less than 1 when the caps leave some unused).
 * @index function UniMax sampling weights: even shares with a cap on repeats.
 * @example
 * ```ts
 * import { unimaxWeights } from 'omai-engine/data'
 * Array.from(unimaxWeights([100, 10, 1], 60, 2).data, (w) => Number(w.toFixed(4))) // => [0.6333, 0.3333, 0.0333]
 * ```
 */
export function unimaxWeights(sizes: TensorLike, budget: number, maxEpochs: number): Tensor<'float64'> {
  if (!(budget > 0 && maxEpochs > 0)) throw new OmaiError('value', 'unimaxWeights: budget and maxEpochs must be > 0')
  const counts = toVector(sizes, 'unimaxWeights')
  const ascending = Array.from(counts.keys()).sort((a, b) => (counts[a] ?? 0) - (counts[b] ?? 0))
  const share = new Float64Array(counts.length)
  let left = budget
  for (const [rank, i] of ascending.entries()) {
    const taken = Math.min(left / (ascending.length - rank), maxEpochs * (counts[i] ?? 0))
    share[i] = taken / budget
    left -= taken
  }
  return fromStorage(share, [share.length], 'float64')
}

/**
 * How many passes over each source a mixture makes: `weights[i] · budget / sizes[i]`.
 *
 * @param weights - The sampling weight of each source.
 * @param sizes - The number of examples in each source.
 * @param budget - The number of examples drawn in all.
 * @returns The expected epochs of each source.
 * @throws OmaiError with code `shape` unless there is one weight per source.
 * @index function Expected epochs over each source under mixture sampling weights.
 * @example
 * ```ts
 * import { epochsPerSource } from 'omai-engine/data'
 * Array.from(epochsPerSource([0.5, 0.5], [100, 10], 200).data) // => [1, 10]
 * ```
 */
export function epochsPerSource(weights: TensorLike, sizes: TensorLike, budget: number): Tensor<'float64'> {
  const w = toVector(weights, 'epochsPerSource')
  const counts = toVector(sizes, 'epochsPerSource')
  if (w.length !== counts.length) throw new OmaiError('shape', 'epochsPerSource: one weight per source')
  return fromStorage(
    Float64Array.from(w, (v, i) => (v * budget) / (counts[i] ?? 1)),
    [w.length],
    'float64',
  )
}

/**
 * Group a sampler's order into batches of row indices (torch `BatchSampler`).
 *
 * @param sampler - The row order.
 * @param batchSize - Rows per batch.
 * @param dropLast - Drop a final batch smaller than `batchSize` (default false).
 * @returns A function from the epoch to its batches of indices.
 * @throws OmaiError with code `value` unless `batchSize` is a whole number of at least 1.
 * @example
 * ```ts
 * import { batchSampler, sequentialSampler } from 'omai-engine/data'
 * batchSampler(sequentialSampler(5), 2)(0).map((b) => Array.from(b)) // => [[0, 1], [2, 3], [4]]
 * ```
 */
export function batchSampler(sampler: RowOrder, batchSize: number, dropLast = false): (epoch: number) => Int32Array[] {
  if (!(Number.isInteger(batchSize) && batchSize >= 1))
    throw new OmaiError('value', `batchSampler: the batch size must be a whole number of at least 1, got ${batchSize}`)
  return (epoch) => {
    const order = sampler(epoch)
    const out: Int32Array[] = []
    for (let start = 0; start < order.length; start += batchSize) {
      const stop = Math.min(order.length, start + batchSize)
      if (dropLast && stop - start < batchSize) break
      out.push(order.slice(start, stop))
    }
    return out
  }
}
