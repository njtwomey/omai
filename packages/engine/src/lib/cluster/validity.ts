/**
 * Choosing the number of clusters: the gap statistic (Tibshirani, Walther and Hastie 2001), which compares the
 * within-cluster dispersion with that of uniform reference data, the stability index (Ben-Hur, Elisseeff and Guyon
 * 2002), which asks whether clusterings of overlapping subsamples agree, and the elbow curve of k-means inertia.
 */

import { maxOf, minOf, OmaiError, toRows } from '../base/index.ts'
import { matrixView } from '../estimator/index.ts'
import { adjustedRandScore } from '../metrics/index.ts'
import { foldIn, type Key, subsample, uniform } from '../random/index.ts'
import { type TensorLike, toVector } from '../tensor/index.ts'
import { runAlgorithm, type TraceTarget, traceGrid } from '../trace/index.ts'
import { initialCentres, lloydAlgorithm, nearestCentres } from './kmeans.ts'

/** k-means by the best of `nInit` starts: the labels and the inertia. */
function bestKMeans(
  x: TensorLike,
  k: number,
  key: Key,
  nInit: number,
): { readonly labels: number[]; readonly inertia: number } {
  let best: { readonly labels: number[]; readonly inertia: number } | undefined
  for (let r = 0; r < nInit; r++) {
    const kr = foldIn(key, r)
    const out = runAlgorithm(lloydAlgorithm(x, initialCentres(x, k, 'k-means++', kr)), { maxSteps: 300, key: kr })
    const fit = nearestCentres(x, out.state.centres)
    if (best === undefined || fit.inertia < best.inertia) best = fit
  }
  return best as { readonly labels: number[]; readonly inertia: number }
}

/**
 * A clustering of rows into k groups for the validity indices: the labels of the rows (any integers; a negative label is
 * noise), given the key for its randomness. The default is k-means with k-means++ starts.
 */
export type Clusterer = (x: number[][], k: number, key: Key) => readonly number[]

/**
 * A clustering that is built once for a set of rows and then cut at any number of clusters, as a hierarchy is: `fit`
 * returns the labels of the rows for a given k. {@link gapStatistic} then clusters each reference set once, not once for
 * every k.
 */
export interface NestedClusterer {
  readonly fit: (x: number[][], key: Key) => (k: number) => readonly number[]
}

/** The pooled within-cluster sum of squared distances to the cluster means, for rows with labels (noise labels are ignored). */
function pooledDispersion(rows: readonly number[][], labels: readonly number[]): number {
  const sums = new Map<number, { n: number; total: number[] }>()
  for (const [i, l] of labels.entries()) {
    if (l < 0) continue
    const row = rows[i] as number[]
    const entry = sums.get(l) ?? { n: 0, total: row.map(() => 0) }
    entry.n += 1
    for (const [q, v] of row.entries()) entry.total[q] = (entry.total[q] ?? 0) + v
    sums.set(l, entry)
  }
  let dispersion = 0
  for (const [i, l] of labels.entries()) {
    const entry = sums.get(l)
    if (l < 0 || entry === undefined) continue
    for (const [q, v] of (rows[i] as number[]).entries()) dispersion += (v - (entry.total[q] ?? 0) / entry.n) ** 2
  }
  return dispersion
}

/**
 * The elbow curve: k-means inertia for each number of clusters, for choosing k by eye.
 *
 * @param x - Points `[n, d]`.
 * @param ks - The numbers of clusters to try.
 * @param key - Randomness for the starts.
 * @param nInit - Starts per k (default 3).
 * @param trace - The tracer, policy and parent of a run that records one step per k (default: nothing recorded).
 * @returns The numbers of clusters and the inertia of each fit.
 * @example
 * ```ts
 * import { kmeansElbow } from 'omai-engine/cluster'
 * import { key } from 'omai-engine/random'
 * const x = [[0], [1], [10], [11], [20], [21]]
 * kmeansElbow(x, [1, 3], key(0)).inertia.map((v) => Math.round(v)) // => [402, 2]
 * ```
 */
export function kmeansElbow(
  x: TensorLike,
  ks: TensorLike,
  key: Key,
  nInit = 3,
  trace: TraceTarget = {},
): { readonly ks: readonly number[]; readonly inertia: number[] } {
  const ksFlat = toVector(ks, 'kmeansElbow')
  return traceGrid(
    'kmeansElbow',
    trace,
    {
      k: { description: 'the number of clusters at this point' },
      inertia: {
        description: 'the within-cluster sum of squares at this k',
        direction: 'lower',
        quantity: 'objective',
      },
    },
    () => ({ ks: ksFlat, inertia: ksFlat.map((k, i) => bestKMeans(x, k, foldIn(key, i), nInit).inertia) }),
    (curve) => ({ k: curve.ks, inertia: curve.inertia }),
  )
}

/** The result of the gap statistic. */
export interface GapStatistic {
  readonly ks: readonly number[]
  /** log of the pooled within-cluster dispersion of the data, per k. */
  readonly logDispersion: number[]
  /** The mean log dispersion of the reference data, per k. */
  readonly expectedLogDispersion: number[]
  /** The gap: expected minus observed log dispersion. */
  readonly gap: number[]
  /** The simulation error of the gap, per k. */
  readonly se: number[]
  /** The smallest k whose gap is within one standard error of the next (Tibshirani's rule); the last k if none. */
  readonly best: number
}

/**
 * The gap statistic (Tibshirani, Walther and Hastie 2001): for each k, how much further the log within-cluster
 * dispersion of k-means on the data falls below its expectation on uniform reference data over the bounding box of
 * the data. The chosen k is the smallest with gap(k) >= gap(k + 1) - se(k + 1). Any clusterer can be scored through
 * `options.cluster` (hierarchical, spectral, a mixture): the dispersion is then the pooled within-cluster sum of squares of
 * the labels it returns.
 *
 * @param x - Points `[n, d]`.
 * @param ks - The numbers of clusters to try, ascending.
 * @param key - Randomness for the reference data and the starts.
 * @param options - Reference datasets (default 10), starts per fit (default 3, k-means only), `cluster`, a
 *   {@link Clusterer} or a {@link NestedClusterer} (default k-means), and a `tracer`, `policy` and `parent` to
 *   record one step per k.
 * @returns The dispersions, gaps and the chosen k.
 * @index function Gap statistic for choosing the number of clusters.
 * @example
 * ```ts
 * import { gapStatistic } from 'omai-engine/cluster'
 * import { generate } from 'omai-engine/data'
 * import { blobs } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * const { data } = generate(blobs, { key: key(3), knobs: { n: 90, centers: 3, clusterStd: 0.5 } })
 * gapStatistic(data.x, [1, 2, 3, 4, 5], key(0), { references: 8 }).best // => 3
 * ```
 */
export function gapStatistic(
  x: TensorLike,
  ks: TensorLike,
  key: Key,
  options: {
    readonly references?: number
    readonly nInit?: number
    readonly cluster?: Clusterer | NestedClusterer
  } & TraceTarget = {},
): GapStatistic {
  const ksFlat = toVector(ks, 'gapStatistic')
  return traceGrid(
    'gapStatistic',
    options,
    {
      k: { description: 'the number of clusters at this point' },
      gap: { description: 'expected minus observed log dispersion at this k', direction: 'higher' },
      se: { description: 'the simulation error of the gap', direction: 'lower' },
      logDispersion: { description: 'log within-cluster dispersion of the data at this k', direction: 'lower' },
    },
    () => computeGapStatistic(x, ksFlat, key, options),
    (r) => ({ k: r.ks, gap: r.gap, se: r.se, logDispersion: r.logDispersion }),
  )
}

/** The statistic itself, without the tape. */
function computeGapStatistic(
  x: TensorLike,
  ks: readonly number[],
  key: Key,
  options: {
    readonly references?: number
    readonly nInit?: number
    readonly cluster?: Clusterer | NestedClusterer
  },
): GapStatistic {
  const m = matrixView(x, 'gapStatistic', { minSamples: 2 })
  const b = options.references ?? 10
  const nInit = options.nInit ?? 3
  if (ks.length === 0 || ks.some((k) => !(Number.isInteger(k) && k >= 1 && k <= m.n)))
    throw new OmaiError('value', `gapStatistic: every k must be an integer in 1..${m.n}`)
  const lows = Array.from({ length: m.d }, (_, q) =>
    minOf(Array.from({ length: m.n }, (_, i) => m.data[i * m.d + q] ?? 0)),
  )
  const highs = Array.from({ length: m.d }, (_, q) =>
    maxOf(Array.from({ length: m.n }, (_, i) => m.data[i * m.d + q] ?? 0)),
  )
  const logOf = (w: number): number => Math.log(Math.max(w, Number.MIN_VALUE))
  const { cluster } = options
  const rows = toRows(m.data, m.n, m.d)
  const refs = Array.from({ length: b }, (_, r) => {
    const u = uniform(foldIn(key, 1000 + r), [m.n, m.d]).data
    return toRows(u, m.n, m.d).map((row) => row.map((v, q) => (lows[q] ?? 0) + v * ((highs[q] ?? 0) - (lows[q] ?? 0))))
  })
  // The log dispersion of one set of rows at every k: a nested clustering is built once, the others once for each k.
  const logsOf = (data: number[][], setKey: Key, keyAt: (i: number) => Key): number[] => {
    if (cluster !== undefined && typeof cluster !== 'function') {
      const at = cluster.fit(data, setKey)
      return ks.map((k) => logOf(pooledDispersion(data, at(k))))
    }
    return ks.map((k, i) =>
      logOf(
        cluster === undefined
          ? bestKMeans(data, k, keyAt(i), nInit).inertia
          : pooledDispersion(data, cluster(data, k, keyAt(i))),
      ),
    )
  }
  const logDispersion = logsOf(rows, foldIn(key, 3000), (i) => foldIn(key, i))
  const bySet = refs.map((ref, r) => logsOf(ref, foldIn(key, 3001 + r), (i) => foldIn(key, 2000 + i * b + r)))
  const refLogs = ks.map((_, i) => bySet.map((logs) => logs[i] ?? 0))
  const expectedLogDispersion = refLogs.map((v) => v.reduce((a, c) => a + c, 0) / b)
  const gap = expectedLogDispersion.map((e, i) => e - (logDispersion[i] ?? 0))
  const se = refLogs.map((v, i) => {
    const mean = expectedLogDispersion[i] ?? 0
    return Math.sqrt(v.reduce((a, c) => a + (c - mean) ** 2, 0) / b) * Math.sqrt(1 + 1 / b)
  })
  let best = ks[ks.length - 1] as number
  for (let i = 0; i < ks.length - 1; i++)
    if ((gap[i] ?? 0) >= (gap[i + 1] ?? 0) - (se[i + 1] ?? 0)) {
      best = ks[i] as number
      break
    }
  return { ks, logDispersion, expectedLogDispersion, gap, se, best }
}

/** The result of {@link stabilityIndex}. */
export interface StabilityIndex {
  readonly ks: readonly number[]
  /** The mean adjusted Rand index between clusterings of pairs of subsamples, on the rows both contain, per k. */
  readonly stability: number[]
  /** The adjusted Rand index of every pair of subsamples, per k. */
  readonly scores: number[][]
  /** The k with the highest stability (the smallest on ties). */
  readonly best: number
}

/**
 * The stability index (Ben-Hur, Elisseeff and Guyon 2002): cluster pairs of random subsamples of the rows with
 * k-means and compare the two labellings on the rows both contain by the adjusted Rand index. A k that finds real
 * structure gives clusterings that agree; a k that splits a cluster arbitrarily does not.
 *
 * @param x - Points `[n, d]`.
 * @param ks - The numbers of clusters to try.
 * @param key - Randomness for the subsamples and starts.
 * @param options - Pairs of subsamples (default 10), the fraction of rows in each (default 0.8), starts per fit (default 2,
 *   k-means only), `cluster`, a {@link Clusterer} to score instead of k-means, and a `tracer`, `policy` and
 *   `parent` to record one step per k.
 * @returns The stability per k and the best k.
 * @example
 * ```ts
 * import { stabilityIndex } from 'omai-engine/cluster'
 * import { key } from 'omai-engine/random'
 * const x = Array.from({ length: 30 }, (_, i) => [(i % 3) * 20 + (i % 5) * 0.1, Math.floor(i / 3) * 0.05])
 * stabilityIndex(x, [3, 5], key(0), { pairs: 4 }).best // => 3
 * ```
 */
export function stabilityIndex(
  x: TensorLike,
  ks: TensorLike,
  key: Key,
  options: {
    readonly pairs?: number
    readonly fraction?: number
    readonly nInit?: number
    readonly cluster?: Clusterer
  } & TraceTarget = {},
): StabilityIndex {
  const ksFlat = toVector(ks, 'stabilityIndex')
  return traceGrid(
    'stabilityIndex',
    options,
    {
      k: { description: 'the number of clusters at this point' },
      stability: { description: 'mean adjusted Rand index over pairs of subsamples', direction: 'higher' },
    },
    () => computeStabilityIndex(x, ksFlat, key, options),
    (r) => ({ k: r.ks, stability: r.stability }),
  )
}

/** The index itself, without the tape. */
function computeStabilityIndex(
  x: TensorLike,
  ks: readonly number[],
  key: Key,
  options: {
    readonly pairs?: number
    readonly fraction?: number
    readonly nInit?: number
    readonly cluster?: Clusterer
  },
): StabilityIndex {
  const m = matrixView(x, 'stabilityIndex', { minSamples: 4 })
  const pairs = options.pairs ?? 10
  const size = Math.min(m.n, Math.max(2, Math.round((options.fraction ?? 0.8) * m.n)))
  const rows = toRows(m.data, m.n, m.d)
  const scores = ks.map((k, ki) =>
    Array.from({ length: pairs }, (_, p) => {
      const kp = foldIn(key, ki * pairs + p)
      const a = Array.from(subsample(foldIn(kp, 0), m.n, size).data)
      const b = Array.from(subsample(foldIn(kp, 1), m.n, size).data)
      const rowsA = a.map((i) => rows[i] as number[])
      const rowsB = b.map((i) => rows[i] as number[])
      const labelsOf = (subset: number[][], kk: Key): readonly number[] =>
        options.cluster === undefined
          ? bestKMeans(subset, k, kk, options.nInit ?? 2).labels
          : options.cluster(subset, k, kk)
      const la = labelsOf(rowsA, foldIn(kp, 2))
      const lb = labelsOf(rowsB, foldIn(kp, 3))
      const posA = new Map(a.map((i, r) => [i, r]))
      const shared = b.flatMap((i, r) =>
        posA.has(i) ? [[la[posA.get(i) as number] as number, lb[r] as number] as const] : [],
      )
      if (shared.length < 2) return 1
      return adjustedRandScore(
        shared.map((s) => s[0]),
        shared.map((s) => s[1]),
      ).estimate.value
    }),
  )
  const stability = scores.map((s) => s.reduce((a, c) => a + c, 0) / Math.max(s.length, 1))
  let best = ks[0] as number
  let top = Number.NEGATIVE_INFINITY
  for (const [i, k] of ks.entries())
    if ((stability[i] ?? 0) > top + 1e-12) {
      top = stability[i] ?? 0
      best = k
    }
  return { ks, stability, scores, best }
}
