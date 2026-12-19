/**
 * Cluster-wise stability (Hennig 2007): how well each cluster of a clustering is recovered when the data are resampled. The
 * data are clustered once, then repeatedly clustered again on a bootstrap sample or a random subsample, and for every
 * original cluster the best-matching new cluster is found by the Jaccard index. A cluster with a mean Jaccard value above
 * 0.75 is stable, one below about 0.6 is hardly more than a pattern, and a replicate in which the best Jaccard value is at
 * most one half counts as the cluster dissolving. Any clustering method can be tested, with the number of clusters closed
 * over.
 */

import { OmaiError, toRows } from '../base/index.ts'
import { matrixView } from '../estimator/index.ts'
import { bootstrapIndices, foldIn, type Key, subsample } from '../random/index.ts'
import type { TensorLike } from '../tensor/index.ts'
import { type TraceTarget, traceGrid } from '../trace/index.ts'

/** A clustering of rows for {@link clusterwiseStability}: the labels of the rows (a negative label is noise), given a key. */
export type RowClusterer = (x: number[][], key: Key) => readonly number[]

/** Options of {@link clusterwiseStability}. */
export interface ClusterwiseStabilityOptions extends TraceTarget {
  /** The number of resampled clusterings (default 50). */
  readonly reps?: number
  /** Resample with replacement, as many rows as there are (`'bootstrap'`, default), or without, `fraction` of them. */
  readonly scheme?: 'bootstrap' | 'subsample'
  /** The share of the rows in a subsample (default 0.8). */
  readonly fraction?: number
  /** The randomness of the resampling and of the clusterer. */
  readonly key: Key
}

/** The result of {@link clusterwiseStability}. */
export interface ClusterwiseStability {
  /** The labels of the clustering of the full data. */
  readonly labels: number[]
  /** The original clusters (the non-negative labels), ascending. */
  readonly clusters: number[]
  /** The size of each original cluster. */
  readonly size: number[]
  /** The mean over the replicates of the best Jaccard index of each original cluster. */
  readonly jaccard: number[]
  /** The number of replicates in which the best Jaccard index of each cluster is at most 0.5: the cluster dissolved. */
  readonly dissolved: number[]
  /** The number of replicates in which it is at least 0.75: the cluster was recovered. */
  readonly recovered: number[]
  /** The number of replicates in which the cluster had a member in the resample (the others are not counted). */
  readonly used: number[]
}

/**
 * The stability of every cluster of a clustering under resampling (Hennig 2007, `fpc::clusterboot`). With the original
 * cluster C restricted to the rows in the resample and D a cluster of the resample, as sets of original rows, the
 * similarity is |C intersect D| / |C union D|; the cluster's score in a replicate is the best over D.
 *
 * @param x - Points `[n, d]`.
 * @param cluster - The clustering method, `(rows, key) => labels`, with its number of clusters fixed inside.
 * @param options - `reps`, `scheme`, `fraction`, `key`, and a `tracer`, `policy` and `parent` to record one step per
 *   cluster.
 * @returns The original labels and, per original cluster, its size, mean Jaccard index and how often it dissolved.
 * @throws OmaiError with code `value` for fewer than four points, no replicates or a fraction outside (0, 1].
 * @index function Cluster-wise Jaccard stability of a clustering under bootstrap or subsampling.
 * @example
 * ```ts
 * import { clusterwiseStability } from 'omai-engine/cluster'
 * import { key } from 'omai-engine/random'
 * const x = [[0], [0.1], [0.2], [10], [10.1], [10.2]]
 * const split = (rows: number[][]) => rows.map((r) => ((r[0] ?? 0) > 5 ? 1 : 0))
 * clusterwiseStability(x, split, { key: key(0), reps: 5 }).jaccard // => [1, 1]
 * ```
 */
export function clusterwiseStability(
  x: TensorLike,
  cluster: RowClusterer,
  options: ClusterwiseStabilityOptions,
): ClusterwiseStability {
  return traceGrid(
    'clusterwiseStability',
    options,
    {
      cluster: { description: 'the original cluster at this point' },
      jaccard: { description: 'mean best Jaccard index of the cluster over the replicates', direction: 'higher' },
      dissolved: { description: 'replicates in which the cluster dissolved', direction: 'lower' },
      recovered: { description: 'replicates in which the cluster was recovered', direction: 'higher' },
      size: { description: 'rows in the cluster' },
    },
    () => resampleClusters(x, cluster, options),
    (r) => ({ cluster: r.clusters, jaccard: r.jaccard, dissolved: r.dissolved, recovered: r.recovered, size: r.size }),
  )
}

/** The resampling itself, without the tape. */
function resampleClusters(
  x: TensorLike,
  cluster: RowClusterer,
  options: ClusterwiseStabilityOptions,
): ClusterwiseStability {
  const m = matrixView(x, 'clusterwiseStability', { minSamples: 4 })
  const reps = options.reps ?? 50
  const fraction = options.fraction ?? 0.8
  if (!(Number.isInteger(reps) && reps >= 1))
    throw new OmaiError('value', 'clusterwiseStability: reps must be a positive integer')
  if (!(fraction > 0 && fraction <= 1)) throw new OmaiError('value', 'clusterwiseStability: fraction must be in (0, 1]')
  const rows = toRows(m.data, m.n, m.d)
  const labels = Array.from(cluster(rows, foldIn(options.key, 0)))
  if (labels.length !== m.n)
    throw new OmaiError('shape', 'clusterwiseStability: the clusterer must return one label per row')
  const clusters = [...new Set(labels.filter((l) => l >= 0))].sort((a, b) => a - b)
  const members = clusters.map((c) => labels.flatMap((l, i) => (l === c ? [i] : [])))
  const jaccard = clusters.map(() => 0)
  const dissolved = clusters.map(() => 0)
  const recovered = clusters.map(() => 0)
  const used = clusters.map(() => 0)
  for (let r = 0; r < reps; r++) {
    const kr = foldIn(options.key, 1 + r)
    const drawn =
      options.scheme === 'subsample'
        ? Array.from(subsample(foldIn(kr, 0), m.n, Math.max(2, Math.round(fraction * m.n))).data)
        : Array.from(bootstrapIndices(foldIn(kr, 0), m.n).data)
    const fresh = cluster(
      drawn.map((i) => rows[i] as number[]),
      foldIn(kr, 1),
    )
    // The new cluster of an original row is that of its first appearance in the resample.
    const groups = new Map<number, Set<number>>()
    const seen = new Set<number>()
    for (const [position, i] of drawn.entries()) {
      if (seen.has(i)) continue
      seen.add(i)
      const label = fresh[position] ?? -1
      if (label < 0) continue
      if (!groups.has(label)) groups.set(label, new Set())
      groups.get(label)?.add(i)
    }
    for (const [c, ids] of members.entries()) {
      const inside = ids.filter((i) => seen.has(i))
      if (inside.length === 0) continue
      let best = 0
      for (const group of groups.values()) {
        let both = 0
        for (const i of inside) if (group.has(i)) both++
        best = Math.max(best, both / (inside.length + group.size - both))
      }
      used[c] = (used[c] ?? 0) + 1
      jaccard[c] = (jaccard[c] ?? 0) + best
      if (best <= 0.5) dissolved[c] = (dissolved[c] ?? 0) + 1
      if (best >= 0.75) recovered[c] = (recovered[c] ?? 0) + 1
    }
  }
  return {
    labels,
    clusters,
    size: members.map((ids) => ids.length),
    jaccard: jaccard.map((v, c) => (used[c] ? v / (used[c] ?? 1) : Number.NaN)),
    dissolved,
    recovered,
    used,
  }
}
