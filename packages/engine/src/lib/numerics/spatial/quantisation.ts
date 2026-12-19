/**
 * Vector quantisation for compact storage and fast approximate search: k-means codebooks with k-means++ seeding,
 * product quantisation (Jegou, Douze and Schmid), which stores each vector as a few small codes, inverted-file (IVF)
 * indexes as in faiss, which search only the lists nearest the query, and residual quantisation, whose codebooks each
 * quantise what the last left over.
 */

import { heap, OmaiError } from '../../base/index.ts'
import { foldIn, type Key, uniform } from '../../random/index.ts'
import {
  add,
  argmin,
  argsort,
  asTensor,
  concreteOrThrow,
  equal,
  fromStorage,
  item,
  nonzero,
  promoteFloat,
  reshape,
  slice,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toArray,
  toFlat,
  zeros,
} from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  traceGrid,
} from '../../trace/index.ts'
import { endOf } from '../_trace.ts'

const squared = (a: ArrayLike<number>, ia: number, b: ArrayLike<number>, ib: number, d: number): number => {
  let s = 0
  for (let k = 0; k < d; k++) s += ((a[ia + k] ?? 0) - (b[ib + k] ?? 0)) ** 2
  return s
}

/** A trained codebook. */
export interface Codebook {
  /** Centroids `[k, d]`. */
  readonly centroids: Tensor
  /** The nearest centroid of each training point. */
  readonly assignments: Int32Array
  /** Sum of squared distances to the assigned centroids. */
  readonly inertia: number
  /** Inertia after each Lloyd iteration. */
  readonly history: readonly number[]
  readonly iterations: number
}

/**
 * A vector-quantisation codebook by k-means: k-means++ seeding (Arthur and Vassilvitskii) or given initial centroids,
 * then Lloyd iterations until the relative change in inertia is below tol. The trainer shared by product
 * quantisation, IVF and the clustering methods.
 *
 * @param data - Points `[n, d]`.
 * @param k - Number of centroids.
 * @param options - Key (for k-means++), initial centroids, iteration cap (default 100) and tolerance (default 1e-6);
 * `tracer`, `policy` and `parent` record a step per Lloyd iteration.
 * @returns Centroids, assignments and the inertia history.
 * @concept vector-quantisation
 * @example
 * ```ts
 * import { kmeansCodebook } from 'omai-engine/numerics/spatial'
 * import { key } from 'omai-engine/random'
 * kmeansCodebook([[0], [0.1], [10], [10.1]], 2, { key: key(0) }).inertia < 0.011 // => true
 * ```
 */
export function kmeansCodebook(
  data: TensorLike,
  k: number,
  options: {
    readonly key?: Key
    readonly init?: TensorLike
    readonly maxIterations?: number
    readonly tol?: number
    /**
     * What a centroid that no point chose does: `'keep'` (the default) leaves it where it was; `'relocate'` moves it to
     * the point farthest from its centroid, as scikit-learn's KMeans does.
     */
    readonly empty?: 'keep' | 'relocate'
  } & TraceTarget = {},
): Codebook {
  // Lloyd's iteration stops when the inertia falls by no more than the tolerance.
  const settled = ([previous, last]: readonly number[]): boolean =>
    previous !== undefined &&
    last !== undefined &&
    previous - last <= (options.tol ?? 1e-6) * Math.max(previous, 1e-300)
  return traceGrid(
    'kmeans-codebook',
    options,
    {
      inertia: {
        description: 'sum of squared distances to the assigned centroids',
        direction: 'lower',
        quantity: 'objective',
      },
    },
    () => lloyd(data, k, options),
    (book) => ({ inertia: book.history }),
    (book) =>
      endOf(
        book.inertia,
        settled(book.history.slice(-2)),
        'the inertia fell by no more than the tolerance',
        'the iterations ran out',
      ),
  )
}

/** The seeding and the Lloyd iterations, without the tape. */
function lloyd(
  data: TensorLike,
  k: number,
  options: {
    readonly key?: Key
    readonly init?: TensorLike
    readonly maxIterations?: number
    readonly tol?: number
    readonly empty?: 'keep' | 'relocate'
  },
): Codebook {
  const t = concreteOrThrow(promoteFloat(data)[0] as Tensor, 'kmeansCodebook')
  // The storage itself, read and never written: a Lloyd step calls this once per step.
  const x = t.data
  const [n = 0, d = 0] = t.shape
  if (k < 1 || k > n) throw new OmaiError('value', `kmeansCodebook: k must be in [1, ${n}]`)
  const c = new Float64Array(k * d)
  if (options.init !== undefined) {
    const init = concreteOrThrow(promoteFloat(options.init)[0] as Tensor, 'kmeansCodebook init').data
    if (init.length !== k * d) throw new OmaiError('shape', 'kmeansCodebook: init must be [k, d]')
    c.set(init)
  } else {
    if (options.key === undefined) throw new OmaiError('value', 'kmeansCodebook: a key is needed for k-means++ seeding')
    const u = uniform(options.key, [k]).data
    const first = Math.min(n - 1, Math.floor((u[0] ?? 0) * n))
    c.set(x.slice(first * d, first * d + d), 0)
    const nearest = new Float64Array(n)
    for (let i = 0; i < n; i++) nearest[i] = squared(x, i * d, c, 0, d)
    for (let j = 1; j < k; j++) {
      // Sample proportionally to the squared distance to the nearest chosen centroid.
      let total = 0
      for (const v of nearest) total += v
      let target = (u[j] ?? 0) * total
      let pick = n - 1
      for (let i = 0; i < n; i++) {
        target -= nearest[i] ?? 0
        if (target < 0) {
          pick = i
          break
        }
      }
      c.set(x.slice(pick * d, pick * d + d), j * d)
      for (let i = 0; i < n; i++) nearest[i] = Math.min(nearest[i] ?? 0, squared(x, i * d, c, j * d, d))
    }
  }
  const assignments = new Int32Array(n)
  // Each point's squared distance to the centroid it chose, for relocating empty clusters.
  const reach = new Float64Array(n)
  const history: number[] = []
  let iterations = 0
  for (let it = 0; it < (options.maxIterations ?? 100); it++) {
    iterations++
    let inertia = 0
    for (let i = 0; i < n; i++) {
      let best = 0
      let bestD = Number.POSITIVE_INFINITY
      for (let j = 0; j < k; j++) {
        const dd = squared(x, i * d, c, j * d, d)
        if (dd < bestD) {
          bestD = dd
          best = j
        }
      }
      assignments[i] = best
      reach[i] = bestD
      inertia += bestD
    }
    history.push(inertia)
    const sums = new Float64Array(k * d)
    const counts = new Int32Array(k)
    for (let i = 0; i < n; i++) {
      const j = assignments[i] ?? 0
      counts[j] = (counts[j] ?? 0) + 1
      for (let q = 0; q < d; q++) sums[j * d + q] = (sums[j * d + q] ?? 0) + (x[i * d + q] ?? 0)
    }
    if (options.empty === 'relocate') relocateEmpty(x, d, assignments, reach, sums, counts)
    for (let j = 0; j < k; j++) {
      // Empty clusters keep their centroid (unless relocated above).
      if ((counts[j] ?? 0) > 0) for (let q = 0; q < d; q++) c[j * d + q] = (sums[j * d + q] ?? 0) / (counts[j] ?? 1)
    }
    const prev = history[history.length - 2]
    if (prev !== undefined && prev - inertia <= (options.tol ?? 1e-6) * Math.max(prev, 1e-300)) break
  }
  // Final assignment against the final centroids.
  let inertia = 0
  for (let i = 0; i < n; i++) {
    // The nearest centroid by argminOf's rule (the first NaN, else the first smallest), without a list per row.
    let j = 0
    let best = squared(x, i * d, c, 0, d)
    for (let q = 1; q < k && !Number.isNaN(best); q++) {
      const dd = squared(x, i * d, c, q * d, d)
      if (Number.isNaN(dd) || dd < best) {
        best = dd
        j = q
      }
    }
    assignments[i] = j
    inertia += best
  }
  return { centroids: fromStorage(c, [k, d], 'float64'), assignments, inertia, history, iterations }
}

/**
 * scikit-learn's `_relocate_empty_clusters_dense`: each empty cluster takes one of the points farthest from their
 * centroids (the farthest for the first empty cluster, and so on), which leaves the cluster it came from.
 */
function relocateEmpty(
  x: ArrayLike<number>,
  d: number,
  assignments: Int32Array,
  reach: Float64Array,
  sums: Float64Array,
  counts: Int32Array,
): void {
  const empty = toFlat(nonzero(equal(asTensor(counts, 'int32'), 0))[0] as Tensor)
  if (empty.length === 0) return
  const far = toFlat(argsort(asTensor(reach, 'float64'), -1, true) as Tensor)
  empty.forEach((j, e) => {
    const i = far[e] ?? 0
    const from = assignments[i] ?? 0
    counts[from] = (counts[from] ?? 0) - 1
    counts[j] = 1
    for (let q = 0; q < d; q++) {
      const v = x[i * d + q] ?? 0
      sums[from * d + q] = (sums[from * d + q] ?? 0) - v
      sums[j * d + q] = v
    }
  })
}

/** A product quantiser. */
export interface ProductQuantiser {
  readonly subspaces: number
  readonly centroidsPerSubspace: number
  /** One codebook `[k, d / m]` per subspace. */
  readonly codebooks: readonly Tensor[]
  /** Codes `[n, m]` (the nearest centroid in each subspace). */
  readonly encode: (points: TensorLike) => Int32Array
  /** Reconstructions `[n, d]` from codes. */
  readonly decode: (codes: Int32Array) => Tensor
  /** The asymmetric distance table `[m, k]`: squared distances from each subvector of q to each centroid. */
  readonly distanceTable: (q: ArrayLike<number>) => Float64Array
  /** Squared distances from q to encoded points by table lookups (asymmetric distance computation). */
  readonly asymmetricDistances: (q: ArrayLike<number>, codes: Int32Array) => Float64Array
  /** Squared distances between two encoded points from centroid-to-centroid tables (symmetric distance computation). */
  readonly symmetricDistance: (a: Int32Array, ia: number, b: Int32Array, ib: number) => number
}

/**
 * Product quantisation (Jegou, Douze and Schmid 2011): split vectors into m subvectors and quantise each with its own
 * k-centroid codebook, so a vector is stored in m small integers and distances to a query are sums of m table lookups.
 *
 * @param data - Training points `[n, d]` (d divisible by m).
 * @param options - Subspaces m (default 4), centroids per subspace k (default 256, capped at n), key, Lloyd iterations;
 * `tracer`, `policy` and `parent` record a step per subspace.
 * @returns The quantiser.
 * @concept product-quantisation
 * @example
 * ```ts
 * import { productQuantiser } from 'omai-engine/numerics/spatial'
 * import { key } from 'omai-engine/random'
 * const pq = productQuantiser([[0, 0], [0, 1], [1, 0], [1, 1]], { m: 2, k: 2, key: key(0) })
 * Array.from(pq.encode([[1, 0]])).length // => 2
 * ```
 */
export function productQuantiser(
  data: TensorLike,
  options: {
    readonly m?: number
    readonly k?: number
    readonly key: Key
    readonly maxIterations?: number
  } & TraceTarget,
): ProductQuantiser {
  const trained: Codebook[] = []
  return traceGrid(
    'product-quantiser',
    options,
    {
      inertia: {
        description: 'the inertia of the codebook of the subspace',
        direction: 'lower',
        quantity: 'objective',
      },
      iterations: { description: 'Lloyd iterations of the codebook of the subspace' },
    },
    () => quantiser(data, options, (book) => trained.push(book)),
    () => ({ inertia: trained.map((b) => b.inertia), iterations: trained.map((b) => b.iterations) }),
  )
}

/** The quantiser itself; `onCodebook` hears each subspace's. */
function quantiser(
  data: TensorLike,
  options: { readonly m?: number; readonly k?: number; readonly key: Key; readonly maxIterations?: number },
  onCodebook: (book: Codebook) => void,
): ProductQuantiser {
  const t = concreteOrThrow(promoteFloat(data)[0] as Tensor, 'productQuantiser')
  const x = toFlat(t)
  const [n = 0, d = 0] = t.shape
  const m = options.m ?? 4
  if (d % m !== 0) throw new OmaiError('value', `productQuantiser: dimension ${d} is not divisible by ${m}`)
  const ds = d / m
  const k = Math.min(options.k ?? 256, n)
  const codebooks = Array.from({ length: m }, (_, s) => {
    const sub = new Float64Array(n * ds)
    for (let i = 0; i < n; i++) for (let q = 0; q < ds; q++) sub[i * ds + q] = x[i * d + s * ds + q] ?? 0
    const book = kmeansCodebook(fromStorage(sub, [n, ds], 'float64'), k, {
      key: foldIn(options.key, s),
      ...(options.maxIterations === undefined ? {} : { maxIterations: options.maxIterations }),
    })
    onCodebook(book)
    return book.centroids
  })
  const books = codebooks.map((c) => Float64Array.from(c.data))
  const encode = (points: TensorLike): Int32Array => {
    const p = concreteOrThrow(promoteFloat(points)[0] as Tensor, 'encode')
    const pf = toFlat(p)
    const rows = p.shape[0] ?? 0
    const codes = new Int32Array(rows * m)
    for (let i = 0; i < rows; i++) {
      for (let s = 0; s < m; s++) {
        let best = 0
        let bestD = Number.POSITIVE_INFINITY
        for (let j = 0; j < k; j++) {
          const dd = squared(pf, i * d + s * ds, books[s] as Float64Array, j * ds, ds)
          if (dd < bestD) {
            bestD = dd
            best = j
          }
        }
        codes[i * m + s] = best
      }
    }
    return codes
  }
  const decode = (codes: Int32Array): Tensor => {
    const rows = codes.length / m
    const out = new Float64Array(rows * d)
    for (let i = 0; i < rows; i++) {
      for (let s = 0; s < m; s++) {
        const j = codes[i * m + s] ?? 0
        for (let q = 0; q < ds; q++) out[i * d + s * ds + q] = (books[s] as Float64Array)[j * ds + q] ?? 0
      }
    }
    return fromStorage(out, [rows, d], 'float64')
  }
  const distanceTable = (q: ArrayLike<number>): Float64Array => {
    const table = new Float64Array(m * k)
    for (let s = 0; s < m; s++)
      for (let j = 0; j < k; j++) table[s * k + j] = squared(q, s * ds, books[s] as Float64Array, j * ds, ds)
    return table
  }
  const centroidTables = books.map((b) => {
    const table = new Float64Array(k * k)
    for (let a = 0; a < k; a++) for (let c = 0; c < k; c++) table[a * k + c] = squared(b, a * ds, b, c * ds, ds)
    return table
  })
  return {
    subspaces: m,
    centroidsPerSubspace: k,
    codebooks,
    encode,
    decode,
    distanceTable,
    asymmetricDistances: (q, codes) => {
      const table = distanceTable(q)
      const rows = codes.length / m
      const out = new Float64Array(rows)
      for (let i = 0; i < rows; i++) {
        let s2 = 0
        for (let s = 0; s < m; s++) s2 += table[s * k + (codes[i * m + s] ?? 0)] ?? 0
        out[i] = s2
      }
      return out
    },
    symmetricDistance: (a, ia, b, ib) => {
      let s2 = 0
      for (let s = 0; s < m; s++)
        s2 += (centroidTables[s] as Float64Array)[(a[ia * m + s] ?? 0) * k + (b[ib * m + s] ?? 0)] ?? 0
      return s2
    },
  }
}

/** An inverted-file index. */
export interface IvfIndex {
  readonly lists: number
  /** Centroids of the coarse quantiser `[nlist, d]`. */
  readonly coarse: Tensor
  /** Point indices per list. */
  readonly invertedLists: readonly (readonly number[])[]
  /** The k nearest among the points of the nprobe nearest lists (exact, or by PQ on residuals when trained with pq). */
  readonly search: (
    q: ArrayLike<number>,
    k: number,
    options?: { readonly nprobe?: number },
  ) => {
    readonly indices: number[]
    readonly distances: number[]
    readonly stats: { readonly listsProbed: number; readonly candidates: number }
  }
}

/**
 * An inverted-file index (IVF, as faiss): a coarse k-means quantiser assigns every point to a list; a query visits only
 * the nprobe lists whose centroids are nearest. With pq, residuals to the coarse centroid are product-quantised and
 * candidates are ranked by asymmetric distances (IVF-PQ).
 *
 * @param data - Points `[n, d]`.
 * @param options - Number of lists (default round(sqrt(n))), key, and optional PQ settings for the residuals.
 * @returns The index.
 * @example
 * ```ts
 * import { ivfIndex } from 'omai-engine/numerics/spatial'
 * import { key } from 'omai-engine/random'
 * ivfIndex([[0, 0], [0, 1], [9, 9], [9, 8]], { lists: 2, key: key(0) }).search([9, 8.6], 1).indices // => [2]
 * ```
 */
export function ivfIndex(
  data: TensorLike,
  options: { readonly lists?: number; readonly key: Key; readonly pq?: { readonly m?: number; readonly k?: number } },
): IvfIndex {
  const t = concreteOrThrow(promoteFloat(data)[0] as Tensor, 'ivfIndex')
  const x = toFlat(t)
  const [n = 0, d = 0] = t.shape
  const nlist = options.lists ?? Math.max(1, Math.round(Math.sqrt(n)))
  const coarse = kmeansCodebook(t, nlist, { key: foldIn(options.key, 0) })
  const cf = Float64Array.from(coarse.centroids.data)
  const lists: number[][] = Array.from({ length: nlist }, () => [])
  for (const [i, j] of coarse.assignments.entries()) lists[j]?.push(i)
  let pq: ProductQuantiser | undefined
  let codes: Int32Array | undefined
  if (options.pq !== undefined) {
    const residuals = new Float64Array(n * d)
    for (let i = 0; i < n; i++) {
      const j = coarse.assignments[i] ?? 0
      for (let q = 0; q < d; q++) residuals[i * d + q] = (x[i * d + q] ?? 0) - (cf[j * d + q] ?? 0)
    }
    pq = productQuantiser(fromStorage(residuals, [n, d], 'float64'), {
      key: foldIn(options.key, 1),
      ...(options.pq.m === undefined ? {} : { m: options.pq.m }),
      ...(options.pq.k === undefined ? {} : { k: options.pq.k }),
    })
    codes = pq.encode(fromStorage(residuals, [n, d], 'float64'))
  }
  return {
    lists: nlist,
    coarse: coarse.centroids,
    invertedLists: lists,
    search: (q, k, searchOptions = {}) => {
      const nprobe = Math.min(nlist, searchOptions.nprobe ?? 1)
      const order = Array.from({ length: nlist }, (_, j) => [squared(q, 0, cf, j * d, d), j] as const).sort(
        (a, b) => a[0] - b[0],
      )
      const best = heap((a: readonly [number, number], b: readonly [number, number]) => b[0] - a[0])
      let candidates = 0
      for (const [, j] of order.slice(0, nprobe)) {
        const members = lists[j] ?? []
        candidates += members.length
        let distances: ArrayLike<number>
        if (pq !== undefined && codes !== undefined) {
          const residual = Array.from({ length: d }, (_, q2) => (q[q2] ?? 0) - (cf[j * d + q2] ?? 0))
          const listCodes = new Int32Array(members.length * pq.subspaces)
          for (const [r, i] of members.entries()) {
            listCodes.set(codes.subarray(i * pq.subspaces, (i + 1) * pq.subspaces), r * pq.subspaces)
          }
          distances = pq.asymmetricDistances(residual, listCodes)
        } else distances = members.map((i) => squared(q, 0, x, i * d, d))
        members.forEach((i, r) => {
          best.push([distances[r] ?? 0, i])
          if (best.size > k) best.pop()
        })
      }
      const top = best.toArray().sort((a, b) => a[0] - b[0] || a[1] - b[1])
      return {
        indices: top.map((p) => p[1]),
        distances: top.map((p) => Math.sqrt(p[0])),
        stats: { listsProbed: nprobe, candidates },
      }
    },
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Residual quantisation

/** The options of {@link residualQuantiser}. */
export interface ResidualQuantiserOptions {
  /** How many codebooks, each quantising what the ones before left over (default 4). */
  readonly levels?: number
  /** Codewords per level (default 16, capped at the number of points). */
  readonly codewords?: number
  /** Lloyd iterations per level (default 100). */
  readonly maxIterations?: number
}

/** The state of {@link residualQuantiserAlgorithm}. */
export interface ResidualQuantiserState {
  /** The levels trained so far. */
  readonly level: number
  /** The codewords of each trained level, `[k, d]`. */
  readonly codebooks: readonly Tensor[]
  /** The codes of the training points at each trained level, `[n]`. */
  readonly codes: readonly Tensor[]
  /** What is left of each point after the trained levels, `[n, d]`. */
  readonly residuals: Tensor
  /** The mean squared length of what is left, after each level. */
  readonly distortion: readonly number[]
  /** Lloyd iterations the last codebook took. */
  readonly iterations: number
}

/** What {@link residualQuantiserAlgorithm} records at every level. */
export interface ResidualQuantiserChannels {
  readonly distortion: RealSteps
  readonly iterations: CountSteps
  readonly level: CountSteps
  readonly drop: RealSteps
  readonly codebook: TensorSteps
  readonly codes: TensorSteps<'int32'>
  readonly residuals: TensorSteps
}

/** The channels of {@link residualQuantiserAlgorithm}, for `observedRun`. */
export const residualQuantiserChannels: ChannelTable<ResidualQuantiserChannels> = {
  distortion: stepChannels.real('the mean squared length of what is left after this level', 'lower'),
  iterations: stepChannels.integer("the Lloyd iterations of this level's codebook"),
  level: stepChannels.integer('the levels trained so far'),
  drop: stepChannels.real('how much this level lowered the distortion'),
  codebook: stepChannels.float64("this level's codewords", 'k', 'd'),
  codes: stepChannels.int32('the codeword each point took at this level', 'n'),
  residuals: stepChannels.float64('what is left of each point', 'n', 'd'),
}

/**
 * The training of a residual quantiser as a stepped {@link Algorithm}: one level per step, a k-means codebook fitted to
 * what the levels before left over, so the distortion falls level by level.
 *
 * @param data - Training points `[n, d]`.
 * @param options - Levels, codewords per level and Lloyd iterations.
 * @returns The algorithm.
 * @index algorithm Residual quantiser training, one codebook per step.
 * @example
 * ```ts
 * import { residualQuantiserAlgorithm } from 'omai-engine/numerics/spatial'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const run = runAlgorithm(residualQuantiserAlgorithm([[0], [1], [10], [11]], { levels: 2, codewords: 2 }), { maxSteps: 5 })
 * run.state.distortion // => [0.25, 0]
 * ```
 */
export function residualQuantiserAlgorithm(
  data: TensorLike,
  options: ResidualQuantiserOptions = {},
): Algorithm<ResidualQuantiserState, keyof ResidualQuantiserChannels> {
  const t = concreteOrThrow(promoteFloat(data)[0] as Tensor, 'residualQuantiser')
  const [n = 0, d = 0] = t.shape
  if (t.shape.length !== 2 || n === 0) throw new OmaiError('shape', 'residualQuantiser: data must be points [n, d]')
  const levels = options.levels ?? 4
  const k = Math.min(options.codewords ?? 16, n)
  if (!(Number.isInteger(levels) && levels >= 1))
    throw new OmaiError('value', 'residualQuantiser: levels must be a positive integer')
  if (!(Number.isInteger(k) && k >= 1))
    throw new OmaiError('value', 'residualQuantiser: codewords must be a positive integer')
  /** The distortion before any level: the mean squared length of a point. */
  const power = item(sum(square(t))) / n
  return {
    name: 'residual-quantiser',
    config: { n, d, levels, codewords: k },
    schema: channels({
      metrics: {
        distortion: {
          description: residualQuantiserChannels.distortion.description,
          direction: 'lower',
          quantity: 'objective',
        },
        iterations: { description: residualQuantiserChannels.iterations.description },
        level: { description: residualQuantiserChannels.level.description, quantity: 'progress' },
        drop: { description: residualQuantiserChannels.drop.description, quantity: 'change' },
      },
      tensors: {
        codebook: { role: 'param', description: residualQuantiserChannels.codebook.description, shape: ['k', 'd'] },
        codes: { role: 'state', description: residualQuantiserChannels.codes.description, shape: ['n'] },
        residuals: { role: 'state', description: residualQuantiserChannels.residuals.description, shape: ['n', 'd'] },
      },
    }),
    init: () => ({ level: 0, codebooks: [], codes: [], residuals: t, distortion: [], iterations: 0 }),
    step: (s, ctx) => {
      const book = kmeansCodebook(s.residuals, k, {
        key: foldIn(ctx.key, s.level),
        ...(options.maxIterations === undefined ? {} : { maxIterations: options.maxIterations }),
      })
      const codes = asTensor(book.assignments, 'int32') as Tensor
      const residuals = sub(s.residuals, take(book.centroids, codes, 0)) as Tensor
      return {
        level: s.level + 1,
        codebooks: [...s.codebooks, book.centroids],
        codes: [...s.codes, codes],
        residuals,
        distortion: [...s.distortion, item(sum(square(residuals))) / n],
        iterations: book.iterations,
      }
    },
    done: (s) => divergedIfNotFinite(s.distortion.at(-1) ?? 0) ?? (s.level >= levels ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'diverged' ? 'the points are not finite' : 'every level has its codebook'),
    observe: (s): ObservationOf<ResidualQuantiserChannels> =>
      s.level === 0
        ? {}
        : {
            metrics: {
              distortion: s.distortion[s.level - 1] as number,
              iterations: s.iterations,
              level: s.level,
              drop: (s.distortion[s.level - 2] ?? power) - (s.distortion[s.level - 1] as number),
            },
            tensors: {
              codebook: { role: 'param', value: s.codebooks[s.level - 1] as Tensor, shape: [k, d] },
              codes: { role: 'state', value: s.codes[s.level - 1] as Tensor, shape: [n] },
              residuals: { role: 'state', value: s.residuals, shape: [n, d] },
            },
          },
  }
}

/** A trained residual quantiser. */
export interface ResidualQuantiser {
  /** One codebook `[k, d]` per level. */
  readonly codebooks: readonly Tensor[]
  /** The codes of points `[n, levels]` (int32): the nearest codeword of what each level before has left. */
  readonly encode: (points: TensorLike) => Tensor
  /** The reconstructions `[n, d]` from codes `[n, levels]`, using the first `levels` of them (default all). */
  readonly decode: (codes: TensorLike, levels?: number) => Tensor
  /** The mean squared reconstruction error of the training points after each level. */
  readonly distortionByLevel: readonly number[]
}

/**
 * Residual quantisation (the codes of RQ-VAE and of semantic identifiers): a first codebook quantises the points, a second
 * what that leaves over, and so on, so a point is a short word whose first letters place it coarsely and whose later ones
 * refine it. `levels` codebooks of `k` words tell `k^levels` points apart.
 *
 * @param data - Training points `[n, d]`.
 * @param options - The key, the levels, the codewords per level and Lloyd iterations.
 * @returns The quantiser.
 * @index function A residual quantiser: codebooks that each refine the last.
 * @example
 * ```ts
 * import { residualQuantiser } from 'omai-engine/numerics/spatial'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [1], [10], [11]]
 * const rq = residualQuantiser(x, { levels: 2, codewords: 2, key: key(0) })
 * toFlat(rq.decode(rq.encode(x))) // => [0, 1, 10, 11]
 * ```
 */
export function residualQuantiser(
  data: TensorLike,
  options: ResidualQuantiserOptions & { readonly key: Key },
): ResidualQuantiser {
  const algorithm = residualQuantiserAlgorithm(data, options)
  const run = runAlgorithm(algorithm, { maxSteps: (options.levels ?? 4) + 1, key: options.key })
  const d = concreteOrThrow(promoteFloat(data)[0] as Tensor, 'residualQuantiser').shape[1] ?? 0
  const books = run.state.codebooks
  const levels = books.length
  const k = books[0]?.shape[0] ?? 0
  const encode = (points: TensorLike): Tensor => {
    const p = concreteOrThrow(promoteFloat(points)[0] as Tensor, 'encode')
    if (p.shape.length !== 2 || p.shape[1] !== d)
      throw new OmaiError('shape', `residualQuantiser: points must be [n, ${d}]`)
    const rows = p.shape[0] ?? 0
    let left = p
    const chosen: Tensor[] = []
    for (const book of books) {
      const gap = sub(reshape(left, [rows, 1, d]), reshape(book, [1, k, d]))
      const nearest = argmin(sum(square(gap), 2), 1) as Tensor
      chosen.push(nearest)
      left = sub(left, take(book, nearest, 0)) as Tensor
    }
    return stack(chosen, 1) as Tensor
  }
  const decode = (codes: TensorLike, upTo: number = levels): Tensor => {
    if (!(upTo >= 0 && upTo <= levels))
      throw new OmaiError('value', `residualQuantiser: levels must lie in [0, ${levels}]`)
    const c = asTensor(codes, 'int32') as Tensor
    if (c.shape.length !== 2 || c.shape[1] !== levels)
      throw new OmaiError('shape', `residualQuantiser: codes must be [n, ${levels}]`)
    const rows = c.shape[0] ?? 0
    let out = zeros([rows, d]) as Tensor
    for (let level = 0; level < upTo; level++) {
      const column = reshape(slice(c, [0, level], [rows, level + 1]), [rows])
      out = add(out, take(books[level] as Tensor, column, 0)) as Tensor
    }
    return out
  }
  return { codebooks: books, encode, decode, distortionByLevel: run.state.distortion }
}

/** A node of the prefix tree of codes: the items whose codes start alike. */
export interface CodePrefix {
  readonly prefix: readonly number[]
  readonly depth: number
  /** How many items share it. */
  readonly count: number
  /** How many items sort before it, so `[offset, offset + count)` is its span at its depth. */
  readonly offset: number
  /** The items, in increasing order. */
  readonly rows: readonly number[]
}

/**
 * The prefix tree of codes: for each depth from 1 to `levels`, the groups of items that share their first codes, in the
 * order of the codes. It is how a residual code is a hierarchy.
 *
 * @param codes - Codes `[n, levels]`, as {@link residualQuantiser} encodes.
 * @returns The groups, depth by depth.
 * @index function The hierarchy of items that share their first codes.
 * @example
 * ```ts
 * import { codePrefixTree } from 'omai-engine/numerics/spatial'
 * codePrefixTree([[0, 1], [0, 0], [1, 1]]).map((g) => [g.prefix.join(''), g.count])
 * // => [['0', 2], ['1', 1], ['00', 1], ['01', 1], ['11', 1]]
 * ```
 */
export function codePrefixTree(codes: TensorLike): CodePrefix[] {
  const c = asTensor(codes, 'int32') as Tensor
  const [rows = 0, levels = 0] = c.shape
  if (c.shape.length !== 2 || levels < 1) throw new OmaiError('shape', 'codePrefixTree: codes must be [n, levels]')
  const words = toArray(c) as number[][]
  const order = words
    .map((_, i) => i)
    .sort((a, b) => {
      const l = (words[a] as number[]).findIndex((v, j) => v !== words[b]?.[j])
      return l < 0 ? a - b : (words[a]?.[l] as number) - (words[b]?.[l] as number)
    })
  const out: CodePrefix[] = []
  for (let depth = 1; depth <= levels; depth++) {
    let from = 0
    for (let i = 1; i <= rows; i++) {
      const start = words[order[from] as number] as number[]
      const same = i < rows && start.slice(0, depth).every((v, l) => words[order[i] as number]?.[l] === v)
      if (same) continue
      out.push({
        prefix: start.slice(0, depth),
        depth,
        count: i - from,
        offset: from,
        rows: order.slice(from, i).sort((a, b) => a - b),
      })
      from = i
    }
  }
  return out
}
