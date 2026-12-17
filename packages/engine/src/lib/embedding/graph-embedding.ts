/**
 * Node embeddings from graph structure: the closed-form matrix that DeepWalk's skip-gram with negative sampling
 * factorises (NetMF's window-averaged walk matrix, Qiu et al. 2018) and the embedding read off its truncated logarithm
 * by a rank-d SVD (exactly, or from the top eigenpairs of the normalised adjacency for a large window), and the
 * sampled counterpart: node2vec's biased walks fed to the library's skip-gram trainer with node ids as tokens, with the
 * window co-occurrence counts of the walks for comparing the two.
 */

import { OmaiError } from '../base/index.ts'
import { adjacencyMatrix, type Graph, type GraphOrMatrix, isGraph, node2vecWalks } from '../graph/index.ts'
import { eigh, svd } from '../numerics/linalg/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import {
  add,
  arange,
  bincount,
  concat,
  div,
  expandDims,
  fromStorage,
  greater,
  log,
  matmul,
  maximum,
  mul,
  promoteFloat,
  reshape,
  sliceAxis,
  sqrt,
  stack,
  sum,
  take,
  toFlat,
  transpose,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import { type Algorithm, runAlgorithm, type TraceTarget, traceTarget } from '../trace/index.ts'
import { word2vecTraining } from './word2vec.ts'

/** Options of {@link walkMatrix}. */
export interface WalkMatrixOptions {
  /** The window T, the number of steps averaged (at least 1). */
  readonly window: number
  /** The number of negative samples b (default 1). */
  readonly negatives?: number
  /** Use edge weights when a graph is given (default true). */
  readonly weighted?: boolean
}

function dense(g: GraphOrMatrix, weighted: boolean): Value {
  return isGraph(g) ? adjacencyMatrix(g, { weighted }) : (promoteFloat(g)[0] as Value)
}

function checkWindow(who: string, window: number, negatives: number): void {
  if (!(Number.isInteger(window) && window >= 1))
    throw new OmaiError('value', `${who}: window must be an integer of at least 1`)
  if (!(negatives > 0)) throw new OmaiError('value', `${who}: negatives must be positive`)
}

/** 1 / d where d > 0 and 0 where a node has no edges, so isolated nodes contribute nothing. */
function inverseDegree(d: Value): Value {
  const positive = greater(d, 0)
  return where(positive, div(1, where(positive, d, 1)), 0)
}

/**
 * NetMF's window-averaged walk matrix (Qiu et al. 2018), `vol(G) / (b T) (P + P^2 + ... + P^T) D^-1` with `P = D^-1 A`
 * the random-walk transition matrix, `D` the degrees, `vol(G)` their sum, `T` the window and `b` the number of negative
 * samples. DeepWalk's skip-gram with negative sampling implicitly factorises the entrywise logarithm of this matrix, and
 * its entries are the exponentials of the shifted pointwise mutual information of the walks' co-occurrences. Rows and
 * columns of isolated nodes are zero.
 *
 * @param g - A graph or its adjacency matrix `[n, n]` (symmetric for the usual reading).
 * @param options - The window, the number of negatives and whether edge weights count.
 * @returns The matrix `[n, n]`, symmetric for an undirected graph, differentiable in an adjacency matrix.
 * @throws OmaiError with code `value` for a window below 1 or non-positive negatives.
 * @concept node-embeddings
 * @index function NetMF closed-form walk matrix that DeepWalk factorises.
 * @example
 * ```ts
 * import { walkMatrix } from 'omai-engine/embedding'
 * import { completeGraph } from 'omai-engine/graph'
 * import { toArray } from 'omai-engine/tensor'
 * // On a triangle with one step and one negative: vol = 6, P = A / 2 and D^-1 = 1 / 2, so M = 6 A / 4.
 * toArray(walkMatrix(completeGraph(3), { window: 1 })) // => [[0, 1.5, 1.5], [1.5, 0, 1.5], [1.5, 1.5, 0]]
 * ```
 */
export function walkMatrix(g: GraphOrMatrix, options: WalkMatrixOptions): Value {
  const b = options.negatives ?? 1
  checkWindow('walkMatrix', options.window, b)
  const a = dense(g, options.weighted ?? true)
  const d = sum(a, -1)
  const inv = inverseDegree(d)
  const p = mul(a, expandDims(inv, -1))
  let power = p
  let total = p
  for (let r = 2; r <= options.window; r++) {
    power = matmul(power, p)
    total = add(total, power)
  }
  const scale = mul(sum(d), 1 / (b * options.window))
  return mul(mul(total, expandDims(inv, -2)), scale)
}

/** Options of {@link netmf}. */
export interface NetmfOptions extends WalkMatrixOptions {
  /** The embedding dimension d (at most the number of nodes). */
  readonly dimension: number
  /**
   * Build the matrix from this many of the top eigenpairs of `D^-1/2 A D^-1/2` (NetMF's large-window variant, which
   * never forms a power of P) instead of exactly. With all n eigenpairs it equals {@link walkMatrix}.
   */
  readonly eigenpairs?: number
}

/** The embedding of {@link netmf}. */
export interface NetmfEmbedding {
  /** The node vectors `U_d Sigma_d^(1/2)`, `[n, d]`. */
  readonly embedding: Value
  /** All singular values of the truncated-logarithm matrix, in decreasing order, `[n]`. */
  readonly singularValues: Value
}

/** The walk matrix from the top h eigenpairs of the normalised adjacency: vol / b D^-1/2 U f(Lambda) U^T D^-1/2. */
function walkMatrixFromEigenpairs(a: Value, window: number, b: number, h: number): Value {
  const n = (a.shape[0] as number) ?? 0
  if (!(Number.isInteger(h) && h >= 1 && h <= n)) throw new OmaiError('value', 'netmf: eigenpairs must be in [1, n]')
  const d = sum(a, -1)
  const half = sqrt(inverseDegree(d))
  const s = mul(mul(a, expandDims(half, -1)), expandDims(half, -2))
  const { eigenvalues, eigenvectors } = eigh(s, { symmetrise: true })
  const lambda = sliceAxis(eigenvalues, 0, n - h, n)
  const u = sliceAxis(eigenvectors, 1, n - h, n)
  let power: Value = lambda
  let f: Value = lambda
  for (let r = 2; r <= window; r++) {
    power = mul(power, lambda)
    f = add(f, power)
  }
  const filtered = matmul(mul(u, expandDims(mul(f, 1 / window), 0)), transpose(u))
  const scaled = mul(mul(filtered, expandDims(half, -1)), expandDims(half, -2))
  return mul(scaled, mul(sum(d), 1 / b))
}

/**
 * The NetMF embedding of a graph (Qiu et al. 2018), the closed form of DeepWalk: the truncated logarithm
 * `log max(M, 1)` of {@link walkMatrix}'s matrix, its rank-d singular value decomposition, and the vectors
 * `U_d Sigma_d^(1/2)`. For a large window the matrix can be built from the top `eigenpairs` of the normalised adjacency
 * instead of by matrix powers.
 *
 * @param g - A graph or its adjacency matrix.
 * @param options - Window, negatives, dimension and optionally the number of eigenpairs.
 * @returns The embedding `[n, d]` and all singular values.
 * @throws OmaiError with code `value` for a dimension outside [1, n], a window below 1 or bad eigenpairs.
 * @concept node-embeddings
 * @index function NetMF closed-form node embedding by SVD of the truncated log walk matrix.
 * @example
 * ```ts
 * import { netmf } from 'omai-engine/embedding'
 * import { cycleGraph } from 'omai-engine/graph'
 * netmf(cycleGraph(6), { window: 3, dimension: 2 }).embedding.shape // => [6, 2]
 * ```
 */
export function netmf(g: GraphOrMatrix, options: NetmfOptions): NetmfEmbedding {
  const b = options.negatives ?? 1
  checkWindow('netmf', options.window, b)
  const a = dense(g, options.weighted ?? true)
  const n = (a.shape[0] as number) ?? 0
  if (!(Number.isInteger(options.dimension) && options.dimension >= 1 && options.dimension <= n))
    throw new OmaiError('value', 'netmf: dimension must be an integer in [1, n]')
  const m =
    options.eigenpairs === undefined
      ? walkMatrix(a, { window: options.window, negatives: b })
      : walkMatrixFromEigenpairs(a, options.window, b, options.eigenpairs)
  const { u, s } = svd(log(maximum(m, 1)))
  const d = options.dimension
  return { embedding: mul(sliceAxis(u, 1, 0, d), sqrt(sliceAxis(s, 0, 0, d))), singularValues: s }
}

/** Pair counts of walks within a window. */
export interface WalkCooccurrence {
  /** How often node j is within the window of node i, both directions counted, `[n, n]` (symmetric). */
  readonly counts: Value
  /** The number of (node, context) pairs, |D|: the sum of the counts. */
  readonly total: number
}

/**
 * The (node, context) pairs that skip-gram sees in walks: every two positions at most `window` steps apart, counted in
 * both directions. Their normalisation `counts |D| / (#(w) #(c))` is the sampled counterpart of {@link walkMatrix}.
 *
 * @param walks - Walks as lists of node indices.
 * @param n - The number of nodes.
 * @param window - Positions on each side.
 * @returns The count matrix and the total number of pairs.
 * @throws OmaiError with code `value` for a window below 1 or a node outside [0, n).
 * @concept node-embeddings
 * @index function Window co-occurrence counts of random walks.
 * @example
 * ```ts
 * import { walkCooccurrence } from 'omai-engine/embedding'
 * import { toArray } from 'omai-engine/tensor'
 * const { counts, total } = walkCooccurrence([[0, 1, 2]], 3, 1)
 * [toArray(counts), total] // => [[[0, 1, 0], [1, 0, 1], [0, 1, 0]], 4]
 * ```
 */
export function walkCooccurrence(walks: readonly (readonly number[])[], n: number, window: number): WalkCooccurrence {
  if (!(Number.isInteger(window) && window >= 1))
    throw new OmaiError('value', 'walkCooccurrence: window must be an integer of at least 1')
  const pairs: number[] = []
  for (const w of walks)
    for (let i = 0; i < w.length; i++)
      for (let k = 1; k <= window && i + k < w.length; k++) {
        const a = w[i] as number
        const c = w[i + k] as number
        if (!(a >= 0 && a < n && c >= 0 && c < n)) throw new OmaiError('value', 'walkCooccurrence: node out of range')
        pairs.push(a * n + c)
      }
  if (pairs.length === 0) return { counts: zeros([n, n]), total: 0 }
  const ordered = reshape(
    promoteFloat(bincount(fromStorage(Int32Array.from(pairs), [pairs.length], 'int32'), n * n))[0] as Value,
    [n, n],
  )
  return { counts: add(ordered, transpose(ordered)), total: 2 * pairs.length }
}

/** Options of {@link node2vecEmbedding}. */
export interface Node2VecEmbeddingOptions extends TraceTarget {
  /** node2vec's return parameter (default 1; p = q = 1 is DeepWalk's uniform walk). */
  readonly p?: number
  /** node2vec's in-out parameter (default 1). */
  readonly q?: number
  /** Walks started from every node (default 10). */
  readonly walksPerNode?: number
  /** Steps per walk (default 40). */
  readonly length?: number
  /** Context positions on each side (default 5). */
  readonly window?: number
  /** The embedding dimension (default 16). */
  readonly dimension?: number
  /** Negative samples per pair (default 5). */
  readonly negatives?: number
  /** Passes over the walks (default 1). */
  readonly epochs?: number
  /** Choose steps by edge weight (default false). */
  readonly weighted?: boolean
}

/** The embedding of {@link node2vecEmbedding}. */
export interface Node2VecEmbedding {
  /** The node (input) vectors, one row per node in node order, `[n, d]`. */
  readonly vectors: Value
  /** The context (output) vectors, `[n, d]`; `vectors` times the transpose of these approximates the shifted PMI. */
  readonly contexts: Value
  /** The skip-gram loss at the end. */
  readonly loss: number
}

/** The rows of a table of vectors in the order of a vocabulary of node ids, in node order; unseen nodes get zeros. */
function inNodeOrder(rows: readonly Float64Array[], words: readonly string[], n: number, d: number): Value {
  const slot = new Map(words.map((w, i) => [Number(w), i]))
  const index = Int32Array.from(toFlat(arange(n)), (node) => slot.get(node) ?? rows.length)
  const table = concat([stack(rows.map((r) => fromStorage(Float64Array.from(r), [d], 'float64'))), zeros([1, d])], 0)
  return take(table, fromStorage(index, [n], 'int32'), 0)
}

/** The training of node2vec set up and not yet run: the walks drawn and the skip-gram solver over them. */
export interface Node2VecTraining {
  /** The skip-gram solver over the walks. */
  readonly algorithm: Algorithm<unknown>
  /** The key the solver's steps draw from. */
  readonly key: Key
  /** The step budget: the steps of every epoch. */
  readonly maxSteps: number
  /**
   * The embedding of a solver state.
   *
   * @param state - A state of the algorithm.
   * @returns The node and context vectors, rows in node order, and the loss there.
   */
  embedding(state: unknown): Node2VecEmbedding
}

// The pairs of a batch of word2vec's own SGD on the walks.
const WALK_BATCH = 256

/**
 * Set up node2vec or DeepWalk: draw the biased walks from every node and set the skip-gram trainer up over them
 * ({@link word2vecTraining}). {@link node2vecEmbedding} runs it to the end; a session or a loop can step it.
 *
 * @param g - The graph.
 * @param options - Walk, window, dimension, negatives and epochs.
 * @param key - The key for the walks, the start and the sampling.
 * @returns The training.
 * @throws OmaiError with code `value` for a non-positive p or q, or a dimension, window or walk count below 1.
 * @concept node-embeddings
 * @index function The node2vec training as an algorithm to run or step.
 * @example
 * ```ts
 * import { node2vecTraining } from 'omai-engine/embedding'
 * import { cycleGraph } from 'omai-engine/graph'
 * import { key } from 'omai-engine/random'
 * const t = node2vecTraining(cycleGraph(5), { dimension: 3, walksPerNode: 2, length: 6, window: 2 }, key(0))
 * t.embedding(t.algorithm.init(t.key)).vectors.shape // => [5, 3]
 * ```
 */
export function node2vecTraining(g: Graph, options: Node2VecEmbeddingOptions, key: Key): Node2VecTraining {
  const d = options.dimension ?? 16
  const window = options.window ?? 5
  const walksPerNode = options.walksPerNode ?? 10
  const epochs = options.epochs ?? 1
  if (!(Number.isInteger(d) && d >= 1)) throw new OmaiError('value', 'node2vecEmbedding: dimension must be at least 1')
  if (!(Number.isInteger(window) && window >= 1))
    throw new OmaiError('value', 'node2vecEmbedding: window must be at least 1')
  if (!(Number.isInteger(walksPerNode) && walksPerNode >= 1))
    throw new OmaiError('value', 'node2vecEmbedding: walksPerNode must be at least 1')
  const starts = Array.from(toFlat(arange(g.n)))
  const walks = node2vecWalks(g, starts, options.length ?? 40, foldIn(key, 0), {
    walksPerNode,
    weighted: options.weighted ?? false,
    p: options.p ?? 1,
    q: options.q ?? 1,
  })
  const training = word2vecTraining(
    walks.map((w) => w.map(String)),
    {
      dimension: d,
      window,
      negatives: options.negatives ?? 5,
      dynamicWindow: false,
      solver: { kind: 'word2vecSgd', epochs, batch: WALK_BATCH },
      maxSteps: 10_000_000,
    },
    foldIn(key, 1),
  )
  return {
    algorithm: training.algorithm,
    key: training.key,
    maxSteps: Math.min(training.maxSteps, epochs * Math.ceil(training.examples / WALK_BATCH)),
    embedding: (state) => {
      const model = training.model(state)
      return {
        vectors: inNodeOrder(model.vectors.rows, model.words, g.n, d),
        contexts: inNodeOrder(model.outputVectors, model.words, g.n, d),
        loss: model.loss,
      }
    },
  }
}

/**
 * DeepWalk and node2vec: biased second-order random walks from every node ({@link node2vecWalks}; p = q = 1 is
 * DeepWalk's uniform walk), then skip-gram with negative sampling on the walks read as sentences of node ids
 * ({@link trainWord2vec}, word2vec's own SGD with a fixed window).
 *
 * @param g - The graph.
 * @param options - Walk, window, dimension, negatives and epochs.
 * @param key - The key for the walks, the start and the sampling.
 * @returns The node and context vectors, rows in node order, and the final loss.
 * @throws OmaiError with code `value` for a non-positive p or q, or a dimension, window or walk count below 1.
 * @concept node-embeddings
 * @index function node2vec and DeepWalk node embeddings from biased walks and skip-gram.
 * @example
 * ```ts
 * import { node2vecEmbedding } from 'omai-engine/embedding'
 * import { cycleGraph } from 'omai-engine/graph'
 * import { key } from 'omai-engine/random'
 * node2vecEmbedding(cycleGraph(5), { dimension: 3, walksPerNode: 2, length: 6, window: 2 }, key(0)).vectors.shape // => [5, 3]
 * ```
 */
export function node2vecEmbedding(g: Graph, options: Node2VecEmbeddingOptions, key: Key): Node2VecEmbedding {
  const training = node2vecTraining(g, options, key)
  const { state } = runAlgorithm(training.algorithm, {
    ...traceTarget(options),
    key: training.key,
    maxSteps: training.maxSteps,
  })
  return training.embedding(state)
}
