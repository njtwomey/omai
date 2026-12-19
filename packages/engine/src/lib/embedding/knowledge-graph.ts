/**
 * Knowledge-graph embeddings: entities and relations as vectors with a scoring function for triples `(head, relation,
 * tail)`. Translational models (TransE, TransH with a hyperplane per relation, TransR with a projection per relation,
 * RotatE with the relation a rotation of each complex coordinate) and bilinear and tensor-factorisation models
 * (DistMult, ComplEx, RESCAL with a full matrix per relation, CP and SimplE with separate head and tail tables, Tucker
 * with a shared core), each trained on a margin loss, a logistic negative-sampling loss (optionally weighted by the
 * self-adversarial softmax of the negatives' scores) or the 1-N cross-entropy that scores every entity as a candidate,
 * with corrupted triples drawn once from a key or afresh at every step, uniformly split between head and tail or by
 * the per-relation Bernoulli rule, and an optional L2 or N3 penalty. The loss is a `SmoothProblem` over the flat entity,
 * relation and shared matrices, so the optimiser is a slot (the stochastic `gradient` mode by default); evaluation
 * ranks every entity as the head and the tail of each test triple in the filtered setting (other true triples removed
 * from the candidates) and reports MRR, mean rank and Hits@k.
 *
 * @index function Knowledge-graph embeddings: TransE, TransH, TransR, RotatE, DistMult, ComplEx, RESCAL, CP, SimplE, Tucker.
 */

import { OmaiError } from '../base/index.ts'
import { crossEntropy } from '../losses/index.ts'
import type { BatchObjective, SmoothProblem, VectorParams } from '../optim/index.ts'
import { categorical, foldIn, type Key, uniform } from '../random/index.ts'
import type { SpaceValue } from '../space/index.ts'
import {
  abs,
  add,
  arange,
  broadcastTo,
  concat,
  cos,
  div,
  einsum,
  expandDims,
  fromStorage,
  full,
  item,
  matmul,
  maximum,
  mul,
  neg,
  ones,
  reshape,
  sin,
  sliceAxis,
  softmax,
  softplus,
  sqrt,
  square,
  stopGradient,
  sub,
  sum,
  type TensorLike,
  take,
  toFlat,
  toVector,
  transpose,
  type Value,
} from '../tensor/index.ts'
import { type ModeTable, type RunOptions, runAlgorithm } from '../trace/index.ts'
import { solversWith } from './word2vec.ts'

/** The scoring function. */
export type KgModel =
  | 'transe'
  | 'transh'
  | 'transr'
  | 'rotate'
  | 'distmult'
  | 'complex'
  | 'rescal'
  | 'cp'
  | 'simple'
  | 'tucker'

/**
 * The loss: `margin` (hinge against corrupted triples), `negative-sampling` (logistic against shifted scores, optionally
 * self-adversarial) or `cross-entropy` (1-N scoring: softmax over every entity as the tail, and as the head, of each
 * positive triple).
 */
export type KgLoss = 'margin' | 'negative-sampling' | 'cross-entropy'

/** How the corrupted entity's side is chosen: half heads and half tails, or by Wang et al.'s per-relation Bernoulli rule. */
export type KgCorruption = 'uniform' | 'bernoulli'

/** Options of {@link kgProblem}. */
export interface KgOptions {
  /** The scoring function (default `distmult`). */
  readonly model?: KgModel
  /** The (complex) dimension (default 16): entities have this many coordinates, twice that in the complex models. */
  readonly dimension?: number
  /** The relation-space dimension of TransR and Tucker (default the entity dimension). */
  readonly relationDimension?: number
  /** `margin` (hinge on score differences, default), `negative-sampling` or `cross-entropy` (1-N scoring, no negatives drawn). */
  readonly loss?: KgLoss
  /** The margin (default 1; for negative sampling, the shift gamma). */
  readonly margin?: number
  /** Corrupted triples per positive (default 4), by default half with the head replaced and half the tail. */
  readonly negatives?: number
  /** TransE's, TransH's and TransR's distance norm, 1 or 2 (default 1). */
  readonly norm?: 1 | 2
  /** An L2 penalty on the embeddings used by each batch (default 0). */
  readonly l2?: number
  /** The N3 regulariser weight (Lacroix et al. 2018): the sum of cubed absolute values (moduli for complex rows) of the rows a batch uses (default 0). */
  readonly n3?: number
  /** Self-adversarial negative sampling (Sun et al. 2019): weight each negative's term by the softmax of its score at this temperature (default 0, uniform). Only for `negative-sampling`. */
  readonly adversarialTemperature?: number
  /** Which side a corrupted triple replaces: `uniform` (half heads, half tails, default) or `bernoulli` (by the relation's tails-per-head and heads-per-tail). */
  readonly corruption?: KgCorruption
  /** Draw new corrupted entities at every training step instead of once (default false). */
  readonly freshNegatives?: boolean
}

/** Triples as parallel index arrays. */
export interface Triples {
  readonly heads: ArrayLike<number>
  readonly relations: ArrayLike<number>
  readonly tails: ArrayLike<number>
}

/** A knowledge-graph embedding problem. */
export interface KgProblem extends SmoothProblem {
  readonly model: KgModel
  readonly entities: number
  readonly relations: number
  readonly dimension: number
  /** The relation-space dimension (TransR's and Tucker's; the entity dimension otherwise). */
  readonly relationDimension: number
  /** Coordinates per entity row and per relation row. */
  readonly entityWidth: number
  readonly relationWidth: number
  /** Coordinates of the parameters shared by all relations (Tucker's core), at the end of the flat vector. */
  readonly sharedWidth: number
  readonly options: Required<
    Pick<
      KgOptions,
      | 'model'
      | 'dimension'
      | 'loss'
      | 'margin'
      | 'negatives'
      | 'norm'
      | 'l2'
      | 'n3'
      | 'adversarialTemperature'
      | 'corruption'
      | 'freshNegatives'
    >
  >
}

interface Widths {
  readonly entity: number
  readonly relation: number
  readonly shared: number
}

const widths = (model: KgModel, d: number, k: number): Widths => {
  switch (model) {
    case 'complex':
      return { entity: 2 * d, relation: 2 * d, shared: 0 }
    case 'rotate':
      return { entity: 2 * d, relation: d, shared: 0 }
    case 'transh':
      return { entity: d, relation: 2 * d, shared: 0 }
    case 'transr':
      return { entity: d, relation: k + k * d, shared: 0 }
    case 'rescal':
      return { entity: d, relation: d * d, shared: 0 }
    case 'cp':
      return { entity: 2 * d, relation: d, shared: 0 }
    case 'simple':
      return { entity: 2 * d, relation: 2 * d, shared: 0 }
    case 'tucker':
      return { entity: d, relation: k, shared: d * k * d }
    default:
      return { entity: d, relation: d, shared: 0 }
  }
}

/**
 * The score of one triple (larger is more plausible) from the embedding rows, in plain numbers. The dimensions are read
 * from the row lengths: TransH's relation row is the translation then the hyperplane normal, TransR's is the
 * translation (k) then the k by d projection, RESCAL's is the d by d matrix, CP's and SimplE's entity rows are the head
 * table then the tail table (SimplE's relation row the relation then its inverse), and Tucker takes its core
 * (entity by relation by entity) as `shared`.
 *
 * @param model - The scoring function.
 * @param h - The head's row.
 * @param r - The relation's row.
 * @param t - The tail's row.
 * @param norm - The translational norm (default 1).
 * @param shared - The parameters shared by all relations (Tucker's core).
 * @returns The score.
 * @concept knowledge-graph-embedding
 * @example
 * ```ts
 * import { kgScore } from 'omai-engine/embedding'
 * kgScore('transe', [1, 0], [0, 1], [1, 1]) // => 0
 * // TransH projects head and tail onto the hyperplane with normal (0, 1) before translating.
 * Math.round(kgScore('transh', [1, 5], [0, 0, 0, 1], [1, -3]) * 1e6) // => 0
 * ```
 */
export function kgScore(
  model: KgModel,
  h: TensorLike,
  r: TensorLike,
  t: TensorLike,
  norm: 1 | 2 = 1,
  shared: TensorLike = [],
): number {
  const sharedFlat = toVector(shared, 'kgScore')
  const tFlat = toVector(t, 'kgScore')
  const rFlat = toVector(r, 'kgScore')
  const hFlat = toVector(h, 'kgScore')
  const at = (x: ArrayLike<number>, i: number): number => x[i] ?? 0
  const distance = (x: number[]): number => {
    let s = 0
    for (const v of x) s += norm === 1 ? Math.abs(v) : v * v
    return norm === 1 ? s : Math.sqrt(s + 1e-12)
  }
  if (model === 'transe') {
    const x: number[] = []
    for (let i = 0; i < hFlat.length; i++) x.push(at(hFlat, i) + at(rFlat, i) - at(tFlat, i))
    return -distance(x)
  }
  if (model === 'distmult') {
    let s = 0
    for (let i = 0; i < hFlat.length; i++) s += at(hFlat, i) * at(rFlat, i) * at(tFlat, i)
    return s
  }
  if (model === 'transh') {
    const d = hFlat.length
    let w2 = 1e-12
    for (let i = 0; i < d; i++) w2 += at(rFlat, d + i) ** 2
    const w = Math.sqrt(w2)
    let hw = 0
    let tw = 0
    for (let i = 0; i < d; i++) {
      hw += (at(hFlat, i) * at(rFlat, d + i)) / w
      tw += (at(tFlat, i) * at(rFlat, d + i)) / w
    }
    const x: number[] = []
    for (let i = 0; i < d; i++) {
      const wi = at(rFlat, d + i) / w
      x.push(at(hFlat, i) - hw * wi + at(rFlat, i) - (at(tFlat, i) - tw * wi))
    }
    return -distance(x)
  }
  if (model === 'transr') {
    const d = hFlat.length
    const k = rFlat.length / (d + 1)
    const x: number[] = []
    for (let a = 0; a < k; a++) {
      let m = at(rFlat, a)
      for (let b = 0; b < d; b++) m += at(rFlat, k + a * d + b) * (at(hFlat, b) - at(tFlat, b))
      x.push(m)
    }
    return -distance(x)
  }
  if (model === 'rescal') {
    const d = hFlat.length
    let s = 0
    for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) s += at(hFlat, i) * at(rFlat, i * d + j) * at(tFlat, j)
    return s
  }
  if (model === 'tucker') {
    const de = hFlat.length
    const dr = rFlat.length
    let s = 0
    for (let i = 0; i < de; i++)
      for (let j = 0; j < dr; j++)
        for (let k = 0; k < de; k++)
          s += at(sharedFlat, (i * dr + j) * de + k) * at(hFlat, i) * at(rFlat, j) * at(tFlat, k)
    return s
  }
  if (model === 'cp' || model === 'simple') {
    const d = hFlat.length / 2
    let forward = 0
    let backward = 0
    for (let i = 0; i < d; i++) {
      forward += at(hFlat, i) * at(rFlat, i) * at(tFlat, d + i)
      if (model === 'simple') backward += at(tFlat, i) * at(rFlat, d + i) * at(hFlat, d + i)
    }
    return model === 'cp' ? forward : (forward + backward) / 2
  }
  const d = hFlat.length / 2
  let s = 0
  for (let i = 0; i < d; i++) {
    const hr = at(hFlat, i)
    const hi = at(hFlat, d + i)
    const tr = at(tFlat, i)
    const ti = at(tFlat, d + i)
    if (model === 'complex') {
      const rr = at(rFlat, i)
      const ri = at(rFlat, d + i)
      s += hr * rr * tr + hi * rr * ti + hr * ri * ti - hi * ri * tr
    } else {
      const c = Math.cos(at(rFlat, i))
      const n = Math.sin(at(rFlat, i))
      s -= Math.hypot(hr * c - hi * n - tr, hr * n + hi * c - ti)
    }
  }
  return s
}

const part = (x: Value, a: number, d: number): Value => sliceAxis(x, -1, a * d, (a + 1) * d)

/** The distance of a translational model's residual, as a negative score. */
function negDistance(x: Value, norm: 1 | 2): Value {
  return norm === 1 ? neg(sum(abs(x), -1)) : neg(sqrt(add(sum(square(x), -1), 1e-12)))
}

/** The same score on batches of rows `[n, width]`, in differentiable tensor operations. */
function scoreTensor(
  model: KgModel,
  H: Value,
  R: Value,
  T: Value,
  d: number,
  k: number,
  norm: 1 | 2,
  core?: Value,
): Value {
  if (model === 'transe') return negDistance(sub(add(H, R), T), norm)
  if (model === 'distmult') return sum(mul(mul(H, R), T), -1)
  if (model === 'transh') {
    const w = part(R, 1, d)
    const normal = div(w, sqrt(add(sum(square(w), -1, true), 1e-12)))
    const project = (x: Value): Value => sub(x, mul(sum(mul(x, normal), -1, true), normal))
    return negDistance(add(sub(project(H), project(T)), part(R, 0, d)), norm)
  }
  if (model === 'transr') {
    const n = (H.shape[0] as number) ?? 0
    const m = reshape(sliceAxis(R, -1, k, k + k * d), [n, k, d])
    const delta = sub(H, T)
    const moved = sum(mul(m, expandDims(delta, 1)), -1)
    return negDistance(add(moved, sliceAxis(R, -1, 0, k)), norm)
  }
  if (model === 'rescal') {
    const n = (H.shape[0] as number) ?? 0
    const w = reshape(R, [n, d, d])
    const left = sum(mul(expandDims(H, -1), w), 1)
    return sum(mul(left, T), -1)
  }
  if (model === 'tucker') return einsum('ijk,ni,nj,nk->n', reshape(core as Value, [d, k, d]), H, R, T)
  if (model === 'cp') return sum(mul(mul(part(H, 0, d), R), part(T, 1, d)), -1)
  if (model === 'simple') {
    const forward = sum(mul(mul(part(H, 0, d), part(R, 0, d)), part(T, 1, d)), -1)
    const backward = sum(mul(mul(part(T, 0, d), part(R, 1, d)), part(H, 1, d)), -1)
    return mul(add(forward, backward), 0.5)
  }
  const [hr, hi, tr, ti] = [part(H, 0, d), part(H, 1, d), part(T, 0, d), part(T, 1, d)] as [Value, Value, Value, Value]
  if (model === 'complex') {
    const [rr, ri] = [part(R, 0, d), part(R, 1, d)] as [Value, Value]
    const terms = sub(add(add(mul(mul(hr, rr), tr), mul(mul(hi, rr), ti)), mul(mul(hr, ri), ti)), mul(mul(hi, ri), tr))
    return sum(terms, -1)
  }
  const c = cos(R)
  const n = sin(R)
  const re = sub(sub(mul(hr, c), mul(hi, n)), tr)
  const im = sub(add(mul(hr, n), mul(hi, c)), ti)
  return neg(sum(sqrt(add(add(square(re), square(im)), 1e-12)), -1))
}

/**
 * The probability that a corrupted triple of each relation replaces its head under Wang et al.'s Bernoulli rule
 * (TransH): `tph / (tph + hpt)` with `tph` the average number of tails per head and `hpt` the average number of heads
 * per tail, which is `distinct tails / (distinct heads + distinct tails)`. A relation that is one-to-many (one head, many
 * tails) replaces heads nearly always, because a random new tail would often be a true triple. A relation with no
 * training triple gets 1/2.
 *
 * @param train - The training triples.
 * @param relations - The number of relations.
 * @returns The probability of replacing the head, for each relation `[relations]`.
 * @concept knowledge-graph-embedding
 * @example
 * ```ts
 * import { headCorruptionProbability } from 'omai-engine/embedding'
 * import { toArray } from 'omai-engine/tensor'
 * // Relation 0 is one-to-many: one head, three tails. Relation 1 is unseen.
 * toArray(headCorruptionProbability({ heads: [0, 0, 0], relations: [0, 0, 0], tails: [1, 2, 3] }, 2)) // => [0.75, 0.5]
 * ```
 */
export function headCorruptionProbability(train: Triples, relations: number): Value {
  const heads: Set<number>[] = []
  const tails: Set<number>[] = []
  for (let r = 0; r < relations; r++) {
    heads.push(new Set())
    tails.push(new Set())
  }
  for (let i = 0; i < train.heads.length; i++) {
    const r = train.relations[i] as number
    heads[r]?.add(train.heads[i] as number)
    tails[r]?.add(train.tails[i] as number)
  }
  const p = Float64Array.from(heads, (h, r) => {
    const dh = h.size
    const dt = tails[r]?.size ?? 0
    return dh + dt === 0 ? 0.5 : dt / (dh + dt)
  })
  return fromStorage(p, [relations], 'float64')
}

/** The cube of the absolute value of each coordinate (the modulus of each complex coordinate), summed over a batch of rows. */
function cubes(x: Value, complex: boolean): Value {
  const width = (x.shape[(x.shape.length as number) - 1] as number) ?? 0
  const size = complex ? sqrt(add(add(square(part(x, 0, width / 2)), square(part(x, 1, width / 2))), 1e-12)) : abs(x)
  return sum(mul(square(size), size))
}

/**
 * The knowledge-graph embedding loss as a {@link SmoothProblem} over the flat vector `[entity matrix, relation matrix,
 * shared parameters]`: the mean over training triples of the margin loss `max(0, margin - score(pos) + score(neg))`
 * averaged over the corrupted triples, or the logistic loss `softplus(-(margin + score(pos))) + sum w softplus(margin +
 * score(neg))` (the weights `w` uniform, or the softmax of the negatives' scores at the adversarial temperature, held
 * constant in the gradient), or the 1-N cross-entropy of the true tail among all entities (and of the true head), plus
 * an optional L2 and N3 penalty on the rows a batch uses. Corrupted triples replace the head or the tail (half each, or by
 * the Bernoulli rule) by a uniformly drawn entity, drawn once so the loss is a fixed function of the parameters, or
 * afresh at every training step with `freshNegatives` (the full objective, evaluated without a batch, keeps the once-drawn
 * ones). The start is uniform in `[-1 / sqrt(d), 1 / sqrt(d)]`, with RotatE's phases uniform in `[-pi, pi]`.
 *
 * @param train - The training triples.
 * @param entities - The number of entities.
 * @param relations - The number of relations.
 * @param options - Scoring function, dimensions, loss, margin, negatives, norm and penalties.
 * @param key - The key for the corruptions and the start.
 * @returns The problem.
 * @throws OmaiError with code `value` for no triples, an index out of range or a bad option.
 * @concept knowledge-graph-embedding
 * @example
 * ```ts
 * import { kgProblem } from 'omai-engine/embedding'
 * import { key } from 'omai-engine/random'
 * const p = kgProblem({ heads: [0, 1], relations: [0, 0], tails: [1, 2] }, 3, 1, { model: 'complex', dimension: 2 }, key(0))
 * [p.entityWidth, p.relationWidth, (p.x0 as Float64Array).length] // => [4, 4, 16]
 * ```
 */
export function kgProblem(
  train: Triples,
  entities: number,
  relations: number,
  options: KgOptions,
  key: Key,
): KgProblem {
  const o = {
    model: options.model ?? 'distmult',
    dimension: options.dimension ?? 16,
    loss: options.loss ?? 'margin',
    margin: options.margin ?? 1,
    negatives: options.negatives ?? 4,
    norm: options.norm ?? 1,
    l2: options.l2 ?? 0,
    n3: options.n3 ?? 0,
    adversarialTemperature: options.adversarialTemperature ?? 0,
    corruption: options.corruption ?? 'uniform',
    freshNegatives: options.freshNegatives ?? false,
  } as KgProblem['options']
  const rd = options.relationDimension ?? o.dimension
  const n = train.heads.length
  if (n === 0) throw new OmaiError('value', 'kgProblem: needs at least one triple')
  if (!(o.dimension >= 1) || !(o.negatives >= 1) || !(rd >= 1))
    throw new OmaiError('value', 'kgProblem: dimension, relationDimension and negatives must be at least 1')
  if (o.adversarialTemperature < 0 || (o.adversarialTemperature > 0 && o.loss !== 'negative-sampling'))
    throw new OmaiError('value', 'kgProblem: adversarialTemperature needs the negative-sampling loss')
  for (let i = 0; i < n; i++) {
    const h = train.heads[i] as number
    const r = train.relations[i] as number
    const t = train.tails[i] as number
    if (!(h >= 0 && h < entities && t >= 0 && t < entities && r >= 0 && r < relations))
      throw new OmaiError('value', `kgProblem: triple ${i} is out of range`)
  }
  const { entity: we, relation: wr, shared: ws } = widths(o.model, o.dimension, rd)
  const d = o.dimension
  const k = o.negatives
  const all = toFlat(arange(n))
  const everyEntity = ones([entities])
  const sideProbability = o.corruption === 'bernoulli' ? toFlat(headCorruptionProbability(train, relations)) : undefined
  const replaceHead = (relation: number, j: number, coin: number): boolean =>
    sideProbability === undefined ? j < k / 2 : coin < (sideProbability[relation] as number)
  // Corrupted triples drawn once: the first half of each positive's negatives replace the head, the rest the tail
  // (or each by the Bernoulli rule).
  const once =
    o.loss === 'cross-entropy'
      ? undefined
      : {
          entity: Int32Array.from(categorical(foldIn(key, 0), everyEntity, [n * k]).data),
          coin: sideProbability === undefined ? undefined : uniform(foldIn(key, 3), [n * k]).data,
        }
  const H = Int32Array.from(train.heads as ArrayLike<number>)
  const Rl = Int32Array.from(train.relations as ArrayLike<number>)
  const Tl = Int32Array.from(train.tails as ArrayLike<number>)
  const total = entities * we + relations * wr + ws
  const u = uniform(foldIn(key, 1), [total])
  const scale = 1 / Math.sqrt(d)
  const scales = concat(
    [full([entities * we], scale), full([relations * wr], o.model === 'rotate' ? Math.PI : scale), full([ws], scale)],
    0,
  )
  const x0 = Float64Array.from(toFlat(mul(sub(mul(u, 2), 1), scales)))
  let step = 0
  const ints = (a: ArrayLike<number>): Value => fromStorage(Int32Array.from(a), [a.length], 'int32')
  const objective: BatchObjective = (params, batch) => {
    const x = params as Value
    const idx = batch ?? all
    const b = idx.length
    const E = reshape(sliceAxis(x, 0, 0, entities * we), [entities, we])
    const Rm = reshape(sliceAxis(x, 0, entities * we, entities * we + relations * wr), [relations, wr])
    const core = ws > 0 ? sliceAxis(x, 0, entities * we + relations * wr, total) : undefined
    const score = (h: Value, r: Value, t: Value): Value => scoreTensor(o.model, h, r, t, d, rd, o.norm, core)
    const hp = ints(idx.map((e) => H[e] as number))
    const rp = ints(idx.map((e) => Rl[e] as number))
    const tp = ints(idx.map((e) => Tl[e] as number))
    const positives = { h: take(E, hp, 0), r: take(Rm, rp, 0), t: take(E, tp, 0) }
    let total0: Value
    if (o.loss === 'cross-entropy') {
      // Every entity as the candidate tail of (h, r) and as the candidate head of (r, t).
      let tailScores: Value
      let headScores: Value
      if (o.model === 'rescal' || o.model === 'tucker') {
        // Linear in the candidate: one query vector per positive, then a product with the entity table.
        const core4 = o.model === 'tucker' ? reshape(core as Value, [d, rd, d]) : undefined
        const w = o.model === 'rescal' ? reshape(positives.r, [b, d, d]) : undefined
        const forTail =
          w === undefined
            ? einsum('ijk,bi,bj->bk', core4 as Value, positives.h, positives.r)
            : sum(mul(expandDims(positives.h, -1), w), 1)
        const forHead =
          w === undefined
            ? einsum('ijk,bj,bk->bi', core4 as Value, positives.r, positives.t)
            : sum(mul(w, expandDims(positives.t, 1)), -1)
        tailScores = matmul(forTail, transpose(E))
        headScores = matmul(forHead, transpose(E))
      } else {
        const m = b * entities
        const tiled = (x: Value, width: number): Value =>
          reshape(broadcastTo(expandDims(x, 1), [b, entities, width]), [m, width])
        const everyRow = reshape(broadcastTo(expandDims(E, 0), [b, entities, we]), [m, we])
        const [hRows, rRows, tRows] = [tiled(positives.h, we), tiled(positives.r, wr), tiled(positives.t, we)]
        tailScores = reshape(score(hRows, rRows, everyRow), [b, entities])
        headScores = reshape(score(everyRow, rRows, tRows), [b, entities])
      }
      total0 = mul(add(crossEntropy(tailScores, tp), crossEntropy(headScores, hp)), 0.5)
    } else {
      const pos = score(positives.h, positives.r, positives.t)
      let entity: ArrayLike<number>
      let coin: ArrayLike<number> | undefined
      let at: (q: number, j: number) => number
      if (o.freshNegatives && batch !== undefined) {
        const fresh = foldIn(key, 4 + 2 * step++)
        entity = categorical(fresh, everyEntity, [b * k]).data
        coin = sideProbability === undefined ? undefined : uniform(foldIn(fresh, 1), [b * k]).data
        at = (q, j) => q * k + j
      } else {
        entity = (once as NonNullable<typeof once>).entity
        coin = (once as NonNullable<typeof once>).coin
        at = (q, j) => (idx[q] as number) * k + j
      }
      // The negatives of each positive, flattened: [b * k].
      const hn: number[] = []
      const tn: number[] = []
      const rn: number[] = []
      for (const [q, e] of idx.entries())
        for (let j = 0; j < k; j++) {
          const c = entity[at(q, j)] as number
          const head = replaceHead(Rl[e] as number, j, coin?.[at(q, j)] ?? 0)
          hn.push(head ? c : (H[e] as number))
          tn.push(head ? (Tl[e] as number) : c)
          rn.push(Rl[e] as number)
        }
      const negs = score(take(E, ints(hn), 0), take(Rm, ints(rn), 0), take(E, ints(tn), 0))
      const negM = reshape(negs, [b, k])
      const posM = reshape(pos, [b, 1])
      if (o.loss === 'margin') total0 = mul(sum(maximum(add(sub(negM, posM), o.margin), 0)), 1 / (b * k))
      else {
        const terms = softplus(add(negM, o.margin))
        const weighted =
          o.adversarialTemperature > 0
            ? sum(mul(stopGradient(softmax(mul(negM, o.adversarialTemperature), -1)), terms))
            : mul(sum(terms), 1 / k)
        total0 = mul(add(sum(softplus(neg(add(pos, o.margin)))), weighted), 1 / b)
      }
    }
    if (o.l2 > 0) {
      const used = add(add(sum(square(positives.h)), sum(square(positives.t))), sum(square(positives.r)))
      total0 = add(total0, mul(used, o.l2 / b))
    }
    if (o.n3 > 0) {
      const entityComplex = o.model === 'complex' || o.model === 'rotate'
      const used = add(
        add(cubes(positives.h, entityComplex), cubes(positives.t, entityComplex)),
        cubes(positives.r, o.model === 'complex'),
      )
      total0 = add(total0, mul(used, o.n3 / b))
    }
    return total0
  }
  return {
    objective,
    x0,
    batches: { n },
    model: o.model,
    entities,
    relations,
    dimension: o.dimension,
    relationDimension: rd,
    entityWidth: we,
    relationWidth: wr,
    sharedWidth: ws,
    options: o,
  }
}

/**
 * The scores of triples under a problem's scoring function at parameters `x`, through the differentiable tensor
 * path the loss uses (it agrees with {@link kgScore} on the same rows).
 *
 * @param problem - The problem.
 * @param x - The flat parameters.
 * @param triples - The triples to score.
 * @returns One score per triple.
 * @concept knowledge-graph-embedding
 * @example
 * ```ts
 * import { kgProblem, kgScoreBatch } from 'omai-engine/embedding'
 * import { key } from 'omai-engine/random'
 * const p = kgProblem({ heads: [0], relations: [0], tails: [1] }, 2, 1, { model: 'transe', dimension: 2 }, key(0))
 * Array.from(kgScoreBatch(p, new Float64Array(8), [[0, 0, 1]])) // => [-0]
 * ```
 */
export function kgScoreBatch(
  problem: KgProblem,
  x: TensorLike,
  triples: readonly (readonly [number, number, number])[],
): Float64Array {
  const xFlat = toVector(x, 'kgScoreBatch')
  const { entities, relations, entityWidth: we, relationWidth: wr, sharedWidth: ws } = problem
  const flat = fromStorage(Float64Array.from(xFlat), [xFlat.length], 'float64')
  const E = reshape(sliceAxis(flat, 0, 0, entities * we), [entities, we])
  const Rm = reshape(sliceAxis(flat, 0, entities * we, entities * we + relations * wr), [relations, wr])
  const core = ws > 0 ? sliceAxis(flat, 0, entities * we + relations * wr, xFlat.length) : undefined
  const col = (c: number): Value =>
    fromStorage(
      Int32Array.from(triples, (t) => t[c] as number),
      [triples.length],
      'int32',
    )
  const s = scoreTensor(
    problem.model,
    take(E, col(0), 0),
    take(Rm, col(1), 0),
    take(E, col(2), 0),
    problem.dimension,
    problem.relationDimension,
    problem.options.norm,
    core,
  )
  return Float64Array.from(toFlat(s))
}

/**
 * The solvers of the knowledge-graph loss: the library's smooth solvers, the stochastic `gradient` mode the default.
 *
 * @index table Solvers for knowledge-graph embedding losses.
 */
export const kgSolvers: ModeTable<KgProblem, VectorParams> = solversWith<KgProblem>({}, 'gradient')

/** A trained knowledge-graph embedding. */
export interface KgEmbedding {
  readonly model: KgModel
  readonly norm: 1 | 2
  readonly entities: readonly Float64Array[]
  readonly relations: readonly Float64Array[]
  /** The parameters shared by all relations (Tucker's core); empty for the other models. */
  readonly shared: Float64Array
  /** The objective over all training triples at the end. */
  readonly loss: number
  readonly steps: number
  /** The score of a triple. */
  score(h: number, r: number, t: number): number
}

/**
 * The embedding that a flat parameter vector of a problem stands for.
 *
 * @param problem - The problem.
 * @param x - The flat parameters.
 * @param extra - The loss and steps to record.
 * @returns The embedding with its scoring function.
 * @concept knowledge-graph-embedding
 * @example
 * ```ts
 * import { kgEmbedding, kgProblem } from 'omai-engine/embedding'
 * import { key } from 'omai-engine/random'
 * const p = kgProblem({ heads: [0], relations: [0], tails: [1] }, 2, 1, { dimension: 2 }, key(0))
 * kgEmbedding(p, p.x0 as Float64Array).entities.length // => 2
 * ```
 */
export function kgEmbedding(
  problem: KgProblem,
  x: TensorLike,
  extra: { readonly loss?: number; readonly steps?: number } = {},
): KgEmbedding {
  const xFlat = toVector(x, 'kgEmbedding')
  const rows = (off: number, count: number, w: number): Float64Array[] =>
    Array.from({ length: count }, (_, r) => Float64Array.from({ length: w }, (_, c) => xFlat[off + r * w + c] ?? 0))
  const entities = rows(0, problem.entities, problem.entityWidth)
  const relations = rows(problem.entities * problem.entityWidth, problem.relations, problem.relationWidth)
  const start = problem.entities * problem.entityWidth + problem.relations * problem.relationWidth
  const shared = Float64Array.from({ length: problem.sharedWidth }, (_, c) => xFlat[start + c] ?? 0)
  const { model } = problem
  const norm = problem.options.norm
  return {
    model,
    norm,
    entities,
    relations,
    shared,
    loss: extra.loss ?? Number.NaN,
    steps: extra.steps ?? 0,
    score: (h, r, t) =>
      kgScore(
        model,
        entities[h] as Float64Array,
        relations[r] as Float64Array,
        entities[t] as Float64Array,
        norm,
        shared,
      ),
  }
}

/** Hyperparameters of {@link trainKg}. */
export interface KgHyper extends KgOptions {
  /** The solver, a value of {@link kgSolvers}'s space (default the stochastic `gradient` mode). */
  readonly solver?: SpaceValue
  /** The step budget (default 1000). */
  readonly maxSteps?: number
}

/**
 * Train a knowledge-graph embedding: build the problem for the triples and run the solver of the slot on it.
 *
 * @param train - The training triples.
 * @param entities - The number of entities.
 * @param relations - The number of relations.
 * @param hyper - The model, loss and solver.
 * @param key - The key for the corruptions, the start and the batches.
 * @param run - Run options (`tracer`, `policy`).
 * @returns The embedding.
 * @concept knowledge-graph-embedding
 * @example
 * ```ts
 * import { trainKg } from 'omai-engine/embedding'
 * import { key } from 'omai-engine/random'
 * const m = trainKg({ heads: [0, 1], relations: [0, 0], tails: [1, 2] }, 3, 1, { dimension: 4, maxSteps: 5 }, key(0))
 * m.entities.length // => 3
 * ```
 */
export function trainKg(
  train: Triples,
  entities: number,
  relations: number,
  hyper: KgHyper,
  key: Key,
  run: Partial<Omit<RunOptions, 'maxSteps' | 'seed' | 'key'>> = {},
): KgEmbedding {
  const problem = kgProblem(train, entities, relations, hyper, foldIn(key, 0))
  const solver = hyper.solver ?? { kind: 'gradient', learningRate: 0.05, batch: 64, optimiser: { kind: 'adam' } }
  const result = runAlgorithm(kgSolvers.make(problem, solver, foldIn(key, 1)), {
    ...run,
    key: foldIn(key, 2),
    maxSteps: hyper.maxSteps ?? 1000,
  })
  const x = kgSolvers.params(solver, result.state).x
  const loss = item(problem.objective(fromStorage(Float64Array.from(x), [x.length], 'float64')) as Value)
  return kgEmbedding(problem, x, { loss, steps: result.steps })
}

/** The outcome of ranking the true entity among all candidates for a set of test triples. */
export interface KgRanking {
  /** The filtered rank of the true tail of each triple, then of the true head of each triple. */
  readonly ranks: readonly number[]
  /** Mean reciprocal rank. */
  readonly mrr: number
  /** Mean rank. */
  readonly meanRank: number
  /** The share of ranks at most k, for each k asked. */
  readonly hits: Readonly<Record<number, number>>
}

/**
 * Filtered link-prediction ranking (Bordes et al. 2013): for each test triple, score every entity as the tail (and
 * again as the head), remove the other entities that complete a known true triple, and take the rank of the true
 * entity (ties share the average rank). Reports the mean reciprocal rank, the mean rank and Hits@k over both
 * directions.
 *
 * @param embedding - The trained embedding.
 * @param test - The triples to rank.
 * @param known - Every true triple (train, validation, test), for filtering; default the test triples.
 * @param options - The ks of Hits@k (default 1, 3, 10), `heads: false` ranks tails only.
 * @returns The ranks and the summary metrics.
 * @concept knowledge-graph-embedding
 * @example
 * ```ts
 * import { rankKg } from 'omai-engine/embedding'
 * const emb = { model: 'distmult' as const, norm: 1 as const, entities: [Float64Array.of(1), Float64Array.of(2), Float64Array.of(-1)], relations: [Float64Array.of(1)], loss: 0, steps: 0, score: (h: number, r: number, t: number) => [1, 2, -1][h]! * [1][r]! * [1, 2, -1][t]! }
 * rankKg(emb, [[0, 0, 1]], [[0, 0, 1]], { heads: false }).ranks // => [1]
 * ```
 */
export function rankKg(
  embedding: Pick<KgEmbedding, 'score' | 'entities'>,
  test: readonly (readonly [number, number, number])[],
  known: readonly (readonly [number, number, number])[] = test,
  options: { readonly ks?: readonly number[]; readonly heads?: boolean } = {},
): KgRanking {
  const n = embedding.entities.length
  const truth = new Set(known.map(([h, r, t]) => `${h},${r},${t}`))
  const ranks: number[] = []
  const rankOf = (scores: Float64Array, trueIndex: number, excluded: (e: number) => boolean): number => {
    const target = scores[trueIndex] as number
    let greater = 0
    let equal = 0
    for (let e = 0; e < n; e++) {
      if (e === trueIndex || excluded(e)) continue
      const s = scores[e] as number
      if (s > target) greater++
      else if (s === target) equal++
    }
    return 1 + greater + equal / 2
  }
  for (const [h, r, t] of test) {
    const tailScores = Float64Array.from({ length: n }, (_, e) => embedding.score(h, r, e))
    ranks.push(rankOf(tailScores, t, (e) => truth.has(`${h},${r},${e}`)))
  }
  if (options.heads !== false)
    for (const [h, r, t] of test) {
      const headScores = Float64Array.from({ length: n }, (_, e) => embedding.score(e, r, t))
      ranks.push(rankOf(headScores, h, (e) => truth.has(`${e},${r},${t}`)))
    }
  const ks = options.ks ?? [1, 3, 10]
  const m = ranks.length
  return {
    ranks,
    mrr: ranks.reduce((a, r) => a + 1 / r, 0) / m,
    meanRank: ranks.reduce((a, r) => a + r, 0) / m,
    hits: Object.fromEntries(ks.map((k) => [k, ranks.filter((r) => r <= k).length / m])),
  }
}
