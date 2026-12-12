/**
 * Merging fine-tuned models by arithmetic on their weights: a uniform or weighted average (a model soup), task
 * arithmetic (the base plus a scaled sum of the task vectors tuned minus base), TIES (trim each task vector to its largest
 * entries, elect a sign per parameter, average only the entries that agree), DARE (drop task-vector entries at random and
 * rescale the rest), spherical interpolation of two models as mergekit applies it, and Fisher-weighted averaging. The
 * models are flat vectors or parameter trees of one shape (the `params` of modules), and every route works on tensors, so a
 * merge of a few million weights is a handful of vector operations.
 *
 * @index function Merge fine-tuned models: average, task arithmetic, TIES, DARE, slerp, Fisher.
 */

import { OmaiError } from '../base/index.ts'
import { bernoulli, foldIn, type Key } from '../random/index.ts'
import {
  abs,
  add,
  argsort,
  cast,
  concat,
  div,
  equal,
  greater,
  item,
  less,
  maximum,
  mul,
  notEqual,
  ones,
  reshape,
  type Shape,
  sign,
  sliceAxis,
  stack,
  sub,
  sum,
  type Tensor,
  type TreeDef,
  tensor,
  toFlat,
  treeFlatten,
  treeMap,
  treeUnflatten,
  where,
} from '../tensor/index.ts'

/** The merging methods of {@link mergeModels}. */
export type MergeMethod = 'average' | 'task-arithmetic' | 'ties' | 'dare' | 'slerp' | 'fisher'

/** The options of {@link mergeModels}; each method reads the ones its documentation names. */
export interface MergeOptions<T> {
  /** The merging method. */
  readonly method: MergeMethod
  /** The scale of the merged task vector (task arithmetic, TIES, DARE; default 1). */
  readonly lambda?: number
  /** TIES: the fraction of entries kept in each task vector (default 0.2). DARE: the fraction kept, 1 minus the drop rate (default 0.2). */
  readonly density?: number
  /** A weight per model (average, task arithmetic, DARE, Fisher; default 1 each). The average and Fisher routes normalise them. */
  readonly weights?: readonly number[]
  /** The position of slerp between the first model (0) and the second (1), default 0.5. */
  readonly t?: number
  /** Fisher: the diagonal curvature of each model, shaped like the model and not negative. */
  readonly fishers?: readonly T[]
  /** DARE: the key that seeds the drops (randomness is explicit). */
  readonly key?: Key
}

/** What a TIES or DARE merge did, on the flattened parameters (the leaves of a tree joined in the order of the tree). */
export interface MergeTrace {
  /** The task vectors tuned minus base, one `[D]` tensor per model. */
  readonly taskVectors: readonly Tensor[]
  /** TIES: each task vector with all but its largest entries set to 0. DARE: each with entries dropped and the rest divided by the density. */
  readonly trimmed: readonly Tensor[]
  /** TIES: the elected sign of each parameter, +1, -1 or 0 when nothing survives or the signs cancel exactly. */
  readonly elected?: Tensor
  /** TIES: for each parameter, how many trimmed task vectors carry the elected sign. */
  readonly agreeing?: Tensor
  /** TIES: the number of parameters where the trimmed task vectors carry both signs. */
  readonly conflicts?: number
}

/** The merged model, shaped like the inputs, and the trace of a TIES or DARE merge. */
export interface MergeResult<T> {
  readonly merged: T
  readonly trace?: MergeTrace
}

const product = (shape: Shape): number => shape.reduce((a, b) => a * b, 1)

/** A tree of tensors as one float vector, with what is needed to rebuild the tree. */
interface Flattened {
  readonly flat: Tensor
  readonly shapes: readonly Shape[]
  readonly def: TreeDef
}

function flatten(who: string, tree: unknown): Flattened {
  const { leaves, def } = treeFlatten(tree)
  if (leaves.length === 0) throw new OmaiError('shape', `${who}: the model has no parameters`)
  const shapes = leaves.map((leaf) => [...(leaf as Tensor).shape])
  const flat = concat(leaves.map((leaf, i) => reshape(cast(leaf, 'float64'), [product(shapes[i] as Shape)]))) as Tensor
  return { flat, shapes, def }
}

function unflatten<T>(flat: Tensor, like: Flattened): T {
  let offset = 0
  const leaves = like.shapes.map((shape) => {
    const size = product(shape)
    const leaf = reshape(sliceAxis(flat, 0, offset, offset + size), shape)
    offset += size
    return leaf
  })
  return treeUnflatten(like.def, leaves) as T
}

/** Flatten a model and require it to match the first one's structure and shapes. */
function flattenLike(who: string, tree: unknown, first: Flattened, name: string): Tensor {
  const f = flatten(who, tree)
  if (JSON.stringify(f.def) !== JSON.stringify(first.def) || JSON.stringify(f.shapes) !== JSON.stringify(first.shapes))
    throw new OmaiError('shape', `${who}: ${name} does not have the structure and shapes of the first model`)
  return f.flat
}

/**
 * The task vector of a fine-tuned model: its parameters minus the base model's, leaf by leaf.
 *
 * @param base - The base model: a tensor or a tree of tensors.
 * @param tuned - The fine-tuned model, of the same structure.
 * @returns The task vector, shaped like the inputs.
 * @index function Task vector of a fine-tuned model, for model merging.
 * @example
 * ```ts
 * import { taskVector } from 'omai-engine/nn'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(taskVector(tensor([1, 2, 3]), tensor([2, 2, 5]))) // => [1, 0, 2]
 * ```
 */
export function taskVector<T>(base: T, tuned: T): T {
  return treeMap((b, t) => sub(t, b), base, tuned)
}

/**
 * Spherical linear interpolation of two tensors, as mergekit applies it to each weight tensor: the vectors are
 * multiplied by sin((1 - t) omega) / sin(omega) and sin(t omega) / sin(omega), with omega the angle between them, so two
 * vectors of equal length stay that length along the way. Nearly parallel (or antiparallel) vectors, with |cos omega|
 * above `threshold`, and zero vectors fall back to linear interpolation.
 *
 * @param t - The position, 0 at `a` and 1 at `b`.
 * @param a - The first tensor.
 * @param b - The second tensor, of the same shape.
 * @param options - `threshold` of the linear fallback (default 0.9995).
 * @returns The interpolated tensor.
 * @throws OmaiError with code `shape` when the shapes differ.
 * @example
 * ```ts
 * import { slerp } from 'omai-engine/nn'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * // The midpoint of two orthogonal unit vectors is the unit vector between them.
 * const mid = toFlat(slerp(0.5, tensor([1, 0]), tensor([0, 1])))
 * Math.abs(mid[0] - Math.SQRT1_2) < 1e-12 && Math.abs(mid[1] - Math.SQRT1_2) < 1e-12 // => true
 * ```
 */
export function slerp(t: number, a: Tensor, b: Tensor, options: { readonly threshold?: number } = {}): Tensor {
  if (JSON.stringify(a.shape) !== JSON.stringify(b.shape))
    throw new OmaiError('shape', `slerp: shapes [${a.shape}] and [${b.shape}] differ`)
  const na = Math.sqrt(item(sum(mul(a, a))))
  const nb = Math.sqrt(item(sum(mul(b, b))))
  const cos = na > 0 && nb > 0 ? item(sum(mul(a, b))) / (na * nb) : 1
  if (Math.abs(cos) > (options.threshold ?? 0.9995)) return add(mul(a, 1 - t), mul(b, t)) as Tensor
  const omega = Math.acos(Math.max(-1, Math.min(1, cos)))
  const wa = Math.sin((1 - t) * omega) / Math.sin(omega)
  const wb = Math.sin(t * omega) / Math.sin(omega)
  return add(mul(a, wa), mul(b, wb)) as Tensor
}

/** The weights of the models: those given (finite, one each) or 1 each. */
function modelWeights(who: string, weights: readonly number[] | undefined, count: number): Tensor {
  if (weights === undefined) return ones([count, 1]) as Tensor
  if (weights.length !== count || weights.some((w) => !Number.isFinite(w)))
    throw new OmaiError('value', `${who}: weights must be ${count} finite numbers`)
  return reshape(tensor(weights), [count, 1]) as Tensor
}

/** The rows of a \`[M, D]\` tensor as \`[D]\` tensors, one per model. */
function rowsOf(x: Tensor, models: readonly unknown[]): Tensor[] {
  const d = x.shape[1] as number
  return models.map((_, i) => reshape(sliceAxis(x, 0, i, i + 1), [d]) as Tensor)
}

/** TIES on stacked task vectors \`[M, D]\`: trim, elect, disjoint mean. */
function ties(
  taus: Tensor,
  density: number,
): { merged: Tensor; trimmed: Tensor; elected: Tensor; agreeing: Tensor; conflicts: number } {
  const d = taus.shape[1] as number
  const kept = Math.max(0, Math.min(d, Math.round(density * d)))
  // The rank of each entry by descending magnitude (ties by position): kept when it is among the first \`kept\`.
  const rank = argsort(argsort(abs(taus), 1, true), 1)
  const trimmed = where(less(rank, kept), taus, 0) as Tensor
  const elected = sign(sum(trimmed, 0)) as Tensor
  const agrees = mul(cast(notEqual(trimmed, 0), 'float64'), cast(equal(sign(trimmed), elected), 'float64'))
  const agreeing = sum(agrees, 0) as Tensor
  const merged = div(sum(mul(trimmed, agrees), 0), maximum(agreeing, 1)) as Tensor
  const positive = sum(cast(greater(trimmed, 0), 'float64'), 0)
  const negative = sum(cast(less(trimmed, 0), 'float64'), 0)
  const both = mul(cast(greater(positive, 0), 'float64'), cast(greater(negative, 0), 'float64'))
  return { merged, trimmed, elected, agreeing, conflicts: item(sum(both)) }
}

/**
 * Merge several fine-tuned models of one architecture into one, by arithmetic on their weights. The models (and the base)
 * are tensors or trees of tensors of one structure, for example the `params` of modules; the result has the same
 * structure. With a tree, TIES and DARE trim and drop across all the parameters of a model together, and slerp
 * interpolates each weight tensor separately, as mergekit does.
 *
 * - `average`: the weighted mean of the models (`weights`, normalised); the base is not needed.
 * - `task-arithmetic`: base + lambda * the sum of the weighted task vectors (`lambda`, `weights`). With two models and
 *   lambda 1/2 it is their average.
 * - `ties` (Yadav et al., 2023): keep the largest `density` fraction of each task vector, elect each parameter's sign as
 *   the sign of the sum of the kept entries, average only the kept entries with that sign, and add lambda times that to
 *   the base. The result carries a trace of every step.
 * - `dare` (Yu et al., 2023): keep each task-vector entry with probability `density` and divide the kept ones by it, so
 *   each task vector keeps its expectation, then task arithmetic. Seeded by `key`.
 * - `slerp`: two models only, interpolated at `t` on the sphere, ignoring the base.
 * - `fisher` (Matena and Raffel, 2022): the average weighted entry by entry by a diagonal curvature per model,
 *   sum(F theta) / sum(F), the minimiser of the sum of the quadratic penalties around each model; where every curvature
 *   is zero it falls back to the weighted mean. `weights` scale the curvatures.
 *
 * @param base - The base model the others were tuned from, or `null` for the methods that need none (average, slerp,
 * Fisher).
 * @param models - The models to merge.
 * @param options - The method and its knobs.
 * @returns The merged model, and for TIES and DARE the trace.
 * @throws OmaiError with code `shape` when the models differ in structure or shape, and code `value` for a missing base,
 * key or Fisher, a density outside (0, 1], or slerp without exactly two models.
 * @index function Merge fine-tuned models: average, task arithmetic, TIES, DARE, slerp, Fisher.
 * @example
 * ```ts
 * import { mergeModels } from 'omai-engine/nn'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * const base = tensor([0, 0, 0, 0])
 * const a = tensor([3, -1, 0.5, 0])
 * const b = tensor([-1, 2, 0.5, 0])
 * toFlat(mergeModels(base, [a, b], { method: 'task-arithmetic', lambda: 0.5 }).merged) // => [1, 0.5, 0.5, 0]
 * // TIES keeps the two largest entries of each, elects the sign of their sum and averages the entries that agree.
 * const merge = mergeModels(base, [a, b], { method: 'ties', density: 0.5 })
 * toFlat(merge.merged) // => [3, 2, 0, 0]
 * merge.trace?.conflicts // => 2
 * ```
 */
export function mergeModels<T>(base: T | null, models: readonly T[], options: MergeOptions<T>): MergeResult<T> {
  const who = `mergeModels(${options.method})`
  const first = models[0]
  if (first === undefined) throw new OmaiError('value', `${who}: no models to merge`)
  const method = options.method
  if (method === 'slerp') {
    if (models.length !== 2)
      throw new OmaiError('value', `${who}: slerp merges exactly two models, got ${models.length}`)
    const t = options.t ?? 0.5
    return { merged: treeMap((x, y) => slerp(t, x as Tensor, y as Tensor), first, models[1] as T) }
  }
  const layout = flatten(who, first)
  const thetas = models.map((m, i) => (i === 0 ? layout.flat : flattenLike(who, m, layout, `model ${i}`)))
  const theta = stack(thetas) as Tensor
  const count = models.length
  const weights = modelWeights(who, options.weights, count)
  const totalWeight = item(sum(weights))
  const finish = (flat: Tensor, trace?: MergeTrace): MergeResult<T> => ({
    merged: unflatten<T>(flat, layout),
    ...(trace ? { trace } : {}),
  })

  if (method === 'average' || method === 'fisher') {
    if (totalWeight === 0) throw new OmaiError('value', `${who}: the weights sum to zero`)
    const mean = div(sum(mul(theta, weights), 0), totalWeight)
    if (method === 'average') return finish(mean as Tensor)
    if (options.fishers === undefined || options.fishers.length !== count)
      throw new OmaiError('value', `${who}: fishers must hold one curvature per model (${count})`)
    const fishers = options.fishers.map((f, i) => flattenLike(who, f, layout, `fishers[${i}]`))
    const curvature = mul(stack(fishers), weights) as Tensor
    if (toFlat(curvature).some((v) => v < 0 || !Number.isFinite(v)))
      throw new OmaiError('value', `${who}: curvatures must be finite and not negative`)
    const total = sum(curvature, 0)
    const informed = greater(total, 0)
    const weighted = div(sum(mul(curvature, theta), 0), where(informed, total, 1))
    return finish(where(informed, weighted, mean) as Tensor)
  }
  if (method !== 'task-arithmetic' && method !== 'ties' && method !== 'dare')
    throw new OmaiError('value', `mergeModels: unknown method ${String(method)}`)
  if (base === null) throw new OmaiError('value', `${who}: the base model is required`)
  const baseFlat = flattenLike(who, base, layout, 'the base')
  const taus = sub(theta, baseFlat) as Tensor
  const taskVectors = rowsOf(taus, models)
  const lambda = options.lambda ?? 1
  if (method === 'task-arithmetic') return finish(add(baseFlat, mul(sum(mul(taus, weights), 0), lambda)) as Tensor)
  const density = options.density ?? 0.2
  if (!(density > 0 && density <= 1)) throw new OmaiError('value', `${who}: density must be in (0, 1], got ${density}`)
  if (method === 'ties') {
    const { merged, trimmed, elected, agreeing, conflicts } = ties(taus, density)
    const trace = { taskVectors, trimmed: rowsOf(trimmed, models), elected, agreeing, conflicts }
    return finish(add(baseFlat, mul(merged, lambda)) as Tensor, trace)
  }
  if (options.key === undefined) throw new OmaiError('value', `${who}: a key is required for the random drops`)
  const key = options.key
  const d = taus.shape[1] as number
  const kept = stack(models.map((_, i) => bernoulli(foldIn(key, i), density, [d]))) as Tensor
  const trimmed = where(kept, div(taus, density), 0) as Tensor
  const merged = add(baseFlat, mul(sum(mul(trimmed, weights), 0), lambda)) as Tensor
  return finish(merged, { taskVectors, trimmed: rowsOf(trimmed, models) })
}
