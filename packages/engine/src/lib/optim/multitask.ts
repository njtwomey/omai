/**
 * Combining the gradients of several tasks into one update direction when they pull against each other. Each rule takes
 * the task gradients (trees of the parameters' shape, or plain vectors) and returns one direction: `pcGrad` projects each
 * gradient off the ones it conflicts with (Yu et al., 2020), `mgdaDirection` is the minimum-norm point of their convex
 * hull (Desideri 2012; Sener and Koltun, 2018), a descent direction for every task wherever it is not zero, and `cagrad`
 * maximises the worst task's local improvement within a ball around the average gradient (Liu et al., 2021).
 * `multiTaskGradient` wraps them as a gradient transformation over a list of task gradients, ahead of an optimiser in a
 * `chain`. `uncertaintyWeights` (Kendall et al., 2018) and `gradNormWeights` (Chen et al., 2018) weight the task losses
 * instead, the first by learned log-variances and the second by steering the gradient norms.
 */

import { maxOf, OmaiError } from '../base/index.ts'
import { foldIn, type Key, permutation } from '../random/index.ts'
import {
  abs,
  add,
  asTensor,
  div,
  exp,
  fromStorage,
  item,
  matmul,
  max,
  maximum,
  mean,
  mul,
  ones,
  pow,
  ravel,
  reshape,
  sign,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { quadprog } from './quadratic.ts'
import type { GradientTransformation, ParamTree } from './transform.ts'

/** One task's gradient: a tree of tensors (a parameter tree, a tensor) or a plain vector of numbers. */
export type TaskGradient = ParamTree | readonly number[]

const isNumbers = (g: unknown): g is readonly number[] => Array.isArray(g) && g.every((v) => typeof v === 'number')

interface Stacked {
  /** The gradients as rows. */
  readonly rows: readonly Tensor[]
  /** A direction as a tree of the gradients' structure. */
  readonly unravel: (flat: ArrayLike<number>) => ParamTree
}

function stacked(grads: readonly TaskGradient[], who: string): Stacked {
  if (grads.length === 0) throw new OmaiError('value', `${who}: need at least one task gradient`)
  const raveled = grads.map((g) => ravel(isNumbers(g) ? tensor([...g]) : g))
  const first = raveled[0]
  const d = first?.flat.length ?? 0
  if (first === undefined || raveled.some((r) => r.flat.length !== d)) {
    throw new OmaiError('shape', `${who}: the task gradients must have the same number of entries`)
  }
  return {
    rows: raveled.map((r) => fromStorage(r.flat, [d], 'float64')),
    unravel: first.unravel,
  }
}

const dot = (a: Value, b: Value): number => item(sum(mul(a, b)))

/** Options of {@link pcGrad}. */
export interface PcGradOptions {
  /** A key: each task is projected off the others in a random order drawn from it (default: in the given order). */
  readonly key?: Key
}

/**
 * PCGrad, gradient surgery (Yu et al., 2020): each task gradient is projected, one other task at a time, onto the normal
 * plane of every other task's original gradient it conflicts with (a negative inner product), and the projected
 * gradients are summed. Where no two gradients conflict it is the plain sum. With a key the order of the other tasks is a
 * fresh permutation per task, as in the paper's implementation.
 *
 * @param grads - The task gradients (trees of one structure, or vectors).
 * @param options - A key for the random order.
 * @returns The summed projected gradients, in the structure of the inputs (a tensor for vector inputs).
 * @throws OmaiError with code `value` for no gradients, `shape` for gradients of different sizes.
 * @concept multi-task-learning
 * @index function PCGrad: project each task gradient off the others it conflicts with, then sum.
 * @example
 * ```ts
 * import { pcGrad } from 'omai-engine/optim'
 * import { toArray, type Value } from 'omai-engine/tensor'
 * // (1, 1) and (-1, 0) conflict; (1, 1) loses its component along (-1, 0), (-1, 0) loses its along (1, 1).
 * toArray(pcGrad([[1, 1], [-1, 0]]) as Value) // => [-0.5, 1.5]
 * ```
 */
export function pcGrad(grads: readonly TaskGradient[], options: PcGradOptions = {}): ParamTree {
  const { rows, unravel } = stacked(grads, 'pcGrad')
  const norms = rows.map((r) => dot(r, r))
  const d = rows[0]?.shape[0] ?? 0
  let total: Value = zeros([d])
  rows.forEach((own, i) => {
    const others = rows.map((_, j) => j).filter((j) => j !== i)
    const order =
      options.key === undefined
        ? others
        : Array.from(permutation(foldIn(options.key, i), others.length).data, (k) => others[k] ?? 0)
    let g: Value = own
    for (const j of order) {
      const inner = dot(g, rows[j] as Value)
      const n = norms[j] ?? 0
      if (inner < 0 && n > 0) g = sub(g, mul(rows[j] as Value, inner / n))
    }
    total = add(total, g)
  })
  return unravel(toFlat(total))
}

/** The result of a rule that weighs the tasks: the weights on the simplex and the direction they give. */
export interface WeightedDirection {
  /** The task weights (non-negative, summing to one). */
  readonly weights: Tensor
  /** The combined direction, in the structure of the gradients. */
  readonly direction: ParamTree
}

function simplexQp(gram: Value, linear: Value, T: number): Tensor {
  const r = quadprog({ P: gram, q: linear, A: ones([1, T]), b: [1], lb: zeros([T]), ub: ones([T]) })
  const w = maximum(r.x, 0)
  const total = item(sum(w))
  return div(w, total > 0 ? total : 1) as Tensor
}

const combineRows = (weights: Value, rows: readonly Tensor[]): Value =>
  reshape(matmul(reshape(weights, [1, rows.length]), stack(rows, 0)), [-1])

/**
 * The multiple-gradient descent direction (Desideri, 2012; Sener and Koltun, 2018): the point of minimum norm in the
 * convex hull of the task gradients, from the quadratic program over the simplex with the Gram matrix of the gradients.
 * Unless it is zero (a Pareto-stationary point), the negative of the direction lowers every task's loss to first order.
 * The weights are those of the convex combination, so the direction is the size of a gradient (not of their sum).
 *
 * @param grads - The task gradients (trees of one structure, or vectors).
 * @returns The weights and the direction.
 * @throws OmaiError with code `value` for no gradients, `shape` for gradients of different sizes.
 * @concept multi-task-learning
 * @index function MGDA: the minimum-norm point of the task gradients' convex hull.
 * @example
 * ```ts
 * import { mgdaDirection } from 'omai-engine/optim'
 * import { toArray, type Value } from 'omai-engine/tensor'
 * const r = mgdaDirection([[2, 0], [0, 1]])
 * toArray(r.direction as Value).map((v) => Math.round(v * 1e6) / 1e6) // => [0.4, 0.8]
 * ```
 */
export function mgdaDirection(grads: readonly TaskGradient[]): WeightedDirection {
  const { rows, unravel } = stacked(grads, 'mgdaDirection')
  const T = rows.length
  if (T === 1) return { weights: tensor([1]), direction: unravel(toFlat(rows[0] as Value)) }
  const matrix = stack(rows, 0)
  const weights = simplexQp(matmul(matrix, transpose(matrix)), zeros([T]), T)
  return { weights, direction: unravel(toFlat(combineRows(weights, rows))) }
}

/** How CAGrad scales its direction. */
export type CagradRescale = 'one-plus-c-squared' | 'one-plus-c' | 'none'

/** Options of {@link cagrad}. */
export interface CagradOptions {
  /** The radius of the ball around the average gradient, as a fraction of its norm (default 0.5); 0 is the average. */
  readonly c?: number
  /** The scale of the result: by 1 + c^2 (the paper's default), 1 + c, or none. */
  readonly rescale?: CagradRescale
  /** Rounds of the majorise-and-solve loop on the weights (default 100). */
  readonly maxIterations?: number
  /** Stop when no weight moves by more than this (default 1e-10). */
  readonly tol?: number
}

/**
 * CAGrad, conflict-averse gradient descent (Liu et al., 2021): the direction d maximising the worst task's local
 * improvement min_t g_t . d among directions within c times the norm of the average gradient g0 of g0. Its dual is a
 * small convex problem over the simplex, min_w g_w . g0 + c |g0| |g_w| (with g_w the combination of the gradients by w),
 * solved here by majorising the norm term by a quadratic and solving a quadratic program over the simplex each round;
 * then d = g0 + c |g0| g_w / |g_w|. At c = 0 it is the average, and as c grows it approaches the MGDA direction.
 *
 * @param grads - The task gradients (trees of one structure, or vectors).
 * @param options - c, rescale, rounds and tolerance.
 * @returns The weights of the dual solution and the direction.
 * @throws OmaiError with code `value` for no gradients or a negative c, `shape` for gradients of different sizes.
 * @concept multi-task-learning
 * @index function CAGrad: the direction maximising the worst task's improvement near the average gradient.
 * @example
 * ```ts
 * import { cagrad } from 'omai-engine/optim'
 * import { toArray, type Value } from 'omai-engine/tensor'
 * // c = 0 is the average gradient.
 * toArray(cagrad([[2, 0], [0, 1]], { c: 0 }).direction as Value) // => [1, 0.5]
 * ```
 */
export function cagrad(grads: readonly TaskGradient[], options: CagradOptions = {}): WeightedDirection {
  const c = options.c ?? 0.5
  if (!(c >= 0)) throw new OmaiError('value', 'cagrad: c must be non-negative')
  const { rows, unravel } = stacked(grads, 'cagrad')
  const T = rows.length
  const scale = options.rescale === 'none' ? 1 : options.rescale === 'one-plus-c' ? 1 + c : 1 + c * c
  const matrix = stack(rows, 0)
  const uniform = div(ones([T]), T)
  const g0 = combineRows(uniform, rows)
  const radius = c * Math.sqrt(dot(g0, g0))
  if (T === 1 || radius === 0) {
    return { weights: uniform as Tensor, direction: unravel(toFlat(div(g0, c === 0 ? 1 : scale))) }
  }
  const gram = matmul(matrix, transpose(matrix))
  const linear = reshape(matmul(matrix, reshape(g0, [-1, 1])), [-1])
  const floor = 1e-9 * (1 + Math.sqrt(maxOf(rows.map((r) => dot(r, r)))))
  let w: Tensor = uniform as Tensor
  for (let it = 0; it < (options.maxIterations ?? 100); it++) {
    const gw = combineRows(w, rows)
    const mu = Math.max(Math.sqrt(dot(gw, gw)), floor)
    const next = simplexQp(mul(gram, radius / mu), linear, T)
    const moved = item(max(abs(sub(next, w))))
    w = next
    if (moved < (options.tol ?? 1e-10)) break
  }
  const gw = combineRows(w, rows)
  const direction = div(add(g0, mul(gw, radius / (Math.sqrt(dot(gw, gw)) + 1e-12))), scale)
  return { weights: w, direction: unravel(toFlat(direction)) }
}

/** The rules {@link combineGradients} and {@link multiTaskGradient} know. */
export type MultiTaskRule = 'sum' | 'mean' | 'pcgrad' | 'mgda' | 'cagrad'

/** Options of {@link combineGradients}. */
export interface MultiTaskOptions extends CagradOptions, PcGradOptions {
  /** The rule (default 'mean'). */
  readonly rule?: MultiTaskRule
  /** Fixed task weights for 'sum' and 'mean' (default 1 each; 'mean' divides their total). */
  readonly weights?: TensorLike
}

/**
 * Combine task gradients by a named rule: the sum or the (weighted) mean, PCGrad, MGDA or CAGrad.
 *
 * @param grads - The task gradients (trees of one structure, or vectors).
 * @param options - The rule and its knobs.
 * @returns The direction, and the task weights where the rule has them (the given or equal ones for the sum and the mean).
 * @throws OmaiError with code `value` for no gradients or a wrong number of weights, `shape` for gradients of different sizes.
 * @concept multi-task-learning
 * @index function Combine several task gradients by a named rule.
 * @example
 * ```ts
 * import { combineGradients } from 'omai-engine/optim'
 * import { toArray, type Value } from 'omai-engine/tensor'
 * toArray(combineGradients([[1, 1], [-1, 0]], { rule: 'sum' }).direction as Value) // => [0, 1]
 * ```
 */
export function combineGradients(grads: readonly TaskGradient[], options: MultiTaskOptions = {}): WeightedDirection {
  const rule = options.rule ?? 'mean'
  if (rule === 'pcgrad') {
    const direction = pcGrad(grads, options)
    return { weights: div(ones([grads.length]), grads.length) as Tensor, direction }
  }
  if (rule === 'mgda') return mgdaDirection(grads)
  if (rule === 'cagrad') return cagrad(grads, options)
  const { rows, unravel } = stacked(grads, 'combineGradients')
  const given = options.weights === undefined ? ones([rows.length]) : asTensor(options.weights, 'float64')
  if ((given.shape[0] ?? 0) !== rows.length) throw new OmaiError('value', 'combineGradients: one weight per task')
  const weights = rule === 'mean' ? div(given, sum(given)) : given
  return { weights: weights as Tensor, direction: unravel(toFlat(combineRows(weights, rows))) }
}

/**
 * A gradient transformation whose gradient is the list of the tasks' gradient trees: it combines them by a rule into one
 * update tree of the parameters' shape, to be followed by an optimiser in a `chain`, as PCGrad is used with Adam in the
 * paper. The state counts the steps, so a keyed PCGrad draws a fresh order each step.
 *
 * @param options - The rule and its knobs.
 * @returns The transformation.
 * @throws OmaiError with code `value` when the gradient it is given is not an array of task gradients.
 * @concept multi-task-learning
 * @index function Gradient transformation combining per-task gradients.
 * @example
 * ```ts
 * import { multiTaskGradient } from 'omai-engine/optim'
 * import { tensor, toArray, type Value } from 'omai-engine/tensor'
 * const t = multiTaskGradient({ rule: 'pcgrad' })
 * toArray(t.update([tensor([1, 1]), tensor([-1, 0])], t.init(tensor([0, 0]))).updates as Value) // => [-0.5, 1.5]
 * ```
 */
export function multiTaskGradient(options: MultiTaskOptions = {}): GradientTransformation<{ readonly step: number }> {
  return {
    name: `multiTaskGradient(${options.rule ?? 'mean'})`,
    init: () => ({ step: 0 }),
    update: (grads, state) => {
      if (!Array.isArray(grads)) {
        throw new OmaiError('value', 'multiTaskGradient: the gradient must be an array with one gradient tree per task')
      }
      const key = options.key === undefined ? undefined : foldIn(options.key, state.step)
      const { direction } = combineGradients(grads as TaskGradient[], {
        ...options,
        ...(key === undefined ? {} : { key }),
      })
      return { updates: direction, state: { step: state.step + 1 } }
    },
  }
}

/** The kind of task an uncertainty-weighted loss is for. */
export type UncertaintyKind = 'regression' | 'classification'

/** The loss of {@link uncertaintyWeights}. */
export interface UncertaintyLoss {
  /** The total: the sum of the weighted task losses and the log-variance terms. */
  readonly total: Value
  /** The effective weight of each task's loss, exp(-s) (halved for regression). */
  readonly weights: Value
}

/**
 * Homoscedastic-uncertainty weighting of task losses (Kendall, Gal and Cipolla, 2018): each task has a learned
 * log-variance s_t, and the total is the sum of exp(-s_t) L_t / 2 + s_t / 2 for a regression task (a Gaussian
 * likelihood) or exp(-s_t) L_t + s_t / 2 for a classification task. Minimising over s_t balances the tasks: the
 * optimum is s_t = log L_t (regression) or log 2 L_t (classification). Differentiable in the losses and the
 * log-variances, which are trained with the model.
 *
 * @param losses - The task losses (scalars).
 * @param logVariances - The log-variances, one per task.
 * @param options - The kind of task (default 'regression'), one for all or one per task.
 * @returns The total and the effective weights.
 * @throws OmaiError with code `value` when the number of log-variances differs from the number of losses.
 * @concept multi-task-learning
 * @index function Uncertainty weighting of task losses with learned log-variances.
 * @example
 * ```ts
 * import { uncertaintyWeights } from 'omai-engine/optim'
 * import { item } from 'omai-engine/tensor'
 * // At s = log 4 = 1.386...: 4 exp(-s) / 2 + s / 2 = 0.5 + 0.693... = 1.193...
 * item(uncertaintyWeights([4], [Math.log(4)]).total).toFixed(6) // => '1.193147'
 * ```
 */
export function uncertaintyWeights(
  losses: readonly TensorLike[],
  logVariances: TensorLike,
  options: { readonly kind?: UncertaintyKind | readonly UncertaintyKind[] } = {},
): UncertaintyLoss {
  const s = asTensor(logVariances, 'float64') as Value
  if ((s.shape[0] ?? 0) !== losses.length || s.shape.length !== 1) {
    throw new OmaiError('value', 'uncertaintyWeights: one log-variance per loss')
  }
  const kinds = losses.map((_, t) =>
    Array.isArray(options.kind) ? (options.kind[t] ?? 'regression') : (options.kind ?? 'regression'),
  )
  const factor = tensor(kinds.map((k) => (k === 'regression' ? 0.5 : 1)))
  const weights = mul(exp(mul(s, -1)), factor)
  const L = stack(
    losses.map((l) => asTensor(l, 'float64') as Value),
    0,
  )
  return { total: add(sum(mul(weights, L)), mul(sum(s), 0.5)), weights }
}

/** What {@link gradNormWeights} takes: the current weights and what the last step measured. */
export interface GradNormState {
  /** The current task weights. */
  readonly weights: TensorLike
  /** The norms of the gradients of each (unweighted) task loss with respect to the shared parameters. */
  readonly gradNorms: TensorLike
  /** The task losses now. */
  readonly losses: TensorLike
  /** The task losses at the start of training. */
  readonly initialLosses: TensorLike
}

/** Options of {@link gradNormWeights}. */
export interface GradNormOptions {
  /** How strongly to favour tasks that are training slowly (default 1.5; 0 equalises the gradient norms). */
  readonly alpha?: number
  /** The step size of the weights (default 0.025). */
  readonly rate?: number
}

/** The outcome of one GradNorm update. */
export interface GradNormUpdate {
  /** The new weights, renormalised to sum to the number of tasks. */
  readonly weights: Tensor
  /** The target norm of each task's weighted gradient, G_avg r_t^alpha. */
  readonly targets: Tensor
  /** The GradNorm loss, the sum of the absolute gaps of the weighted norms to their targets. */
  readonly loss: number
}

/**
 * One GradNorm update of the task weights (Chen et al., 2018): the weighted gradient norm of task t is G_t = w_t n_t,
 * and its target is the mean norm times r_t^alpha, where r_t is the task's relative inverse training rate (its loss
 * over its initial loss, relative to the average). The weights step down the gradient of the sum of |G_t - target_t|,
 * which is n_t sign(G_t - target_t) for the weights (the targets held constant), are kept positive and rescaled to sum
 * to the number of tasks.
 *
 * @param state - The weights, the unweighted gradient norms, the losses now and at the start.
 * @param options - alpha and the step size.
 * @returns The new weights, the targets and the GradNorm loss.
 * @throws OmaiError with code `value` when the vectors differ in length.
 * @concept multi-task-learning
 * @index function GradNorm: steer the task weights so the gradient norms follow their targets.
 * @example
 * ```ts
 * import { gradNormWeights } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * // Task 1's gradient is ten times larger and both train at the same rate: its weight falls, the other's rises.
 * const r = gradNormWeights({ weights: [1, 1], gradNorms: [10, 1], losses: [1, 1], initialLosses: [1, 1] })
 * toArray(r.weights).map((v) => Math.round(v * 1e6) / 1e6) // => [0.84507, 1.15493]
 * ```
 */
export function gradNormWeights(state: GradNormState, options: GradNormOptions = {}): GradNormUpdate {
  const alpha = options.alpha ?? 1.5
  const rate = options.rate ?? 0.025
  const [w, n, L, L0] = [state.weights, state.gradNorms, state.losses, state.initialLosses].map(
    (v) => asTensor(v, 'float64') as Value,
  ) as [Value, Value, Value, Value]
  const T = w.shape[0] ?? 0
  if ([n, L, L0].some((v) => v.shape[0] !== T))
    throw new OmaiError('value', 'gradNormWeights: vectors differ in length')
  const norms = mul(w, n)
  const rel = div(L, L0)
  const targets = mul(mean(norms), pow(div(rel, mean(rel)), alpha))
  const step = sub(w, mul(mul(n, sign(sub(norms, targets))), rate))
  const kept = maximum(step, 1e-8)
  return {
    weights: mul(div(kept, sum(kept)), T) as Tensor,
    targets: targets as Tensor,
    loss: item(sum(abs(sub(norms, targets)))),
  }
}
