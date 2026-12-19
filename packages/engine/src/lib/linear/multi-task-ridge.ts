/**
 * Soft parameter sharing for regression over several tasks (Evgeniou and Pontil, 2004): task t has coefficients
 * w_t = w_0 + v_t, a shared part and a deviation, and the fit minimises the squared errors of all tasks plus
 * lambdaTask / 2 times the sum of ||v_t||^2 plus lambdaShared / 2 times ||w_0||^2. A large lambdaTask pools the tasks
 * into one regression, a small one fits them separately, and in between each task borrows strength from the others.
 * The objective is a smooth quadratic (`multiTaskRidgeProblem`), so the fit takes `solver` from the slot: the closed
 * form eliminates the deviations task by task, which costs one d x d solve per task rather than a solve of size
 * (tasks + 1) d, and any solver of `smoothSolvers` reaches the same coefficients. `multiTaskRidgePath` solves a
 * list of lambdaTask values from one pass over the data.
 */

import { OmaiError } from '../base/index.ts'
import {
  type Chain,
  type LearnData,
  matrixView,
  type NoChannels,
  type ObservableEstimator,
  observable,
  type RegressorAnswers,
  targetVector,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { r2Score } from '../metrics/index.ts'
import { solve } from '../numerics/linalg/index.ts'
import {
  infNorm,
  problemOf,
  type SlotState,
  type Smooth,
  type SmoothProblem,
  type SolverChoice,
  slotted,
  smoothSolvers,
} from '../optim/index.ts'
import { dict, real } from '../space/index.ts'
import {
  add,
  asTensor,
  broadcastTo,
  concat,
  diag,
  einsum,
  eye,
  fromStorage,
  full,
  matmul,
  mean,
  mul,
  reshape,
  sliceAxis,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tile,
  toArray,
  toFlat,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { LINEAR_PREDICT, type LinearPredictChannels, MULTI_TASK_RIDGE_FIT, type SlotFitChannels } from './channels.ts'

/** Rows of several tasks: `task[i]` is the task (any number) of row `i`. */
export interface TaskData extends LearnData {
  readonly task: TensorLike
}

/**
 * Data of several tasks in one table.
 *
 * @param x - Features `[n, d]`, the rows of all tasks.
 * @param y - Targets `[n]`.
 * @param task - The task of each row `[n]`.
 * @returns The data, as `multiTaskRidge` takes it.
 * @concept multi-task-learning
 * @index function Data of several tasks in one table.
 * @example
 * ```ts
 * import { taskData } from 'omai-engine/linear'
 * taskData([[1], [2], [3]], [1, 2, 3], [0, 0, 1]).task // => [0, 0, 1]
 * ```
 */
export function taskData(x: TensorLike, y: TensorLike, task: TensorLike): TaskData {
  return { x, y, task }
}

/** The sufficient statistics of every task's regression, after centring when an intercept is fitted. */
interface TaskDesign {
  readonly tasks: number[]
  readonly d: number
  /** `X_t' X_t` `[T, d, d]`. */
  readonly gram: Tensor
  /** `X_t' y_t` `[T, d]`. */
  readonly moment: Tensor
  /** The sum over tasks of `y_t' y_t`. */
  readonly yy: number
  readonly xMean: Tensor
  readonly yMean: Tensor
}

const designCache = new WeakMap<object, { readonly fitIntercept: boolean; readonly design: TaskDesign }>()

function taskDesign(data: LearnData, fitIntercept: boolean, who: string): TaskDesign {
  const cached = designCache.get(data)
  if (cached?.fitIntercept === fitIntercept) return cached.design
  if (data.y === undefined) throw new OmaiError('value', `${who}: needs targets y`)
  if (data.weights !== undefined) throw new OmaiError('value', `${who}: sample weights are not supported`)
  const task = (data as Partial<TaskData>).task
  if (task === undefined) throw new OmaiError('value', `${who}: needs the task of every row (use taskData)`)
  const m = matrixView(data.x, who)
  const y = targetVector(data.y, who, m.n)
  const ids = Array.from(toFlat(asTensor(task)))
  if (ids.length !== m.n) throw new OmaiError('shape', `${who}: ${ids.length} task labels for ${m.n} rows`)
  const tasks = [...new Set(ids)].sort((a, b) => a - b)
  const x = fromStorage(m.data, [m.n, m.d], 'float64')
  const yt = fromStorage(y, [m.n], 'float64')
  const parts = tasks.map((id) => {
    const rows = ids.flatMap((v, i) => (v === id ? [i] : []))
    const xs = take(x, rows, 0) as Tensor
    const ys = take(yt, rows, 0) as Tensor
    const xBar = fitIntercept ? mean(xs, 0) : zeros([m.d])
    const yBar = fitIntercept ? mean(ys) : zeros([])
    const xc = sub(xs, xBar)
    const yc = sub(ys, yBar)
    return {
      gram: matmul(transpose(xc), xc),
      moment: matmul(transpose(xc), reshape(yc, [-1, 1])),
      yy: sum(mul(yc, yc)),
      xBar,
      yBar,
    }
  })
  const design: TaskDesign = {
    tasks,
    d: m.d,
    gram: stack(parts.map((p) => p.gram)) as Tensor,
    moment: reshape(stack(parts.map((p) => p.moment)), [tasks.length, m.d]) as Tensor,
    yy: Array.from(toFlat(stack(parts.map((p) => p.yy)))).reduce((s, v) => s + v, 0),
    xMean: stack(parts.map((p) => p.xBar)) as Tensor,
    yMean: reshape(stack(parts.map((p) => p.yBar)), [-1]) as Tensor,
  }
  designCache.set(data, { fitIntercept, design })
  return design
}

function checkLambdas(lambdaTask: number, lambdaShared: number, who: string): void {
  if (!(Number.isFinite(lambdaTask) && lambdaTask > 0) || !(Number.isFinite(lambdaShared) && lambdaShared > 0)) {
    throw new OmaiError('value', `${who}: lambdaTask and lambdaShared must be positive and finite`)
  }
}

/** The shared coefficients and the deviation of every task. */
interface Solution {
  readonly shared: Value
  /** `[T, d]`. */
  readonly deviations: Value
}

/**
 * The minimiser by elimination: with S_t = (A_t + l1 I)^-1 for A_t = X_t' X_t, the deviation of task t given the shared
 * coefficients is S_t (b_t - A_t w0), and the shared coefficients solve a d x d system that sums over the tasks.
 */
function solveClosed(design: TaskDesign, lambdaTask: number, lambdaShared: number): Solution {
  const { d, gram, moment } = design
  const t = design.tasks.length
  const id = eye(d)
  const rhs = concat([broadcastTo(id, [t, d, d]), reshape(moment, [t, d, 1])], 2)
  const sol = solve(add(gram, mul(id, lambdaTask)), rhs)
  const s = sliceAxis(sol, 2, 0, d)
  const sb = reshape(sliceAxis(sol, 2, d, d + 1), [t, d])
  const lhs = add(mul(id, t * lambdaTask + lambdaShared), mul(sum(s, 0), -lambdaTask * lambdaTask))
  const w0 = reshape(solve(lhs, reshape(mul(sum(sb, 0), lambdaTask), [d, 1])), [d])
  const sw = reshape(matmul(s, reshape(w0, [d, 1])), [t, d])
  return { shared: w0, deviations: add(sub(sb, w0), mul(sw, lambdaTask)) }
}

function smoothOf(design: TaskDesign, lambdaTask: number, lambdaShared: number): Smooth {
  const { d, gram, moment, yy } = design
  const t = design.tasks.length
  const unknowns = (t + 1) * d
  const split = (x: ArrayLike<number>): { w0: Value; v: Value; w: Value } => {
    const theta = reshape(fromStorage(Float64Array.from(x), [unknowns], 'float64'), [t + 1, d])
    const w0 = sliceAxis(theta, 0, 0, 1)
    const v = sliceAxis(theta, 0, 1, t + 1)
    return { w0, v, w: add(v, w0) }
  }
  const gramTimes = (w: Value): Value => reshape(matmul(gram, reshape(w, [t, d, 1])), [t, d])
  // The Hessian is P' blockdiag(A_t) P + diag(lambdaShared, lambdaTask, ..., lambdaTask), P mapping (w0, v) to the w_t.
  const stackedIdentity = tile(eye(d), [t, 1])
  const selector = concat([stackedIdentity, eye(t * d)], 1)
  const blocks = reshape(einsum('tij,ts->tisj', gram, eye(t)), [t * d, t * d])
  const penalty = diag(concat([full([d], lambdaShared), full([t * d], lambdaTask)]))
  const hessian = Float64Array.from(
    toFlat(add(matmul(transpose(selector), matmul(blocks, selector)), penalty) as Tensor),
  )
  return {
    value: (x) => {
      const { w0, v, w } = split(x)
      const fit = sum(mul(w, sub(mul(gramTimes(w), 0.5), moment)))
      const ridge = add(mul(sum(mul(v, v)), lambdaTask / 2), mul(sum(mul(w0, w0)), lambdaShared / 2))
      return Array.from(toFlat(add(add(fit, ridge), yy / 2)))[0] ?? Number.NaN
    },
    gradient: (x) => {
      const { w0, v, w } = split(x)
      const residual = sub(gramTimes(w), moment)
      const gv = add(residual, mul(v, lambdaTask))
      const g0 = add(sum(residual, 0, true), mul(w0, lambdaShared))
      return Float64Array.from(toFlat(concat([reshape(g0, [d]), reshape(gv, [t * d])]) as Tensor))
    },
    hessian: () => hessian,
  }
}

/** The hyperparameters of {@link multiTaskRidge}. */
export interface MultiTaskRidgeHyper {
  /** The penalty on the deviations of the tasks from the shared coefficients (default 1): large pools the tasks. */
  readonly lambdaTask: number
  /** The penalty on the shared coefficients (default 1); small leaves them nearly unpenalised. */
  readonly lambdaShared: number
  /** Whether each task has its own unpenalised intercept (default true). */
  readonly fitIntercept: boolean
  /** `'closed-form'` (default) or a value of `smoothSolvers.space`. */
  readonly solver: SolverChoice
  readonly tol: number
  readonly maxIterations: number
}

/** The state of {@link multiTaskRidge}: the solver's and the unknowns reached, the shared coefficients then each deviation. */
export type MultiTaskRidgeState = SlotState & {
  readonly theta: number[]
  readonly objective: number
  readonly gradient: number
}

/** The fitted parameters of {@link multiTaskRidge}: plain JSON. */
export type MultiTaskRidgeParams = {
  /** The tasks, sorted: the order of the rows of `coef`, `deviations` and `intercepts`. */
  readonly tasks: number[]
  /** The shared coefficients `[d]`. */
  readonly shared: number[]
  /** The deviations `[T][d]`. */
  readonly deviations: number[][]
  /** The coefficients of each task, shared plus deviation, `[T][d]`. */
  readonly coef: number[][]
  /** The intercept of each task `[T]`. */
  readonly intercepts: number[]
  /** The mean intercept, used for a task not seen in training. */
  readonly sharedIntercept: number
  readonly nFeaturesIn: number
}

/** What a fitted multi-task ridge offers. */
export interface MultiTaskRidgeVerbs {
  readonly nFeaturesIn: number
  readonly tasks: readonly number[]
  /** Predictions `[m]`: with `task` (one id or one per row) each row by its task's coefficients, without it by the shared ones. */
  readonly predict: (x: TensorLike, task?: TensorLike) => Tensor
  /** The R^2 over all rows, by each row's task when the data carry one. */
  readonly score: (data: LearnData) => number
}

const MULTI_TASK_RIDGE_DEFAULTS: MultiTaskRidgeHyper = {
  lambdaTask: 1,
  lambdaShared: 1,
  fitIntercept: true,
  solver: 'closed-form',
  tol: 1e-9,
  maxIterations: 200,
}

/**
 * The objective of the soft-sharing multi-task ridge as a smooth problem for the solver slot: the unknowns are the shared
 * coefficients then the deviation of each task (tasks in increasing order), starting at zero, and the objective is
 * `1/2 sum_t |y_t - X_t (w0 + v_t)|^2 + lambdaTask/2 sum_t |v_t|^2 + lambdaShared/2 |w0|^2` on the data centred by task
 * when an intercept is fitted.
 *
 * @param data - Rows, targets and tasks (see {@link taskData}).
 * @param options - `lambdaTask`, `lambdaShared` and `fitIntercept` (as in {@link multiTaskRidge}).
 * @returns The problem; its minimiser is the solution of {@link multiTaskRidge}.
 * @throws OmaiError with code `value` for non-positive penalties or data without targets or tasks.
 * @concept multi-task-learning
 * @index function Soft-sharing multi-task ridge as a smooth problem.
 * @example
 * ```ts
 * import { multiTaskRidgeProblem, taskData } from 'omai-engine/linear'
 * const data = taskData([[1], [2], [1], [2]], [1, 2, 2, 4], [0, 0, 1, 1])
 * multiTaskRidgeProblem(data).x0.length // => 3
 * ```
 */
export function multiTaskRidgeProblem(
  data: LearnData,
  options: Partial<Pick<MultiTaskRidgeHyper, 'lambdaTask' | 'lambdaShared' | 'fitIntercept'>> = {},
): SmoothProblem {
  const h = { ...MULTI_TASK_RIDGE_DEFAULTS, ...options }
  checkLambdas(h.lambdaTask, h.lambdaShared, 'multiTaskRidgeProblem')
  const design = taskDesign(data, h.fitIntercept, 'multiTaskRidgeProblem')
  return problemOf(smoothOf(design, h.lambdaTask, h.lambdaShared), zeros([(design.tasks.length + 1) * design.d]).data)
}

function paramsOf(design: TaskDesign, shared: Value, deviations: Value): MultiTaskRidgeParams {
  const t = design.tasks.length
  const coef = add(deviations, shared)
  const intercepts = sub(design.yMean, sum(mul(design.xMean, coef), -1))
  const b = Array.from(toFlat(intercepts))
  return {
    tasks: design.tasks,
    shared: Array.from(toFlat(shared)),
    deviations: toArray(deviations) as number[][],
    coef: toArray(coef) as number[][],
    intercepts: b,
    sharedIntercept: b.reduce((s, v) => s + v, 0) / Math.max(1, t),
    nFeaturesIn: design.d,
  }
}

/**
 * The query chain of multi-task ridge. The options of a query are the task of each row (one label is every row's); with
 * none, the shared coefficients answer.
 */
function taskChain(p: MultiTaskRidgeParams, who: string): Chain<RegressorAnswers, LinearPredictChannels, TensorLike> {
  const d = p.nFeaturesIn
  const coef = fromStorage(Float64Array.from(p.coef.flat()), [p.tasks.length, d], 'float64')
  const intercepts = fromStorage(Float64Array.from(p.intercepts), [p.tasks.length], 'float64')
  const shared = fromStorage(Float64Array.from(p.shared), [d], 'float64')
  const position = new Map(p.tasks.map((id, i) => [id, i]))
  return (x, step, task) => {
    const rows = step('design', () => {
      const m = matrixView(x, who, { nFeatures: d })
      return fromStorage(m.data, [m.n, d], 'float64') as Tensor<'float64'>
    })
    /** The row of the coefficients each query reads, or nothing for the shared ones. */
    const tasks = step('tasks', (): number[] | undefined => {
      if (task === undefined) return undefined
      const n = rows().shape[0] ?? 0
      const ids = Array.from(toFlat(asTensor(task)))
      const each = ids.length === 1 ? Array.from({ length: n }, () => ids[0] ?? 0) : ids
      if (each.length !== n) throw new OmaiError('shape', `${who}: ${each.length} task labels for ${n} rows`)
      return each.map((id) => {
        const i = position.get(id)
        if (i === undefined) throw new OmaiError('value', `${who}: task ${id} was not seen in training`)
        return i
      })
    })
    const score = step('predicted', (): Tensor<'float64'> => {
      const at = tasks()
      if (at === undefined) {
        const n = rows().shape[0] ?? 0
        return reshape(add(matmul(rows(), reshape(shared, [d, 1])), p.sharedIntercept), [n]) as Tensor<'float64'>
      }
      return add(sum(mul(rows(), take(coef, at, 0)), -1), take(intercepts, at, 0)) as Tensor<'float64'>
    })
    return {
      answers: { predicted: score },
      channels: {
        'query/score': score,
        'query/contributions': step('query/contributions', () => {
          const at = tasks()
          return mul(rows(), at === undefined ? shared : take(coef, at, 0)) as Tensor<'float64'>
        }),
      },
    }
  }
}

/**
 * Soft-sharing multi-task ridge regression (Evgeniou and Pontil, 2004): each task's coefficients are a shared part plus a
 * penalised deviation, `w_t = w_0 + v_t`. As `lambdaTask` grows the tasks are pooled into one regression with
 * penalty `lambdaShared`; as it falls to zero each task is fitted alone. With `lambdaTask` the ratio of the noise
 * variance to the variance of the slopes, the fit is the best linear unbiased prediction of the random-slope mixed
 * model (`mixedModel`). The default solver is the closed form; any of `smoothSolvers` reaches the same coefficients.
 *
 * @param hyper - `lambdaTask`, `lambdaShared`, `fitIntercept`, `solver`, `tol`, `maxIterations`.
 * @returns The estimator; fit it on {@link taskData}.
 * @throws OmaiError with code `value` for non-positive penalties, weights, or data without targets or tasks.
 * @concept multi-task-learning
 * @index estimator Soft-sharing multi-task ridge: shared coefficients plus penalised per-task deviations.
 * @example
 * ```ts
 * import { multiTaskRidge, taskData } from 'omai-engine/linear'
 * // Two tasks with slopes 1 and 3: a small lambdaTask fits them apart.
 * const data = taskData([[1], [2], [3], [1], [2], [3]], [1, 2, 3, 3, 6, 9], [0, 0, 0, 1, 1, 1])
 * const fit = multiTaskRidge({ lambdaTask: 1e-6, lambdaShared: 1e-6 }).fit(data)
 * fit.params.coef.map(([w]) => Math.round(w ?? 0)) // => [1, 3]
 * ```
 */
export function multiTaskRidge(
  hyper: Partial<MultiTaskRidgeHyper> = {},
): ObservableEstimator<
  MultiTaskRidgeHyper,
  MultiTaskRidgeState,
  MultiTaskRidgeParams,
  MultiTaskRidgeVerbs,
  never,
  RegressorAnswers,
  SlotFitChannels,
  LinearPredictChannels,
  NoChannels,
  NoChannels,
  TensorLike
> {
  checkOptions('multi-task-ridge', hyper, {
    lambdaTask: 'number',
    lambdaShared: 'number',
    fitIntercept: 'boolean',
    solver: 'any',
    tol: 'number',
    maxIterations: 'number',
  })
  const who = 'multiTaskRidge'
  return observable<
    MultiTaskRidgeHyper,
    MultiTaskRidgeState,
    MultiTaskRidgeParams,
    MultiTaskRidgeVerbs,
    never,
    RegressorAnswers,
    SlotFitChannels,
    LinearPredictChannels,
    NoChannels,
    NoChannels,
    TensorLike
  >(
    {
      name: 'multi-task-ridge',
      kind: 'regressor',
      defaults: MULTI_TASK_RIDGE_DEFAULTS,
      hyperSpace: (h) =>
        dict({
          lambdaTask: real(1e-8, Math.max(1e8, h.lambdaTask), {
            log: true,
            default: h.lambdaTask,
            label: 'task penalty',
          }),
          lambdaShared: real(1e-10, Math.max(1e10, h.lambdaShared), {
            log: true,
            default: h.lambdaShared,
            label: 'shared penalty',
          }),
          ...(h.solver === 'closed-form' ? {} : { solver: smoothSolvers.space }),
        }),
      algorithm: (data, h, key) => {
        checkLambdas(h.lambdaTask, h.lambdaShared, who)
        const design = taskDesign(data, h.fitIntercept, who)
        const smooth = smoothOf(design, h.lambdaTask, h.lambdaShared)
        const unknowns = (design.tasks.length + 1) * design.d
        return slotted<MultiTaskRidgeState>({
          name: 'multi-task-ridge',
          config: { lambdaTask: h.lambdaTask, lambdaShared: h.lambdaShared, fitIntercept: h.fitIntercept },
          schema: {
            metrics: {
              objective: { description: 'the multi-task ridge objective', direction: 'lower', quantity: 'objective' },
              gradient: { description: 'the largest gradient entry', direction: 'lower', quantity: 'stationarity' },
            },
            tensors: {},
          },
          problem: problemOf(smooth, zeros([unknowns]).data),
          smooth,
          solver: h.solver,
          direct: () => {
            const s = solveClosed(design, h.lambdaTask, h.lambdaShared)
            return toFlat(concat([reshape(s.shared, [design.d]), reshape(s.deviations, [-1])]) as Tensor)
          },
          key,
          tol: h.tol,
          view: (r) => ({ theta: Array.from(r.x), objective: r.value, gradient: infNorm(r.grad) }),
          observe: (s) => ({ metrics: { objective: s.objective, gradient: s.gradient } }),
        })
      },
      maxSteps: (h) => (h.solver === 'closed-form' ? 1 : h.maxIterations),
      params: (s, data, h) => {
        const design = taskDesign(data, h.fitIntercept, who)
        const theta = reshape(fromStorage(Float64Array.from(s.theta), [s.theta.length], 'float64'), [
          design.tasks.length + 1,
          design.d,
        ])
        return paramsOf(
          design,
          reshape(sliceAxis(theta, 0, 0, 1), [design.d]),
          sliceAxis(theta, 0, 1, design.tasks.length + 1),
        )
      },
      channels: { fit: MULTI_TASK_RIDGE_FIT, predict: LINEAR_PREDICT },
      chain: (p) => taskChain(p, who),
      verbs: (p, _h, chain) => {
        const predict = (x: TensorLike, task?: TensorLike): Tensor => chain(x, task).answers.predicted()
        return {
          nFeaturesIn: p.nFeaturesIn,
          tasks: p.tasks,
          predict,
          score: (data) => {
            const task = (data as Partial<TaskData>).task
            return r2Score(data.y ?? [], predict(data.x, task)).estimate.value
          },
        }
      },
    },
    { ...MULTI_TASK_RIDGE_DEFAULTS, ...hyper },
  )
}

/** The coefficients along a list of task penalties: see {@link multiTaskRidgePath}. */
export interface MultiTaskRidgePath {
  /** The tasks, sorted. */
  readonly tasks: number[]
  /** The task penalties, as given. */
  readonly lambdasTask: number[]
  /** The shared coefficients at each penalty `[L][d]`. */
  readonly shared: number[][]
  /** The deviations at each penalty `[L][T][d]`. */
  readonly deviations: number[][][]
  /** The coefficients of each task at each penalty `[L][T][d]`. */
  readonly coef: number[][][]
  /** The intercepts at each penalty `[L][T]`. */
  readonly intercepts: number[][]
}

/**
 * The coefficients of the multi-task ridge along a list of task penalties, from one pass over the data: at the small end
 * the tasks are fitted separately, at the large end pooled.
 *
 * @param data - Rows, targets and tasks (see {@link taskData}).
 * @param options - The `lambdasTask` to solve, and `lambdaShared` (default 1e-6) and `fitIntercept` (default true).
 * @returns The solution at each penalty.
 * @throws OmaiError with code `value` for non-positive penalties or data without targets or tasks.
 * @concept multi-task-learning
 * @index function Multi-task ridge coefficients along a path of task penalties.
 * @example
 * ```ts
 * import { multiTaskRidgePath, taskData } from 'omai-engine/linear'
 * const data = taskData([[1], [2], [3], [1], [2], [3]], [1, 2, 3, 3, 6, 9], [0, 0, 0, 1, 1, 1])
 * const path = multiTaskRidgePath(data, { lambdasTask: [1e-6, 1e6] })
 * path.coef.map((l) => l.map(([w]) => Math.round(w ?? 0))) // => [[1, 3], [2, 2]]
 * ```
 */
export function multiTaskRidgePath(
  data: LearnData,
  options: {
    readonly lambdasTask: readonly number[]
    readonly lambdaShared?: number
    readonly fitIntercept?: boolean
  },
): MultiTaskRidgePath {
  const shared = options.lambdaShared ?? 1e-6
  const design = taskDesign(data, options.fitIntercept ?? true, 'multiTaskRidgePath')
  const fits = options.lambdasTask.map((l) => {
    checkLambdas(l, shared, 'multiTaskRidgePath')
    const s = solveClosed(design, l, shared)
    return paramsOf(design, s.shared, s.deviations)
  })
  return {
    tasks: design.tasks,
    lambdasTask: [...options.lambdasTask],
    shared: fits.map((f) => f.shared),
    deviations: fits.map((f) => f.deviations),
    coef: fits.map((f) => f.coef),
    intercepts: fits.map((f) => f.intercepts),
  }
}
