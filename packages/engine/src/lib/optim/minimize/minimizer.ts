/**
 * The bridge between gradient transformations and minimisation: `minimizer` turns an optax-style transformation into an
 * `Algorithm` that evaluates an objective and its gradient at each step, and `minimize` is the scipy-style front end
 * that runs either a transformation or a named method (BFGS by default) on any parameter tree.
 */

import { valueAndGrad } from '../../autodiff/index.ts'
import type { Json } from '../../base/index.ts'
import { item, type Tensor, treePaths, type Value } from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  runAlgorithm,
  type Stepped,
  stepChannel,
  stepChannels,
  toleranceStop,
  valueTypes,
} from '../../trace/index.ts'
import { applyUpdates, type GradientTransformation, globalNorm, type ParamTree } from '../transform.ts'
import type { MinimizeMethod, MinimizeResult, Objective, Parameters } from './objective.ts'
import { type BfgsOptions, bfgs } from './quasi-newton.ts'

/** What a {@link minimizer} run writes at each step. A leaf of the parameters is named by its path (`params.w`). */
export interface MinimizerChannels {
  readonly loss: RealSteps
  readonly gradNorm: RealSteps
  readonly 'params.*': Stepped<readonly Readonly<Record<string, Tensor<'float64'>>>[]>
  readonly 'grad.*': Stepped<readonly Readonly<Record<string, Tensor<'float64'>>>[]>
}

/**
 * The channels of a {@link minimizer} run, for `observedRun`.
 *
 * @example
 * ```ts
 * import { minimizer, minimizerChannels, sgd } from 'omai-engine/optim'
 * import { square, sum, tensor } from 'omai-engine/tensor'
 * import { observedRun } from 'omai-engine/trace'
 * const alg = minimizer((x) => sum(square(x as never)), tensor([3]), sgd({ learningRate: 0.25 }))
 * observedRun(alg, minimizerChannels, { loss: true }, { maxSteps: 2 }).observed.loss.values.data[0] // => 9
 * ```
 */
export const minimizerChannels: ChannelTable<MinimizerChannels> = {
  loss: stepChannels.real('the objective value', 'lower'),
  gradNorm: stepChannels.real('the global Euclidean norm of the gradient over all leaves', 'lower'),
  'params.*': stepChannel('each parameter leaf, by its path', valueTypes.map(valueTypes.float64(['...']))),
  'grad.*': stepChannel('the gradient of each leaf, by its path', valueTypes.map(valueTypes.float64(['...']))),
}

/** The state of a {@link minimizer} run. */
export interface MinimizerState {
  readonly params: ParamTree
  readonly optState: unknown
  readonly value: number
  readonly grad: ParamTree
  readonly gradNorm: number
}

/** Options of {@link minimizer} and {@link minimize}. */
export interface MinimizerOptions {
  /** Stop with status `converged` once the gradient norm falls below this. */
  readonly gradTol?: number
}

/**
 * A gradient transformation driving an objective, as an {@link Algorithm}: each step evaluates the objective and its
 * gradient (reverse mode) at the current parameters and applies the transformation's updates. Records the objective,
 * the gradient norm and (by policy) the parameters and gradients.
 *
 * @param f - The objective, a function of a parameter tree returning a scalar.
 * @param params - Initial parameters.
 * @param transformation - The optimiser.
 * @param options - Stopping tolerance.
 * @returns The algorithm.
 * @concept optimisers
 * @index algorithm Turn a gradient transformation into a steppable minimising Algorithm.
 * @example
 * ```ts
 * import { minimizer, sgd } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { square, sum, tensor } from 'omai-engine/tensor'
 * const alg = minimizer((x) => sum(square(x as never)), tensor([3]), sgd({ learningRate: 0.25 }))
 * runAlgorithm(alg, { maxSteps: 100 }).state.value < 1e-20 // => true
 * ```
 */
export function minimizer(
  f: (params: ParamTree) => Value,
  params: ParamTree,
  transformation: GradientTransformation,
  options: MinimizerOptions = {},
): Algorithm<MinimizerState, keyof MinimizerChannels> {
  const vg = valueAndGrad(f)
  const evaluate = (p: ParamTree, optState: unknown): MinimizerState => {
    const { value, grad } = vg(p)
    return { params: p, optState, value: item(value), grad, gradNorm: item(globalNorm(grad)) }
  }
  const tol = options.gradTol ?? 0
  // One channel per leaf, under the names the observation gives them.
  const tensors: Record<string, { role: 'param' | 'grad'; description: string; shape: readonly number[] }> = {}
  for (const [path, v] of Object.entries(treePaths(params))) {
    tensors[`params.${path}`] = { role: 'param', description: `the parameter ${path}`, shape: v.shape }
    tensors[`grad.${path}`] = { role: 'grad', description: `the gradient of ${path}`, shape: v.shape }
  }
  return {
    name: 'minimizer',
    config: { transformation: transformation.name, gradTol: tol } as Json,
    schema: channels({
      metrics: {
        loss: { description: 'objective value', direction: 'lower', quantity: 'objective' },
        gradNorm: {
          description: 'global Euclidean norm of the gradient over all leaves (what `gradTol` is compared with)',
          direction: 'lower',
          quantity: 'stationarity',
        },
      },
      tensors,
    }),
    init: () => evaluate(params, transformation.init(params)),
    step: (s) => {
      const { updates, state } = transformation.update(s.grad, s.optState, s.params)
      return evaluate(applyUpdates(s.params, updates), state)
    },
    done: (s) => (!Number.isFinite(s.value) ? 'diverged' : s.gradNorm <= tol ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('gradient norm below tolerance', s.gradNorm, tol)
        : status === 'diverged'
          ? `non-finite objective (${s.value})`
          : undefined,
    observe: (s): ObservationOf<MinimizerChannels> => {
      const tensors: Record<string, { role: 'param' | 'grad'; value: Value }> = {}
      for (const [path, v] of Object.entries(treePaths(s.params)))
        tensors[`params.${path}`] = { role: 'param', value: v }
      for (const [path, v] of Object.entries(treePaths(s.grad))) tensors[`grad.${path}`] = { role: 'grad', value: v }
      return { metrics: { loss: s.value, gradNorm: s.gradNorm }, tensors }
    },
  }
}

/** Options of {@link minimize} with a gradient transformation. */
export interface TransformationMinimizeOptions
  extends MinimizerOptions,
    Partial<Omit<RunOptions, 'maxSteps' | 'start'>> {
  readonly method?: GradientTransformation
  /** Steps to take (default 1000); `maxIterations` is accepted as a synonym. */
  readonly maxSteps?: number
  readonly maxIterations?: number
}

function isTransformation(m: unknown): m is GradientTransformation {
  return typeof m === 'object' && m !== null && 'update' in m && 'init' in m
}

/**
 * Minimise an objective, scipy-style. The method is a function value: a vector method such as `bfgs`, `lbfgs`,
 * `newtonCg` or `nelderMead` (called as `method(f, x0, options)` with the remaining options), or a gradient
 * transformation such as `adam({ learningRate: 0.01 })`, run for up to `maxSteps` steps or until the gradient norm
 * falls below `gradTol`. Without a method, BFGS runs (scipy's default for unconstrained problems).
 *
 * @param f - The objective.
 * @param x0 - Initial parameters (any tree, or anything tensor-like for vector methods).
 * @param options - The method and its options, and the run options (tracer, policy, seed).
 * @returns The result.
 * @index function Minimise an objective scipy-style with a method chosen by value.
 * @example
 * ```ts
 * import { minimize, sgd } from 'omai-engine/optim'
 * import { square, sub, sum, tensor, toArray } from 'omai-engine/tensor'
 * const r = minimize((x) => sum(square(sub(x as never, 2))), tensor([0, 5]), { method: sgd({ learningRate: 0.4 }), maxSteps: 200, gradTol: 1e-10 })
 * r.converged // => true
 * ```
 */
export function minimize<O extends object>(
  f: Objective,
  x0: Parameters,
  options: O & { readonly method: MinimizeMethod<O> },
): MinimizeResult
export function minimize(f: Objective, x0: ParamTree, options?: TransformationMinimizeOptions): MinimizeResult
export function minimize(f: Objective, x0: Parameters, options: object = {}): MinimizeResult {
  const { method, ...rest } = options as { readonly method?: unknown }
  if (typeof method === 'function') return (method as MinimizeMethod<object>)(f, x0, rest)
  if (!isTransformation(method)) {
    const { maxSteps, ...others } = rest as TransformationMinimizeOptions
    return bfgs(f, x0, {
      ...(others as BfgsOptions),
      ...(maxSteps === undefined || others.maxIterations !== undefined ? {} : { maxIterations: maxSteps }),
    })
  }
  const transformation = method
  const { gradTol, maxSteps, maxIterations, ...run } = rest as TransformationMinimizeOptions
  const result = runAlgorithm(minimizer(f, x0, transformation, gradTol === undefined ? {} : { gradTol }), {
    ...run,
    maxSteps: maxSteps ?? maxIterations ?? 1000,
  })
  const s = result.state
  return {
    x: s.params,
    fun: s.value,
    grad: s.grad,
    gradNorm: s.gradNorm,
    steps: result.steps,
    nfev: result.steps + 1,
    ngev: result.steps + 1,
    nhev: 0,
    status: result.status,
    converged: result.status === 'converged',
    message:
      result.status === 'converged'
        ? 'gradient norm below tolerance'
        : result.status === 'completed'
          ? 'maximum number of steps reached'
          : `stopped: ${result.status}`,
  }
}
