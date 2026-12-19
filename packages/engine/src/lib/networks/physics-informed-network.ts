/**
 * Physics-informed neural networks (Raissi, Perdikaris and Karniadakis 2019): a small network stands for the solution
 * of a differential equation and is trained so that the equation's residual vanishes at points inside the domain while
 * the network matches what is known at others, on the boundary or measured. The same fit solves a forward problem (the
 * known values are the conditions) and an inverse one (they are observations, and coefficients of the equation are
 * learned). The remedies for its known difficulties are choices: exact conditions, Fourier features, balancing the two
 * losses, resampling where the residual is large, causal weighting in time, and an L-BFGS finish.
 */

import { jvp, valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError } from '../base/index.ts'
import type { CollocationDerivatives, PdeProblem } from '../dynamics/pde/index.ts'
import { heatProblem } from '../dynamics/pde/index.ts'
import {
  type Chain,
  type ObservableEstimator,
  observable,
  type RegressorAnswers,
} from '../estimator/bases/observable.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import { matrixView, targetVector } from '../estimator/validation.ts'
import { gradientNormWeights, ntkWeights } from '../losses/index.ts'
import { fourierFeatures } from '../nn/index.ts'
import { applyUpdates, flatObjective, type LbfgsState, lbfgsFlatAlgorithm, optimisers } from '../optim/index.ts'
import { choice, foldIn, type Key, normal, scrambledSobol, uniform } from '../random/index.ts'
import { completeOption, dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  abs,
  add,
  asTensor,
  broadcastTo,
  cast,
  clip,
  cumsum,
  div,
  exp,
  floor,
  fromStorage,
  item,
  linspace,
  matmul,
  maximum,
  mean,
  mul,
  norm,
  oneHot,
  primalOf,
  reshape,
  sin,
  sliceAxis,
  square,
  stack,
  stopGradient,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tanh,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channelSchema,
  divergedIfNotFinite,
  onceChannel,
  onlyWhen,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
  withRole,
} from '../trace/index.ts'

const WHO = 'physicsInformedNetwork'

type F = Tensor<'float64'>

/** Options of {@link physicsInformedAlgorithm}. */
export interface PhysicsInformedOptions {
  /** Widths of the hidden layers (default `[20, 20, 20]`). */
  readonly hidden?: readonly number[]
  /** The nonlinearity (default `tanh`; `sine` suits oscillating solutions). */
  readonly activation?: 'tanh' | 'sine'
  /** Random Fourier features of the inputs: how many, and the standard deviation of their frequencies. */
  readonly fourier?: { readonly features: number; readonly scale: number } | null
  /** `soft` penalises the conditions; `hard` builds them in as `lift + envelope * network` (default `soft`). */
  readonly constraint?: 'soft' | 'hard'
  /** Collocation points, where the equation is enforced (default 256). */
  readonly points?: number
  /**
   * `sobol` (default) spreads the points evenly and `uniform` draws them at random, both fixed at the start;
   * `adaptive` redraws them where the residual is large. Random points leave gaps, in which a network with Fourier
   * features can satisfy the equation at every point and be wrong between them.
   */
  readonly sampling?: 'uniform' | 'sobol' | 'adaptive'
  /** Steps between redrawings under `adaptive` (default 200). */
  readonly resampleEvery?: number
  /**
   * How the two losses are weighted against each other: fixed, by gradient norms (Wang et al. 2021) or by
   * tangent-kernel traces (Wang et al. 2022). Gradient norms can weight conditions that are easy to meet so heavily
   * that the equation is neglected; the recorded `dataWeight` shows it.
   */
  readonly balance?: 'none' | 'gradient' | 'ntk'
  /** Steps between weight updates (default 100). */
  readonly balanceEvery?: number
  /** The weight of the known values against the equation, at the start (default 1). */
  readonly dataWeight?: number
  /** Causal weighting in time (Wang et al. 2022): how hard later times wait for earlier ones (default 0, off). */
  readonly causal?: number
  /** Adam steps (default 2000). */
  readonly steps?: number
  /** L-BFGS iterations after the gradient steps, on the points and weights as they then are (default 0). */
  readonly polish?: number
  /** An `optimisers` option for the gradient steps (default Adam with torch's settings). */
  readonly optimiser?: SpaceValue
  readonly learningRate?: number
  /** Names of the equation's coefficients to learn from the data (the inverse problem). */
  readonly learn?: readonly string[]
  /** Starting values of the learned coefficients (default 0). */
  readonly initial?: Readonly<Record<string, number>>
}

type Settings = Required<PhysicsInformedOptions>

const DEFAULTS: Settings = {
  hidden: [20, 20, 20],
  activation: 'tanh',
  fourier: null,
  constraint: 'soft',
  points: 256,
  sampling: 'sobol',
  resampleEvery: 200,
  balance: 'none',
  balanceEvery: 100,
  dataWeight: 1,
  causal: 0,
  steps: 2000,
  polish: 0,
  optimiser: { kind: 'adam' },
  learningRate: 0.005,
  learn: [],
  initial: {},
}

/** How many bins of time the causal weights are taken over. */
const BINS = 16

interface Layer {
  readonly w: Tensor
  readonly b: Tensor
}

/** What is trained: the layers, and the learned coefficients in the order of `learn`. */
interface Net {
  readonly layers: readonly Layer[]
  readonly coefficients: readonly Tensor[]
}

/** The state of {@link physicsInformedAlgorithm}. */
export interface PhysicsInformedState {
  readonly net: Net
  /** The Fourier frequencies, fixed at the start; no columns without them. */
  readonly frequencies: Tensor
  readonly optimiser: unknown
  /** The L-BFGS run of the finishing phase. */
  readonly lbfgs: LbfgsState | null
  /** The collocation points `[points, d]`. */
  readonly points: Tensor
  /** The weights of the equation's loss and of the data's. */
  readonly weights: readonly number[]
  /** The weight of each bin of time under causal weighting; empty without it. */
  readonly causalWeights: Tensor
  readonly residualLoss: number
  readonly dataLoss: number
  readonly gradNorm: number
  /** The relative root-mean-square error against the problem's solution, on the grid. */
  readonly error: number
  /** The network on the grid of the domain. */
  readonly field: Tensor
  readonly iteration: number
}

/** What {@link physicsInformedAlgorithm} writes. */
export interface PhysicsInformedChannels {
  readonly loss: RealSteps
  readonly residualLoss: RealSteps
  readonly dataLoss: RealSteps
  readonly gradNorm: RealSteps
  readonly error: RealSteps
  readonly dataWeight: RealSteps
  readonly field: TensorSteps<'float64'>
  readonly points: TensorSteps<'float64'>
  readonly coefficients: TensorSteps<'float64'>
  readonly causalWeights: TensorSteps<'float64'>
}

/**
 * The channels of {@link physicsInformedAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { physicsInformedChannels } from 'omai-engine/networks'
 * Object.keys(physicsInformedChannels).length // => 10
 * ```
 */
export const physicsInformedChannels: ChannelTable<PhysicsInformedChannels> = {
  loss: stepChannels.real('the weighted sum of the two losses', 'lower', 'objective'),
  residualLoss: stepChannels.real('mean squared residual of the equation at the collocation points', 'lower'),
  dataLoss: stepChannels.real('mean squared misfit at the known values', 'lower'),
  gradNorm: stepChannels.real('norm of the gradient of the loss', 'lower', 'stationarity'),
  error: stepChannels.real('relative error against the exact solution on the grid', 'lower'),
  dataWeight: stepChannels.real('weight of the data loss over that of the residual'),
  field: stepChannels.float64('the network on the grid of the domain', 'grid'),
  points: withRole('state', stepChannels.float64('the collocation points', 'points', 'coordinates')),
  coefficients: onlyWhen(
    'learn not empty',
    withRole('param', stepChannels.float64('the learned coefficients', 'coefficients')),
  ),
  causalWeights: onlyWhen(
    'causal above 0',
    withRole('state', stepChannels.float64('the causal weight of each bin of time', 'bins')),
  ),
}

/**
 * The grid of the domain on which {@link physicsInformedAlgorithm} records the network: 101 points of an interval, or
 * 41 by 41 of a rectangle with the last coordinate changing fastest.
 *
 * @param problem - The problem.
 * @returns The points `[grid, d]`.
 * @throws OmaiError with code `value` beyond two coordinates.
 * @example
 * ```ts
 * import { heatProblem } from 'omai-engine/dynamics/pde'
 * import { evaluationGrid } from 'omai-engine/networks'
 * evaluationGrid(heatProblem()).shape // => [1681, 2]
 * ```
 */
export function evaluationGrid(problem: PdeProblem): Tensor<'float64'> {
  const along = (i: number, n: number): F => linspace(...(problem.domain[i] as readonly [number, number]), n) as F
  if (problem.domain.length === 1) return reshape(along(0, 101), [101, 1]) as F
  if (problem.domain.length !== 2) throw new OmaiError('value', `${WHO}: problems of one or two coordinates only`)
  const first = broadcastTo(reshape(along(0, 41), [41, 1]), [41, 41])
  const last = broadcastTo(reshape(along(1, 41), [1, 41]), [41, 41])
  return stack([reshape(first, [-1]), reshape(last, [-1])], 1) as F
}

/** The corner and the widths of the domain. */
function box(problem: PdeProblem): { low: F; width: F } {
  const bounds = tensor(problem.domain.map((b) => [...b])) as F
  const low = reshape(sliceAxis(bounds, 1, 0, 1), [-1]) as F
  return { low, width: sub(reshape(sliceAxis(bounds, 1, 1, 2), [-1]), low) as F }
}

/** The inputs of the network's first layer. */
function inputs(problem: PdeProblem, frequencies: Tensor, x: Value): Value {
  const { low, width } = box(problem)
  const h = problem.embed?.(x) ?? (sub(mul(div(sub(x, low), width), 2), 1) as Value)
  return frequencies.shape[1] === 0 ? h : fourierFeatures(h, frequencies)
}

/** The network as a field on the domain: points `[n, d]` to values `[n]`. */
function field(problem: PdeProblem, s: Settings, net: Net, frequencies: Tensor): (x: Value) => Value {
  return (x) => {
    let h = inputs(problem, frequencies, x)
    net.layers.forEach(({ w, b }, i) => {
      h = add(matmul(h, w), b)
      if (i < net.layers.length - 1) h = s.activation === 'sine' ? sin(h) : tanh(h)
    })
    const u = reshape(h, [x.shape[0] as number])
    return s.constraint === 'hard' ? add(problem.lift(x), mul(problem.envelope(x), u)) : u
  }
}

/** The derivative of a field along one coordinate at points `[n, d]`, as `[n]`. */
function slope(u: (x: Value) => Value, x: Value, along: number): Value {
  const n = x.shape[0] as number
  const direction = broadcastTo(oneHot(cast(tensor([along]), 'int32'), x.shape[1] as number), [n, x.shape[1] as number])
  return jvp(u, x, direction).tangent
}

/** The field and the derivatives the equation takes, by forward mode along one coordinate at a time. */
function derivatives(u: (x: Value) => Value, problem: PdeProblem, x: Value): CollocationDerivatives {
  const n = x.shape[0] as number
  const d = x.shape[1] as number
  const along = problem.domain.map((_, i) => {
    const direction = broadcastTo(oneHot(cast(tensor([i]), 'int32'), d), [n, d])
    const slope = (v: Value): Value => jvp(u, v, direction).tangent
    if (problem.orders[i] !== 2) return { first: slope(x), second: zeros([n]) as Value }
    const both = jvp(slope, x, direction)
    return { first: both.out, second: both.tangent }
  })
  const first = along.map((a) => a.first)
  const second = along.map((a) => a.second)
  const curvature = stack(second, 1)
  return { u: u(x), grad: stack(first, 1), second: curvature, laplacian: sum(curvature, 1) }
}

/** The equation's residual of the network at points. */
function residual(problem: PdeProblem, s: Settings, net: Net, frequencies: Tensor, x: Value): Value {
  const coefficients: Record<string, Value> = {}
  for (const [name, value] of Object.entries(problem.coefficients)) {
    const at = s.learn.indexOf(name)
    coefficients[name] = at < 0 ? tensor(value) : (net.coefficients[at] as Value)
  }
  return problem.residual(derivatives(field(problem, s, net, frequencies), problem, x), x, coefficients)
}

/**
 * The mean of the squared residual over bins of time, each weighted by `exp(-epsilon * loss of all earlier bins)`, so
 * that a later time counts only once the earlier ones are solved. The weights carry no gradient.
 */
function causal(problem: PdeProblem, s: Settings, squares: Value, x: Tensor, fixed: Tensor | null) {
  const axis = problem.time as number
  const [lo, hi] = problem.domain[axis] as readonly [number, number]
  const t = reshape(sliceAxis(x, 1, axis, axis + 1), [-1])
  const bin = cast(clip(floor(mul(sub(t, lo), BINS / (hi - lo))), 0, BINS - 1), 'int32')
  const member = oneHot(bin, BINS)
  const count = maximum(sum(member, 0), 1)
  const binned = div(reshape(matmul(transpose(member), reshape(squares, [-1, 1])), [BINS]), count)
  const weights = fixed ?? (exp(mul(stopGradient(sub(cumsum(binned), binned)), -s.causal)) as Tensor)
  return { loss: mean(mul(weights, binned)), weights: primalOf(weights) as Tensor }
}

interface Known {
  readonly x: F
  readonly y: F
}

function read(problem: PdeProblem, data: { readonly x: TensorLike; readonly y: TensorLike }): Known {
  const m = matrixView(data.x, WHO, { nFeatures: problem.domain.length })
  const y = asTensor(targetVector(data.y, WHO, m.n)) as F
  return { x: fromStorage(m.data, [m.n, m.d], 'float64') as F, y }
}

function collocation(problem: PdeProblem, k: Key, n: number, sobol: boolean): F {
  const d = problem.domain.length
  const unit = sobol ? scrambledSobol(k, n, d) : uniform(k, [n, d])
  const { low, width } = box(problem)
  return add(mul(unit, width), low) as F
}

/**
 * Physics-informed training as a traced algorithm: Adam on the weighted sum of the equation's squared residual at the
 * collocation points and the squared misfit at the known values, then optionally L-BFGS. A step records both losses,
 * the gradient's norm, the error against the exact solution and the network on a grid of the domain.
 *
 * @param problem - The differential equation and its domain.
 * @param data - The known values: points `[m, d]` and the solution there `[m]`, from the problem's conditions or
 *   measured.
 * @param options - The network, the sampling and the training.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a coefficient the problem does not have, or causal weighting without time.
 * @concept physics-informed-networks
 * @index algorithm Train a physics-informed network, recording losses, field and collocation points.
 * @example
 * ```ts
 * import { poissonProblem } from 'omai-engine/dynamics/pde'
 * import { physicsInformedAlgorithm } from 'omai-engine/networks'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const problem = poissonProblem()
 * const algorithm = physicsInformedAlgorithm(problem, problem.conditions(), {
 *   hidden: [10, 10],
 *   points: 32,
 *   steps: 300,
 *   learningRate: 0.02,
 *   constraint: 'hard',
 * })
 * runAlgorithm(algorithm, { maxSteps: 300 }).state.error < 0.05 // => true
 * ```
 */
export function physicsInformedAlgorithm(
  problem: PdeProblem,
  data: { readonly x: TensorLike; readonly y: TensorLike },
  options: PhysicsInformedOptions = {},
): Algorithm<PhysicsInformedState, keyof PhysicsInformedChannels> {
  const s: Settings = { ...DEFAULTS, ...options }
  for (const name of s.learn)
    if (!(name in problem.coefficients))
      throw new OmaiError('value', `${WHO}: the ${problem.name} problem has no coefficient ${name}`)
  if (s.causal > 0 && problem.time === undefined)
    throw new OmaiError('value', `${WHO}: causal weighting needs a problem that marches in time`)
  const known = read(problem, data)
  const optimiser = optimisers.make(completeOption(optimisers, s.optimiser))(s.learningRate)
  // A known derivative (a starting velocity) joins the known values, unless the constraint builds it in.
  const slopes = s.constraint === 'soft' ? problem.slopes?.() : undefined
  /** The mean squared misfit at the known values, and of the known derivatives scaled to the values' units. */
  const dataLossOf = (net: Net, frequencies: Tensor): Value => {
    const u = field(problem, s, net, frequencies)
    const values = mean(square(sub(u(known.x), known.y)))
    if (slopes === undefined) return values
    const misfit = mean(square(sub(slope(u, slopes.x, slopes.along), slopes.y)))
    return add(values, mul(misfit, slopes.scale))
  }
  const grid = evaluationGrid(problem)
  let truth: F | undefined
  const errorOf = (values: Value): number => {
    truth ??= problem.solution(grid)
    const size = item(norm(truth)) as number
    return (item(norm(sub(values, truth))) as number) / (size || 1)
  }

  /** The two losses at these parameters, and their weighted sum. */
  const losses = (net: Net, state: PhysicsInformedState, fixed: Tensor | null) => {
    const r = residual(problem, s, net, state.frequencies, state.points)
    const squares = square(r)
    const weighted = s.causal > 0 ? causal(problem, s, squares, state.points as Tensor, fixed) : undefined
    const residualLoss = weighted?.loss ?? mean(squares)
    const dataLoss = dataLossOf(net, state.frequencies)
    const [a = 1, b = 1] = state.weights
    return {
      total: add(mul(residualLoss, a), mul(dataLoss, b)),
      residualLoss: primalOf(residualLoss) as Value,
      dataLoss: primalOf(dataLoss) as Value,
      causalWeights: weighted?.weights ?? (zeros([0]) as Tensor),
    }
  }

  const reweigh = (state: PhysicsInformedState): readonly number[] => {
    const equation = (net: Net): Value => residual(problem, s, net, state.frequencies, state.points)
    if (s.balance === 'gradient') {
      const terms = [(net: Net) => mean(square(equation(net))), (net: Net) => dataLossOf(net, state.frequencies)]
      return toFlat(gradientNormWeights(terms, state.net, { previous: tensor([...state.weights]) })) as number[]
    }
    // The tangent kernel takes one backward pass per point, so it is estimated on a few of each.
    const few = sliceAxis(state.points, 0, 0, Math.min(32, state.points.shape[0] as number))
    const some = sliceAxis(known.x, 0, 0, Math.min(32, known.x.shape[0] as number))
    const values = sliceAxis(known.y, 0, 0, some.shape[0] as number)
    const terms = [
      (net: Net) => residual(problem, s, net, state.frequencies, few),
      (net: Net) => sub(field(problem, s, net, state.frequencies)(some), values),
    ]
    return toFlat(ntkWeights(terms, state.net)) as number[]
  }

  /** Points redrawn with a chance that grows with the residual there (residual-based adaptive distribution). */
  const resample = (state: PhysicsInformedState, k: Key): Tensor => {
    const pool = collocation(problem, foldIn(k, 0), 10 * s.points, false)
    const size = abs(residual(problem, s, state.net, state.frequencies, pool))
    const chance = add(div(size, maximum(mean(size), Number.MIN_VALUE)), 1)
    const chosen = choice(foldIn(k, 1), 10 * s.points, s.points, { replace: false, weights: chance as Tensor })
    return take(pool, chosen, 0) as Tensor
  }

  const measure = (state: PhysicsInformedState): PhysicsInformedState => {
    const values = primalOf(field(problem, s, state.net, state.frequencies)(grid)) as Tensor
    return { ...state, field: values, error: errorOf(values) }
  }

  const train = (state: PhysicsInformedState, k: Key): PhysicsInformedState => {
    let now = state
    const t = state.iteration
    if (s.sampling === 'adaptive' && t > 0 && t % s.resampleEvery === 0) now = { ...now, points: resample(now, k) }
    if (s.balance !== 'none' && t % s.balanceEvery === 0) now = { ...now, weights: reweigh(now) }
    let seen: ReturnType<typeof losses> | undefined
    const { grad } = valueAndGrad((net: Net) => {
      seen = losses(net, now, null)
      return seen.total
    })(now.net)
    const move = optimiser.update(grad, now.optimiser as never, now.net)
    const parts = [...grad.layers.flatMap((l) => [l.w, l.b]), ...grad.coefficients]
    const last = seen as ReturnType<typeof losses>
    return measure({
      ...now,
      net: applyUpdates(now.net, move.updates) as Net,
      optimiser: move.state,
      residualLoss: item(last.residualLoss) as number,
      dataLoss: item(last.dataLoss) as number,
      causalWeights: last.causalWeights,
      gradNorm: Math.sqrt(parts.reduce((total, g) => total + (item(sum(square(g))) as number), 0)),
      iteration: t + 1,
    })
  }

  const polish = (state: PhysicsInformedState, ctx: Parameters<Algorithm<PhysicsInformedState>['step']>[1]) => {
    // The causal weights are held as Adam left them, so that the objective does not move under the line search.
    const fixed = s.causal > 0 ? state.causalWeights : null
    const objective = flatObjective((net) => losses(net as unknown as Net, state, fixed).total, state.net as never)
    const inner = lbfgsFlatAlgorithm(objective, { gradTol: 1e-10, ftol: 0 })
    const next = inner.step(state.lbfgs ?? inner.init(ctx.key), ctx)
    const net = objective.unravel(next.x) as unknown as Net
    const seen = losses(net, state, fixed)
    return measure({
      ...state,
      net,
      lbfgs: next,
      residualLoss: item(seen.residualLoss) as number,
      dataLoss: item(seen.dataLoss) as number,
      gradNorm: Math.sqrt(next.grad.reduce((total, g) => total + g * g, 0)),
      iteration: state.iteration + 1,
    })
  }

  return {
    name: 'physics-informed',
    config: {
      problem: problem.name,
      hidden: [...s.hidden],
      activation: s.activation,
      constraint: s.constraint,
      points: s.points,
      sampling: s.sampling,
      balance: s.balance,
      causal: s.causal,
      steps: s.steps,
      polish: s.polish,
      optimiser: completeOption(optimisers, s.optimiser) as Json,
      learningRate: s.learningRate,
      learn: [...s.learn],
    },
    schema: channelSchema(physicsInformedChannels),
    init: (k) => {
      const d = problem.domain.length
      const embedded = problem.embed === undefined ? d : (problem.embed(zeros([1, d])).shape[1] as number)
      const frequencies =
        s.fourier === null
          ? (zeros([embedded, 0]) as Tensor)
          : (normal(foldIn(k, 0), [embedded, s.fourier.features], { scale: s.fourier.scale }) as Tensor)
      const sizes = [s.fourier === null ? embedded : 2 * s.fourier.features, ...s.hidden, 1]
      const layers = sizes.slice(1).map((out, i) => {
        const into = sizes[i] as number
        const w = normal(foldIn(k, i + 1), [into, out], { scale: Math.sqrt(2 / (into + out)) }) as Tensor
        return { w, b: zeros([out]) as Tensor }
      })
      const net: Net = { layers, coefficients: s.learn.map((name) => tensor(s.initial[name] ?? 0) as Tensor) }
      const points = collocation(problem, foldIn(k, 100), s.points, s.sampling === 'sobol')
      const unseen = { residualLoss: Number.NaN, dataLoss: Number.NaN, gradNorm: Number.NaN }
      return measure({
        net,
        frequencies,
        optimiser: optimiser.init(net),
        lbfgs: null,
        points,
        weights: [1, s.dataWeight],
        causalWeights: zeros([0]) as Tensor,
        ...unseen,
        error: Number.NaN,
        field: zeros([0]) as Tensor,
        iteration: 0,
      })
    },
    step: (state, ctx) => (state.iteration < s.steps ? train(state, ctx.key) : polish(state, ctx)),
    done: (state) => {
      const broken = state.iteration > 0 ? divergedIfNotFinite(state.residualLoss + state.dataLoss) : undefined
      if (broken !== undefined) return broken
      if (state.lbfgs?.stop?.status === 'converged') return 'converged'
      return state.iteration >= s.steps + s.polish || state.lbfgs?.stop !== undefined ? 'completed' : undefined
    },
    reason: (state) => state.lbfgs?.stop?.message ?? (state.iteration >= s.steps ? 'the steps are used up' : undefined),
    observe: (state) => {
      const [a = 1, b = 1] = state.weights
      const trained = state.iteration > 0
      const tensors = {
        field: { role: 'output' as const, value: state.field },
        points: { role: 'state' as const, value: state.points },
        ...(s.learn.length === 0
          ? {}
          : {
              coefficients: {
                role: 'param' as const,
                value: stack(state.net.coefficients as Tensor[], 0) as Tensor,
              },
            }),
        ...(state.causalWeights.shape[0] === 0
          ? {}
          : { causalWeights: { role: 'state' as const, value: state.causalWeights } }),
      }
      return {
        metrics: {
          error: state.error,
          dataWeight: b / a,
          ...(trained
            ? {
                loss: a * state.residualLoss + b * state.dataLoss,
                residualLoss: state.residualLoss,
                dataLoss: state.dataLoss,
                gradNorm: state.gradNorm,
              }
            : {}),
        },
        tensors,
      }
    },
  }
}

/** Hyperparameters of {@link physicsInformedNetwork}. */
export interface PhysicsInformedHyper extends Settings {
  /** The differential equation. */
  readonly problem: PdeProblem
}

/** What a fitted {@link physicsInformedNetwork} stores. */
export type PhysicsInformedParams = {
  readonly layers: readonly { readonly w: number[][]; readonly b: number[] }[]
  /** The Fourier frequencies; empty without them. */
  readonly frequencies: number[][]
  /** Every coefficient of the equation: the learned ones at their fitted values. */
  readonly coefficients: Readonly<Record<string, number>>
}

/** The verbs of a fitted {@link physicsInformedNetwork}. */
export interface PhysicsInformedVerbs {
  /** The solution at points `[n, d]`. */
  predict(x: TensorLike): Tensor
  /** The equation's residual at points `[n, d]`: how far the network is from satisfying it there. */
  residual(x: TensorLike): Tensor
  readonly coefficients: Readonly<Record<string, number>>
  /** The coefficient of determination of the predictions against `data.y`. */
  score(data: { readonly x: TensorLike; readonly y?: TensorLike }): number
}

type FitChannels = { readonly [K in keyof PhysicsInformedChannels as `solver/${K}`]: PhysicsInformedChannels[K] }

interface PredictChannels {
  readonly 'query/residual': Tensor
}

const FIT: ChannelTable<FitChannels> = {
  'solver/loss': physicsInformedChannels.loss,
  'solver/residualLoss': physicsInformedChannels.residualLoss,
  'solver/dataLoss': physicsInformedChannels.dataLoss,
  'solver/gradNorm': physicsInformedChannels.gradNorm,
  'solver/error': physicsInformedChannels.error,
  'solver/dataWeight': physicsInformedChannels.dataWeight,
  'solver/field': physicsInformedChannels.field,
  'solver/points': physicsInformedChannels.points,
  'solver/coefficients': physicsInformedChannels.coefficients,
  'solver/causalWeights': physicsInformedChannels.causalWeights,
}

const PREDICT: ChannelTable<PredictChannels> = {
  'query/residual': onceChannel("the equation's residual at each query", valueTypes.float64(['queries'])),
}

/**
 * A network that solves a differential equation. `fit` takes the points where the solution is known and its values
 * there (a problem's `conditions()` for a forward problem; measurements, with `learn` naming the unknown
 * coefficients, for an inverse one). `predict` gives the solution anywhere in the domain and `residual` how well the
 * equation holds there.
 *
 * @index estimator Physics-informed network: solve an equation, or find its coefficients.
 * @example
 * ```ts
 * import { heatProblem } from 'omai-engine/dynamics/pde'
 * import { physicsInformedNetwork } from 'omai-engine/networks'
 * import { toFlat } from 'omai-engine/tensor'
 * const problem = heatProblem()
 * const model = physicsInformedNetwork({ problem, hidden: [10, 10], points: 64, steps: 200, constraint: 'hard' })
 * const fitted = model.fit(problem.conditions())
 * toFlat(fitted.predict([[0.5, 0]])) // => [1]
 * ```
 */
export const physicsInformedNetwork: EstimatorFactory<
  ObservableEstimator<
    PhysicsInformedHyper,
    PhysicsInformedState,
    PhysicsInformedParams,
    PhysicsInformedVerbs,
    never,
    RegressorAnswers,
    FitChannels,
    PredictChannels
  >
> = estimatorFactory(
  observable<
    PhysicsInformedHyper,
    PhysicsInformedState,
    PhysicsInformedParams,
    PhysicsInformedVerbs,
    never,
    RegressorAnswers,
    FitChannels,
    PredictChannels
  >({
    name: 'networks/physics-informed',
    kind: 'regressor',
    defaults: { problem: heatProblem(), ...DEFAULTS, optimiser: completeOption(optimisers, DEFAULTS.optimiser) },
    update: (h, changes) => ({
      ...h,
      ...changes,
      optimiser: completeOption(optimisers, changes.optimiser ?? h.optimiser),
    }),
    hyperSpace: (h) =>
      dict({
        points: int(8, Math.max(2048, h.points), { default: h.points, log: true, label: 'collocation points' }),
        steps: int(1, Math.max(20000, h.steps), { default: h.steps, label: 'gradient steps' }),
        polish: int(0, Math.max(10000, h.polish), { default: h.polish, label: 'L-BFGS iterations' }),
        dataWeight: real(1e-8, 1e8, { default: h.dataWeight, log: true, label: 'weight of the known values' }),
        optimiser: optimisers.space,
        learningRate: real(1e-4, 0.1, { default: h.learningRate, log: true, label: 'learning rate' }),
      }),
    algorithm: (data, h) => physicsInformedAlgorithm(h.problem, { x: data.x, y: data.y ?? [] }, h),
    maxSteps: (h) => h.steps + h.polish + 1,
    params: (s, _data, h): PhysicsInformedParams => ({
      layers: s.net.layers.map(({ w, b }) => ({ w: toArray(w) as number[][], b: toFlat(b) as number[] })),
      frequencies: toArray(s.frequencies) as number[][],
      coefficients: {
        ...h.problem.coefficients,
        ...Object.fromEntries(h.learn.map((name, i) => [name, item(s.net.coefficients[i] as Tensor) as number])),
      },
    }),
    channels: { fit: FIT, predict: PREDICT },
    chain: (p, h) => {
      const net: Net = {
        layers: p.layers.map(({ w, b }) => ({ w: tensor(w) as Tensor, b: tensor(b) as Tensor })),
        coefficients: h.learn.map((name) => tensor(p.coefficients[name] as number) as Tensor),
      }
      const d = h.problem.domain.length
      // A frequency matrix with no columns comes back from nested arrays with no rows' width.
      const frequencies =
        (p.frequencies[0]?.length ?? 0) === 0 ? (zeros([d, 0]) as Tensor) : (tensor(p.frequencies) as Tensor)
      const rows = (x: TensorLike): F => {
        const m = matrixView(x, WHO, { nFeatures: d })
        return fromStorage(m.data, [m.n, m.d], 'float64') as F
      }
      const chain: Chain<RegressorAnswers, PredictChannels> = (x, step) => {
        const predicted = step('predicted', () => primalOf(field(h.problem, h, net, frequencies)(rows(x))) as Tensor)
        const left = step('query/residual', () => primalOf(residual(h.problem, h, net, frequencies, rows(x))) as Tensor)
        return { answers: { predicted }, channels: { 'query/residual': left } }
      }
      return chain
    },
    verbs: (p, _h, chain) => ({
      predict: (x) => chain(x).answers.predicted(),
      residual: (x) => chain(x).channels['query/residual'](),
      coefficients: p.coefficients,
      score: (data) => {
        const truth = asTensor(targetVector(data.y ?? [], WHO)) as F
        const missed = item(sum(square(sub(truth, chain(data.x).answers.predicted())))) as number
        const total = item(sum(square(sub(truth, mean(truth))))) as number
        return total === 0 ? 0 : 1 - missed / total
      },
    }),
  }),
  {
    problem: 'any',
    hidden: 'any',
    activation: ['tanh', 'sine'],
    fourier: 'any',
    constraint: ['soft', 'hard'],
    points: 'number',
    sampling: ['adaptive', 'uniform', 'sobol'],
    resampleEvery: 'number',
    balance: ['gradient', 'none', 'ntk'],
    balanceEvery: 'number',
    dataWeight: 'number',
    causal: 'number',
    steps: 'number',
    polish: 'number',
    optimiser: 'any',
    learningRate: 'number',
    learn: 'any',
    initial: 'any',
  },
)
