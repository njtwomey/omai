/**
 * A physics-informed fit of one ordinary differential equation (Raissi, Perdikaris and Karniadakis 2019): the damped
 * oscillator `u'' + 2 damping u' + frequency^2 u = 0`, started from `u(0)` and `u'(0)`. A small network of time is
 * trained on what was measured, on the initial conditions and on how badly it breaks the equation at points across the
 * horizon. The weight of the equation against the conditions is the thing to watch: too little and the network only
 * passes through what it was told, too much and it drifts towards `u = 0`, which satisfies the equation but not the
 * start. The exact solution is known, so the error is too.
 */

import { OmaiError } from '../base/index.ts'
import type { RegressorAnswers } from '../estimator/bases/observable.ts'
import { checkOptions } from '../estimator/options.ts'
import { fieldDerivatives, initialConditionLoss, mse, pdeResidualLoss } from '../losses/index.ts'
import { type FitPhase, Lambda, type Module, mlp, ReLU, Sequential, Tanh, type TrainState } from '../nn/index.ts'
import {
  type ObservableTrainerEstimator,
  observableTrainer,
  REGRESSOR_TRAINER_FIT,
  type RegressorTrainerFitChannels,
} from '../nn/trainer/observable-trainer.ts'
import { optimisers } from '../optim/index.ts'
import { type Key, key as makeKey } from '../random/index.ts'
import { choice, completeOption, dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  add,
  asTensor,
  cos,
  exp,
  item,
  linspace,
  mean,
  mul,
  reshape,
  sin,
  sqrt,
  square,
  sub,
  type Tensor,
  type TensorLike,
  type Value,
} from '../tensor/index.ts'
import {
  type ChannelTable,
  type Contract,
  derived,
  onceChannel,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { described } from './_trainer-paths.ts'

/** A damped oscillator and how it starts. */
export interface Oscillator {
  /** The angular frequency of the undamped oscillator. */
  readonly frequency: number
  /** The damping rate; below `frequency` it still swings. */
  readonly damping: number
  /** `u(0)`. */
  readonly initialValue: number
  /** `u'(0)`. */
  readonly initialVelocity: number
}

/**
 * The exact solution of `u'' + 2 damping u' + frequency^2 u = 0` from `u(0)` and `u'(0)`, under, critically and over
 * damped.
 *
 * @param t - Times, any shape.
 * @param oscillator - The frequency (above 0), the damping (at least 0) and the initial value and velocity.
 * @returns `u(t)`, of the shape of `t`.
 * @index function The exact motion of a damped oscillator.
 * @example
 * ```ts
 * import { dampedOscillation } from 'omai-engine/networks'
 * import { item } from 'omai-engine/tensor'
 * const free = { frequency: Math.PI, damping: 0, initialValue: 1, initialVelocity: 0 }
 * item(dampedOscillation(1, free)) // => -1
 * ```
 */
export function dampedOscillation(t: TensorLike, oscillator: Oscillator): Tensor {
  const { frequency, damping, initialValue: u0, initialVelocity: v0 } = oscillator
  if (!(frequency > 0 && damping >= 0))
    throw new OmaiError('value', 'dampedOscillation: the frequency must be above 0 and the damping at least 0')
  const at = asTensor(t, 'float64') as Tensor
  const rate = v0 + damping * u0
  const square2 = frequency * frequency - damping * damping
  const decay = exp(mul(at, -damping))
  if (Math.abs(square2) < 1e-12 * frequency * frequency) return mul(decay, add(mul(at, rate), u0)) as Tensor
  if (square2 > 0) {
    const swing = Math.sqrt(square2)
    const phase = mul(at, swing)
    return mul(decay, add(mul(cos(phase), u0), mul(sin(phase), rate / swing))) as Tensor
  }
  const r = Math.sqrt(-square2)
  const slow = mul(exp(mul(at, r - damping)), (u0 + rate / r) / 2)
  const fast = mul(exp(mul(at, -r - damping)), (u0 - rate / r) / 2)
  return add(slow, fast) as Tensor
}

/** The hyperparameters of {@link physicsInformedOscillator}. */
export interface OscillatorPinnHyper extends Oscillator {
  /** The equation is imposed on `[0, horizon]` (default 5). */
  readonly horizon: number
  /** The points of the horizon at which the equation is imposed, evenly spaced (default 64). */
  readonly collocation: number
  /** The weight of the equation's mean squared residual, divided by `frequency^2` (default 10). */
  readonly physicsWeight: number
  /** The weight of the squared errors of `u(0)` and of `u'(0) / frequency` (default 1). */
  readonly initialWeight: number
  /** The widths of the hidden layers (default `[20, 20]`). */
  readonly hidden: readonly number[]
  /** `tanh` (default); `relu` has no second derivative, so the equation cannot be learnt with it. */
  readonly activation: 'tanh' | 'relu'
  /** Steps of the gradient optimiser (default 1500). */
  readonly steps: number
  /** L-BFGS iterations after them (default 1000; 0 for none). */
  readonly polish: number
  /** The `optimisers` option of the first steps (default Adam). */
  readonly optimiser: SpaceValue
  readonly learningRate: number
}

/** The defaults of {@link physicsInformedOscillator}. */
export const OSCILLATOR_PINN_DEFAULTS: OscillatorPinnHyper = {
  frequency: 4,
  damping: 0.5,
  initialValue: 1,
  initialVelocity: 0,
  horizon: 5,
  collocation: 64,
  physicsWeight: 10,
  initialWeight: 1,
  hidden: [20, 20],
  activation: 'tanh',
  steps: 1500,
  polish: 1000,
  optimiser: { kind: 'adam' },
  learningRate: 0.01,
}

/** The points at which the curve and the error are read. */
const GRID = 101

/** What a training of a physics-informed oscillator can report beside its training curves. */
export interface OscillatorPinnFitChannels extends RegressorTrainerFitChannels {
  /** The mean squared residual of the equation at the collocation points, divided by `frequency^2`. */
  readonly 'pinn/residual': RealSteps
  /** The squared errors of the initial value and of the initial velocity over `frequency`, added. */
  readonly 'pinn/initial': RealSteps
  /** The mean squared error at the measured rows. */
  readonly 'pinn/data': RealSteps
  /** The root mean squared distance from the exact solution over the horizon. */
  readonly 'pinn/error': RealSteps
  /** The network at evenly spaced times of the horizon `[points]`. */
  readonly 'pinn/curve': TensorSteps<'float64'>
  /** The residual of the equation, divided by `frequency^2`, at the same times `[points]`. */
  readonly 'pinn/pointwise': TensorSteps<'float64'>
}

/** The fit channels of {@link physicsInformedOscillator}. */
export const OSCILLATOR_PINN_FIT: ChannelTable<OscillatorPinnFitChannels> = {
  ...REGRESSOR_TRAINER_FIT,
  'pinn/residual': stepChannels.real('mean squared residual of the equation at the collocation points', 'lower'),
  'pinn/initial': stepChannels.real('squared errors of the initial conditions', 'lower'),
  'pinn/data': stepChannels.real('mean squared error at the measured rows', 'lower'),
  'pinn/error': stepChannels.real('root mean squared distance from the exact solution', 'lower'),
  'pinn/curve': stepChannels.float64('the network at evenly spaced times', 'points'),
  'pinn/pointwise': stepChannels.float64('the residual of the equation at the same times', 'points'),
}

/** What lies behind a query of a physics-informed oscillator. */
export interface OscillatorPinnPredictChannels {
  /** The residual of the equation, divided by `frequency^2`, at each query time `[queries]`. */
  readonly 'query/residual': Tensor<'float64'>
}

/** The predict channels of {@link physicsInformedOscillator}. */
export const OSCILLATOR_PINN_PREDICT: ChannelTable<OscillatorPinnPredictChannels> = {
  'query/residual': onceChannel('the residual of the equation at each query time', valueTypes.float64(['queries'])),
}

/** The paths the fit adds to the trainer base's. */
export type OscillatorPinnPath =
  | 'pinn/residual'
  | 'pinn/initial'
  | 'pinn/data'
  | 'pinn/error'
  | 'pinn/curve'
  | 'pinn/pointwise'

/** What a fitted oscillator does. */
export interface OscillatorPinnVerbs {
  /** `u` at times `[m, 1]`, of length `m`. */
  readonly predict: (x: TensorLike) => Tensor
  /** The exact solution at times `[m, 1]`, the truth to compare with. */
  readonly exact: (x: TensorLike) => Tensor
  /** The residual of the equation, divided by `frequency^2`, at times `[m, 1]`. */
  readonly residual: (x: TensorLike) => Tensor
}

/** {@link physicsInformedOscillator} with typed observables. */
export type OscillatorPinnEstimator = ObservableTrainerEstimator<
  OscillatorPinnHyper,
  OscillatorPinnPath,
  OscillatorPinnVerbs,
  RegressorAnswers,
  OscillatorPinnFitChannels,
  OscillatorPinnPredictChannels
>

/** The network of time, its input brought to [-1, 1] over the horizon. */
function network(h: OscillatorPinnHyper, key: Key): Module {
  const inner = mlp([1, ...h.hidden, 1], { activation: () => (h.activation === 'relu' ? new ReLU() : new Tanh()), key })
  return new Sequential(new Lambda((t) => sub(mul(t, 2 / h.horizon), 1)), ...inner.layers)
}

/** The network as a field of times `[n, 1]` to values `[n]`. */
const fieldOf =
  (apply: (t: Value) => Value) =>
  (t: Value): Value =>
    reshape(apply(t), [-1])

/** The equation's residual at times `[n, 1]`, divided by `frequency^2`. */
function residualOf(h: Oscillator) {
  const w = h.frequency * h.frequency
  return (d: ReturnType<typeof fieldDerivatives>): Value => {
    const velocity = reshape(d.gradient, [-1])
    const acceleration = d.laplacian as Value
    return mul(add(add(acceleration, mul(velocity, 2 * h.damping)), mul(d.value, w)), 1 / w)
  }
}

/** The squared errors of the initial value and of the initial velocity over the frequency. */
function initialOf(h: Oscillator, u: (t: Value) => Value): Value {
  const value = initialConditionLoss(u, [[0]], [h.initialValue])
  const velocity = initialConditionLoss(u, [[0]], [h.initialVelocity], { derivative: 1 })
  return add(value, mul(velocity, 1 / (h.frequency * h.frequency)))
}

/** The times of the collocation points or of the grid, as rows. */
const times = (h: OscillatorPinnHyper, n: number): Tensor => reshape(linspace(0, h.horizon, n), [n, 1]) as Tensor

/** The column of times of rows, refusing more than one column. */
function column(x: TensorLike): Tensor {
  const t = asTensor(x, 'float64') as Tensor
  if (t.shape.length !== 2 || t.shape[1] !== 1)
    throw new OmaiError('shape', 'physicsInformedOscillator: the rows are times [n, 1]')
  return t
}

/**
 * A network fitted to a damped oscillator by the equation itself. `fit` takes measured rows: times `[n, 1]` in `x` and
 * `u` in `y`; the start alone (`x: [[0]]`, `y: [initialValue]`) is enough, as the equation and the initial conditions
 * carry it over the horizon. `predict` gives `u` at times, `exact` the true solution and `residual` how far the fit is
 * from obeying the equation. With `physicsWeight: 0` it is an ordinary regression on the measured rows.
 *
 * @param hyper - Changes to {@link OSCILLATOR_PINN_DEFAULTS}.
 * @returns The estimator.
 * @index estimator Physics-informed network (PINN) of a damped oscillator.
 * @example
 * ```ts
 * import { physicsInformedOscillator } from 'omai-engine/networks'
 * const model = physicsInformedOscillator({ hidden: [8], steps: 20, polish: 0, collocation: 16 })
 * const fitted = model.fit({ x: [[0]], y: [1] })
 * fitted.predict([[0], [1], [2]]).shape // => [3]
 * fitted.residual([[0], [1]]).shape // => [2]
 * ```
 */
export function physicsInformedOscillator(hyper: Partial<OscillatorPinnHyper> = {}): OscillatorPinnEstimator {
  checkOptions('physicsInformedOscillator', hyper, {
    horizon: 'number',
    collocation: 'number',
    physicsWeight: 'number',
    initialWeight: 'number',
    hidden: 'any',
    activation: ['relu', 'tanh'],
    steps: 'number',
    polish: 'number',
    optimiser: 'any',
    learningRate: 'number',
    frequency: 'number',
    damping: 'number',
    initialValue: 'number',
    initialVelocity: 'number',
  })
  const complete = (h: Partial<OscillatorPinnHyper>): OscillatorPinnHyper => ({
    ...OSCILLATOR_PINN_DEFAULTS,
    ...h,
    optimiser: completeOption(optimisers, h.optimiser ?? OSCILLATOR_PINN_DEFAULTS.optimiser),
  })
  return observableTrainer<
    OscillatorPinnHyper,
    OscillatorPinnPath,
    OscillatorPinnVerbs,
    RegressorAnswers,
    OscillatorPinnFitChannels,
    OscillatorPinnPredictChannels
  >(
    {
      name: 'physicsInformedOscillator',
      kind: 'regressor',
      defaults: OSCILLATOR_PINN_DEFAULTS,
      channels: { fit: OSCILLATOR_PINN_FIT, predict: OSCILLATOR_PINN_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          frequency: real(0.1, 20, { default: h.frequency, label: 'frequency' }),
          damping: real(0, 10, { default: h.damping, label: 'damping' }),
          initialValue: real(-10, 10, { default: h.initialValue, label: 'initial value' }),
          initialVelocity: real(-50, 50, { default: h.initialVelocity, label: 'initial velocity' }),
          horizon: real(0.1, 100, { default: h.horizon, label: 'horizon' }),
          collocation: int(2, 2000, { default: h.collocation, label: 'collocation points' }),
          physicsWeight: real(0, 100_000, { default: h.physicsWeight, label: 'equation weight' }),
          initialWeight: real(0, 100_000, { default: h.initialWeight, label: 'initial condition weight' }),
          activation: choice(['tanh', 'relu'], { default: h.activation, label: 'activation' }),
          steps: int(1, 100_000, { default: h.steps, label: 'steps' }),
          polish: int(0, 10_000, { default: h.polish, label: 'L-BFGS iterations' }),
          optimiser: optimisers.space,
          learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
        }),
      model: (data, h, key) => {
        column(data.x)
        return network(h, key)
      },
      // The base hands a vector of targets to a network with one output column.
      objective: () => (p, t) => mse(p, reshape(t, p.shape)),
      penalty: (h, _data, model) => {
        const at = times(h, h.collocation)
        const residual = residualOf(h)
        return (params) => {
          const u = fieldOf((t) => model.apply(params, t) as Value)
          const physics = mul(pdeResidualLoss(u, at, residual), h.physicsWeight)
          return add(physics, mul(initialOf(h, u), h.initialWeight))
        }
      },
      optimiser: (lr, h) => optimisers.make(h.optimiser)(lr),
      settings: (h) => {
        const phases: FitPhase[] = [
          {
            name: 'gradient',
            optimizer: optimisers.make(h.optimiser)(h.learningRate),
            steps: h.steps,
            learningRate: h.learningRate,
          },
          ...(h.polish > 0 ? [{ name: 'lbfgs', lbfgs: {}, steps: h.polish }] : []),
        ]
        return { learningRate: h.learningRate, phases }
      },
      verbs: (model, state, _data, h) => {
        const u = fieldOf((t) => model.apply(state.params, t, { train: false, buffers: state.buffers }) as Value)
        return {
          predict: (x: TensorLike) => u(column(x)) as Tensor,
          exact: (x: TensorLike) => dampedOscillation(reshape(column(x), [-1]), h),
          residual: (x: TensorLike) => residualOf(h)(fieldDerivatives(u, column(x))) as Tensor,
        }
      },
      contract: (data, h): Contract<TrainState, OscillatorPinnPath> => {
        const model = network(h, makeKey(0))
        const at = times(h, h.collocation)
        const grid = times(h, GRID)
        const truth = dampedOscillation(reshape(grid, [-1]), h)
        const rows = column(data.x)
        const measured = reshape(asTensor(data.y as TensorLike, 'float64') as Tensor, [-1])
        const residual = residualOf(h)
        const uOf = (s: TrainState) =>
          fieldOf((t) => model.apply(s.params, t, { train: false, buffers: s.buffers }) as Value)
        const metric = (description: string, compute: (s: TrainState) => number) =>
          derived<TrainState>({ description, compute })
        return {
          ...described(model),
          'pinn/residual': metric('mean squared residual of the equation at the collocation points', (s) =>
            item(pdeResidualLoss(uOf(s), at, residual)),
          ),
          'pinn/initial': metric('squared errors of the initial conditions', (s) => item(initialOf(h, uOf(s)))),
          'pinn/data': metric('mean squared error at the measured rows', (s) =>
            item(mean(square(sub(uOf(s)(rows), measured)))),
          ),
          'pinn/error': metric('root mean squared distance from the exact solution', (s) =>
            item(sqrt(mean(square(sub(uOf(s)(grid), truth))))),
          ),
          'pinn/curve': derived<TrainState>({
            description: 'the network at evenly spaced times',
            compute: (s) => uOf(s)(grid) as Tensor,
          }),
          'pinn/pointwise': derived<TrainState>({
            description: 'the residual of the equation at the same times',
            compute: (s) => residual(fieldDerivatives(uOf(s), grid)) as Tensor,
          }),
        }
      },
      query: (model, state, _data, h) => (x, step) => {
        const u = fieldOf((t) => model.apply(state.params, t, { train: false, buffers: state.buffers }) as Value)
        return {
          'query/residual': step(
            'query/residual',
            () => residualOf(h)(fieldDerivatives(u, column(x))) as Tensor<'float64'>,
          ),
        }
      },
    },
    complete(hyper),
  )
}
