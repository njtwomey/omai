/**
 * The solvers of a smooth objective, as a table of modes shared by every method whose problem is a differentiable
 * function of a parameter vector: gradient descent with its step rules, conjugate gradient, Newton, BFGS, L-BFGS and
 * coordinate descent, each the library's minimiser from `optim` with its own knobs, each yielding the same fitted
 * parameters (the vector). A method whose objective is smooth takes `smoothSolvers` as its solver slot and builds the
 * objective; the modes do the rest, and the controls, grids and tuners see every solver's knobs through the table's
 * space. The `gradient` mode is the stochastic one: an optimiser (SGD with momentum, RMSprop, Adam and the rest), a
 * learning-rate schedule and an optional batch of examples drawn afresh at every step, all of them knobs of the mode.
 */

import type { Json } from '../base/index.ts'
import { dnrm2 } from '../numerics/linalg/index.ts'
import type { Key } from '../random/index.ts'
import {
  asModeConfig,
  bool,
  choice,
  completeOption,
  type DictSpace,
  defaults,
  dict,
  int,
  real,
  type SpaceValue,
} from '../space/index.ts'
import type { Tensor } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type ChannelWriter,
  type Contract,
  type CountSteps,
  channels,
  channelWriter,
  defineContract,
  Log,
  type LogSpec,
  type MessageChannel,
  type MetricChannel,
  type ModeSpec,
  type ModeTable,
  modes,
  type Observation,
  onlyWhen,
  type RealSteps,
  type RunStatus,
  type StepContext,
  type Stepped,
  scalar,
  stepChannel,
  valueTypes,
  withContract,
} from '../trace/index.ts'
import { boolKnob, choiceKnob, ftolKnob, given, gradTolKnob, numberKnob } from './_knobs.ts'
import {
  type ConjugateGradientBeta,
  conjugateGradientAlgorithm,
  coordinateDescentAlgorithm,
  type GradientDescentOptions,
  gradientDescentAlgorithm,
  type LineSearchRecord,
} from './minimize/gradient.ts'
import type { CurvaturePair } from './minimize/lbfgsb.ts'
import { newtonAlgorithm } from './minimize/newton.ts'
import type { Parameters } from './minimize/objective.ts'
import { type OwlqnState, owlqnAlgorithm } from './minimize/owlqn.ts'
import { bfgsAlgorithm, lbfgsAlgorithm } from './minimize/quasi-newton.ts'
import { optimisers } from './optimiser-table.ts'
import { schedules } from './schedule-table.ts'
import { type Batches, type BatchObjective, type GradientState, gradientAlgorithm } from './stochastic.ts'

/**
 * A smooth problem: a differentiable objective of a parameter vector (or tree) and where to start. An objective that
 * is a mean over examples may take the indices of a batch as its second argument and say how many examples there are
 * in `batches`; the `gradient` mode then draws batches. Every other solver, and a problem without `batches`, uses the
 * whole set.
 */
export interface SmoothProblem {
  readonly objective: BatchObjective
  readonly x0: Parameters
  /** The examples the objective sums over, when it can be summed over a part of them. */
  readonly batches?: Batches
}

/** The fitted parameters every smooth solver yields: the vector reached. */
export type VectorParams = {
  readonly x: number[]
}

/** What every vector minimiser's state holds: the iterate. */
interface WithVector {
  readonly x: Float64Array
}

const vector = (s: WithVector): VectorParams => ({ x: Array.from(s.x) })

const gradTol = gradTolKnob

const gradientDescent: ModeSpec<SmoothProblem, WithVector, VectorParams> = {
  description: 'gradient descent: a line search along the negative gradient, a fixed step, or Barzilai-Borwein steps',
  space: dict({
    step: choice(['line-search', 'fixed', 'bb1', 'bb2'], { default: 'line-search', label: 'step rule' }),
    learningRate: real(1e-5, 1, {
      log: true,
      default: 1e-2,
      label: 'learning rate',
      when: { key: 'step', in: ['fixed', 'bb1', 'bb2'] },
    }),
    gradTol,
  }),
  make: (p, k) =>
    gradientDescentAlgorithm(
      p.objective,
      p.x0,
      given({
        step: choiceKnob<NonNullable<GradientDescentOptions['step']>>(k, 'step'),
        learningRate: numberKnob(k, 'learningRate'),
        gradTol: numberKnob(k, 'gradTol'),
      }),
    ),
  params: vector,
}

const conjugateGradient: ModeSpec<SmoothProblem, WithVector, VectorParams> = {
  description: 'nonlinear conjugate gradient with a strong Wolfe line search',
  space: dict({
    beta: choice(['polak-ribiere', 'fletcher-reeves', 'hestenes-stiefel', 'dai-yuan', 'hager-zhang'], {
      default: 'polak-ribiere',
      label: 'direction update',
    }),
    restart: int(0, 100, { default: 0, label: 'restart every (0: never)' }),
    gradTol,
  }),
  make: (p, k) =>
    conjugateGradientAlgorithm(
      p.objective,
      p.x0,
      given({
        beta: choiceKnob<ConjugateGradientBeta>(k, 'beta'),
        restart: (numberKnob(k, 'restart') ?? 0) > 0 ? numberKnob(k, 'restart') : undefined,
        gradTol: numberKnob(k, 'gradTol'),
      }),
    ),
  params: vector,
}

const newton: ModeSpec<SmoothProblem, WithVector, VectorParams> = {
  description: "Newton's method with a modified Hessian and an Armijo line search",
  space: dict({
    modification: choice(['cholesky', 'eigenvalue'], { default: 'cholesky', label: 'Hessian modification' }),
    beta: real(1e-6, 1, { log: true, default: 1e-3, label: 'smallest shift' }),
    gradTol,
  }),
  make: (p, k) =>
    newtonAlgorithm(
      p.objective,
      p.x0,
      given({
        modification: choiceKnob<'cholesky' | 'eigenvalue'>(k, 'modification'),
        beta: numberKnob(k, 'beta'),
        gradTol: numberKnob(k, 'gradTol'),
      }),
    ),
  params: vector,
}

const bfgs: ModeSpec<SmoothProblem, WithVector, VectorParams> = {
  description: 'BFGS with a More-Thuente line search',
  space: dict({ damped: bool({ default: false, label: "Powell's damping" }), gradTol }),
  make: (p, k) =>
    bfgsAlgorithm(p.objective, p.x0, given({ damped: boolKnob(k, 'damped'), gradTol: numberKnob(k, 'gradTol') })),
  params: vector,
}

const lbfgs: ModeSpec<SmoothProblem, WithVector, VectorParams> = {
  description: 'limited-memory BFGS',
  space: dict({
    memory: int(1, 50, { default: 10, label: 'curvature pairs kept' }),
    ftol: ftolKnob,
    gradTol,
  }),
  make: (p, k) =>
    lbfgsAlgorithm(
      p.objective,
      p.x0,
      given({ memory: numberKnob(k, 'memory'), ftol: numberKnob(k, 'ftol'), gradTol: numberKnob(k, 'gradTol') }),
    ),
  params: vector,
}

const coordinateDescent: ModeSpec<SmoothProblem, WithVector, VectorParams> = {
  description: 'coordinate descent: one coordinate at a time, exactly, by a Newton step or by a gradient step',
  space: dict({
    order: choice(['cyclic', 'random', 'greedy'], { default: 'cyclic', label: 'sweep order' }),
    update: choice(['exact', 'newton', 'gradient'], { default: 'exact', label: 'coordinate update' }),
    learningRate: real(1e-5, 1, {
      log: true,
      default: 1e-2,
      label: 'learning rate',
      when: { key: 'update', in: ['gradient'] },
    }),
    gradTol,
  }),
  make: (p, k) =>
    coordinateDescentAlgorithm(
      p.objective,
      p.x0,
      given({
        order: choiceKnob<'cyclic' | 'random' | 'greedy'>(k, 'order'),
        update: choiceKnob<'exact' | 'newton' | 'gradient'>(k, 'update'),
        learningRate: numberKnob(k, 'learningRate'),
        gradTol: numberKnob(k, 'gradTol'),
      }),
    ),
  params: vector,
}

const gradient: ModeSpec<SmoothProblem, GradientState, VectorParams> = {
  description:
    'stochastic gradient: an optimiser (SGD with momentum, RMSprop, Adam and others) at a scheduled learning rate, over the whole set or a batch drawn at every step',
  space: dict({
    optimiser: optimisers.space,
    learningRate: real(1e-5, 10, { log: true, default: 1e-2, label: 'learning rate' }),
    schedule: schedules.space,
    batch: int(0, 1_000_000, { default: 0, label: 'batch size (0: the whole set)' }),
    gradTol,
  }),
  make: (p, k) => {
    const batch = numberKnob(k, 'batch') ?? 0
    return gradientAlgorithm(p.objective, p.x0, {
      optimiser: optimisers.make(completeOption(optimisers, k['optimiser'])),
      schedule: schedules.make(completeOption(schedules, k['schedule'])),
      batch: batch > 0 ? batch : null,
      ...(p.batches === undefined ? {} : { batches: p.batches }),
      ...given({ learningRate: numberKnob(k, 'learningRate'), gradTol: numberKnob(k, 'gradTol') }),
    })
  },
  params: vector,
}

/**
 * The OWL-QN mode for a family's solver table: orthant-wise limited-memory quasi-Newton (`owlqnAlgorithm`) on the
 * family's smooth objective plus an L1 penalty, giving exact zeros at quasi-Newton speed. The L1 weight comes from the
 * problem (the family's own penalty setting), not from a knob, and the smooth part must not contain the L1 term. It is
 * not in `smoothSolvers` (that table has no penalty to take the weight from); a family adds it to its own table
 * through the extra modes of {@link familySolvers}.
 *
 * @param spec - The family's smooth part (without the L1 term) and the L1 weight of a problem (a scalar, or one weight
 * per parameter).
 * @returns The mode, whose state is OWL-QN's (`value` the full objective, `grad` the pseudo-gradient).
 * @concept sparsity
 * @example
 * ```ts
 * import { analyticObjective, familySolvers, owlqnMode } from 'omai-engine/optim'
 * type P = { readonly c1: number }
 * const smooth = () => ({
 *   objective: analyticObjective({ value: (x) => (x[0] ?? 0) ** 2, gradient: (x) => [2 * (x[0] ?? 0)] }),
 *   x0: [1],
 * })
 * familySolvers<P>({ owlqn: owlqnMode<P>({ toSmooth: smooth, l1: (p) => p.c1 }) }, smooth).names.includes('owlqn') // => true
 * ```
 */
export function owlqnMode<Problem>(spec: {
  readonly toSmooth: (problem: Problem) => SmoothProblem
  readonly l1: (problem: Problem) => number | ArrayLike<number>
}): ModeSpec<Problem, OwlqnState, VectorParams> {
  return {
    description:
      'orthant-wise limited-memory quasi-Newton (Andrew and Gao 2007) on the smooth objective plus an L1 penalty: exact zeros at quasi-Newton speed',
    space: dict({ memory: int(1, 50, { default: 10, label: 'curvature pairs kept' }), ftol: ftolKnob, gradTol }),
    make: (p, k) => {
      const smooth = spec.toSmooth(p)
      return owlqnAlgorithm(smooth.objective, smooth.x0, {
        l1: spec.l1(p),
        ...given({
          memory: numberKnob(k, 'memory'),
          ftol: numberKnob(k, 'ftol'),
          gradTol: numberKnob(k, 'gradTol'),
        }),
      })
    },
    params: vector,
  }
}

/**
 * A solver table's configuration with the defaults of the chosen solver filled in where the configuration names only
 * some knobs (`{ kind: 'lbfgs', gradTol: 1e-9 }` becomes a complete value of the table's space, which a method's
 * configuration check requires; the `gradient` mode's optimiser and schedule are filled the same way).
 *
 * @param table - A table of modes.
 * @param config - A configuration naming a solver and some of its knobs.
 * @returns The complete configuration.
 * @example
 * ```ts
 * import { smoothSolvers, solverConfigOf } from 'omai-engine/optim'
 * solverConfigOf(smoothSolvers, { kind: 'lbfgs', gradTol: 1e-9 }) // => { memory: 10, ftol: 2.220446049250313e-9, gradTol: 1e-9, kind: 'lbfgs' }
 * ```
 */
export function solverConfigOf<Problem>(table: ModeTable<Problem, VectorParams>, config: SpaceValue): SpaceValue {
  const name = table.modeOf(config).name
  const given = asModeConfig(config)
  const nested: Record<string, SpaceValue> = {}
  if (name === 'gradient') {
    if ('optimiser' in given) nested['optimiser'] = completeOption(optimisers, given['optimiser'] as SpaceValue)
    if ('schedule' in given) nested['schedule'] = completeOption(schedules, given['schedule'] as SpaceValue)
  }
  return {
    ...(defaults(table.space.options[name] as DictSpace) as object),
    ...given,
    ...nested,
    kind: name,
  } as SpaceValue
}

/**
 * {@link solverConfigOf} for `smoothSolvers`.
 *
 * @param config - A configuration naming a solver and some of its knobs.
 * @returns The complete configuration, the other knobs at their defaults.
 * @example
 * ```ts
 * import { smoothSolverConfig } from 'omai-engine/optim'
 * smoothSolverConfig({ kind: 'bfgs' }) // => { damped: false, gradTol: 0.00001, kind: 'bfgs' }
 * ```
 */
export const smoothSolverConfig = (config: SpaceValue): SpaceValue => solverConfigOf(smoothSolvers, config)

/**
 * The solvers of a smooth objective as one slot: gradient descent (default), conjugate gradient, Newton, BFGS, L-BFGS,
 * coordinate descent and the stochastic `gradient` mode, each with its own knobs, all yielding the vector reached.
 *
 * @index table Smooth-objective solvers as one slot: gradient descent to L-BFGS.
 * @example
 * ```ts
 * import { smoothSolvers } from 'omai-engine/optim'
 * smoothSolvers.names // => ['gradientDescent', 'conjugateGradient', 'newton', 'bfgs', 'lbfgs', 'coordinateDescent', 'gradient']
 * smoothSolvers.modeOf({ kind: 'lbfgs' }).name // => 'lbfgs'
 * ```
 */
export const smoothSolvers: ModeTable<SmoothProblem, VectorParams> = modes(
  { gradientDescent, conjugateGradient, newton, bfgs, lbfgs, coordinateDescent, gradient },
  { label: 'solver', description: 'how the objective is minimised' },
)

/** The channels every smooth solver's state yields, whichever solver it is. */
export interface SolverReached {
  readonly x: Float64Array
  readonly value: number
  readonly grad: Float64Array
  readonly step: number
  /** The learning rate of the last step (the `gradient` mode only). */
  readonly lr?: number
}

/**
 * The channels of a fit that any solver of the slot writes, whatever its objective is called. Spread
 * {@link solverStepChannels} into a model's table of fit channels.
 */
export interface SolverStepChannels {
  /** The Euclidean norm of the gradient at the iterate, at each step. */
  readonly 'solver/gradNorm': Stepped<Tensor<'float64'>>
  /** The length of each step. */
  readonly 'solver/step': Stepped<Tensor<'float64'>>
  /** The learning rate of each step. The `gradient` mode has one; under every other solver the series is empty. */
  readonly 'solver/lr': Stepped<Tensor<'float64'>>
}

/** {@link SolverStepChannels} with the objective, for a model whose solver logs it under its own name. */
export interface SolverChannels extends SolverStepChannels {
  /** The objective at the iterate, at each step. */
  readonly 'solver/objective': Stepped<Tensor<'float64'>>
}

/**
 * The declarations of {@link SolverStepChannels}.
 *
 * @example
 * ```ts
 * import { solverStepChannels } from 'omai-engine/optim'
 * solverStepChannels['solver/lr'].written // => 'perStep'
 * ```
 */
export const solverStepChannels: ChannelTable<SolverStepChannels> = {
  'solver/gradNorm': stepChannel('the Euclidean norm of the gradient at the iterate', valueTypes.real(), 'lower'),
  'solver/step': stepChannel('the length of the step', valueTypes.real()),
  'solver/lr': onlyWhen('the gradient solver', stepChannel('the learning rate of the step', valueTypes.real())),
}

/**
 * The declarations of {@link SolverChannels}.
 *
 * @example
 * ```ts
 * import { solverChannels } from 'omai-engine/optim'
 * Object.keys(solverChannels)[0] // => 'solver/objective'
 * ```
 */
export const solverChannels: ChannelTable<SolverChannels> = {
  'solver/objective': stepChannel('the objective at the iterate', valueTypes.real(), 'lower'),
  ...solverStepChannels,
}

// ------------------------------------------------------------------------------------------- the minimiser's records

/**
 * What a minimiser records about one of its own steps, beside the objective, the gradient norm and the step length the
 * slot always has. Which of them a step has depends on the minimiser.
 */
export interface SolverRecord {
  /** Objective evaluations so far. */
  readonly evaluations?: number
  /** The multiple of the search direction the step took (the step size, for a fixed rule). */
  readonly stepFraction?: number
  /** The line search of the step: the step accepted and every trial point. */
  readonly lineSearch?: LineSearchRecord
  /** The curvature pair of the step, and whether the quasi-Newton update used it. */
  readonly curvature?: CurvaturePair
  /** Curvature pairs kept (L-BFGS). */
  readonly pairs?: number
  /** The coefficient of the previous direction in this one (conjugate gradient). */
  readonly conjugacy?: number
  /** The multiple of the identity added to the Hessian to make it positive definite (Newton). */
  readonly hessianShift?: number
  /** The largest change of a coordinate in the sweep (coordinate descent). */
  readonly maxChange?: number
  /** Times the step was halved before the objective stopped rising (IRLS). */
  readonly halvings?: number
  /** The largest coefficient change over the size of the coefficients (IRLS). */
  readonly relativeChange?: number
  /** The radius of the trust region (trust region). */
  readonly trustRadius?: number
  /** Actual over predicted reduction of the step (trust region). */
  readonly reductionRatio?: number
  /** Whether the step was taken, and its reduction ratio (trust region). */
  readonly stepOutcome?: { readonly accepted: boolean; readonly rho: number | null }
  /** Iterations of the trust-region subproblem (trust region). */
  readonly subproblemIterations?: number
  /** Conjugate gradient iterations of the step (Newton-CG). */
  readonly cgIterations?: number
}

/**
 * {@link SolverRecord} as channels of a fit: spread {@link solverRecordChannels} into a model's table of fit channels,
 * and give the slot `records: true`.
 */
export interface SolverRecordChannels {
  readonly 'solver/evaluations': CountSteps
  readonly 'solver/stepFraction': RealSteps
  readonly 'solver/lineSearch': Stepped<readonly LineSearchRecord[]>
  readonly 'solver/curvature': Stepped<readonly CurvaturePair[]>
  readonly 'solver/pairs': CountSteps
  readonly 'solver/conjugacy': RealSteps
  readonly 'solver/hessianShift': RealSteps
  readonly 'solver/maxChange': RealSteps
  readonly 'solver/halvings': CountSteps
  readonly 'solver/relativeChange': RealSteps
  readonly 'solver/trustRadius': RealSteps
  readonly 'solver/reductionRatio': RealSteps
  readonly 'solver/stepOutcome': Stepped<readonly NonNullable<SolverRecord['stepOutcome']>[]>
  readonly 'solver/subproblemIterations': CountSteps
  readonly 'solver/cgIterations': CountSteps
}

/**
 * The declarations of {@link SolverRecordChannels}. Each says which solver writes it.
 *
 * @example
 * ```ts
 * import { solverRecordChannels } from 'omai-engine/optim'
 * solverRecordChannels['solver/halvings'].when // => 'the irls solver'
 * ```
 */
export const solverRecordChannels: ChannelTable<SolverRecordChannels> = {
  'solver/evaluations': onlyWhen(
    'a solver that counts its evaluations',
    stepChannel('objective evaluations so far', valueTypes.integer()),
  ),
  'solver/stepFraction': onlyWhen(
    'a solver that steps along a direction',
    stepChannel('the multiple of the search direction the step took', valueTypes.real()),
  ),
  'solver/lineSearch': onlyWhen(
    'a solver with a line search',
    stepChannel(
      'the line search of the step: accepted step, evaluations and trial points',
      valueTypes.record({
        alpha: valueTypes.nullable(valueTypes.real()),
        success: valueTypes.flag(),
        evaluations: valueTypes.integer(),
        message: valueTypes.text(),
        trials: valueTypes.list(valueTypes.list(valueTypes.nullable(valueTypes.real()))),
      }),
    ),
  ),
  'solver/curvature': onlyWhen(
    'bfgs, lbfgs or owlqn',
    stepChannel(
      "the curvature pair of the step: s'y, |s| and |y|, and whether it was used",
      valueTypes.record({
        sy: valueTypes.real(),
        s: valueTypes.real(),
        y: valueTypes.real(),
        used: valueTypes.flag(),
        theta: valueTypes.real('the damping factor'),
      }),
    ),
  ),
  'solver/pairs': onlyWhen('the lbfgs solver', stepChannel('curvature pairs kept', valueTypes.integer())),
  'solver/conjugacy': onlyWhen(
    'the conjugateGradient solver',
    stepChannel('the coefficient of the previous direction in this one', valueTypes.real()),
  ),
  'solver/hessianShift': onlyWhen(
    'the newton solver',
    stepChannel('the multiple of the identity added to the Hessian', valueTypes.real()),
  ),
  'solver/maxChange': onlyWhen(
    'the coordinateDescent solver',
    stepChannel('the largest change of a coordinate in the sweep', valueTypes.real()),
  ),
  'solver/halvings': onlyWhen(
    'the irls solver',
    stepChannel('times the step was halved before the objective stopped rising', valueTypes.integer()),
  ),
  'solver/relativeChange': onlyWhen(
    'the irls solver',
    stepChannel('the largest coefficient change over the size of the coefficients', valueTypes.real()),
  ),
  'solver/trustRadius': onlyWhen('a trust region', stepChannel('the radius of the trust region', valueTypes.real())),
  'solver/reductionRatio': onlyWhen(
    'a trust region',
    stepChannel('actual over predicted reduction of the step', valueTypes.real()),
  ),
  'solver/stepOutcome': onlyWhen(
    'a trust region',
    stepChannel(
      'whether the step was taken, and its reduction ratio',
      valueTypes.record({ accepted: valueTypes.flag(), rho: valueTypes.nullable(valueTypes.real()) }),
    ),
  ),
  'solver/subproblemIterations': onlyWhen(
    'a trust region',
    stepChannel('iterations of the subproblem of the step', valueTypes.integer()),
  ),
  'solver/cgIterations': onlyWhen(
    'the Newton-CG solver',
    stepChannel('conjugate gradient iterations of the step', valueTypes.integer()),
  ),
}

/** The records a minimiser keeps: its metrics by their own names, and the messages that keep theirs. */
interface Kept {
  readonly metrics: Readonly<Record<string, keyof SolverRecord>>
  readonly messages: readonly (keyof SolverRecord)[]
}

const counted = { nfev: 'evaluations' } as const

/** By the minimiser's name, so that a mode of a model's own that happens to use one of these names is not read. */
const KEPT: Readonly<Record<string, Kept>> = {
  gradientDescent: { metrics: { ...counted, alpha: 'stepFraction' }, messages: ['lineSearch'] },
  conjugateGradient: { metrics: { ...counted, beta: 'conjugacy' }, messages: ['lineSearch'] },
  newton: { metrics: { ...counted, tau: 'hessianShift' }, messages: ['lineSearch'] },
  newtonCg: { metrics: { ...counted, cgIterations: 'cgIterations' }, messages: ['lineSearch'] },
  bfgs: { metrics: { ...counted, alpha: 'stepFraction' }, messages: ['lineSearch', 'curvature'] },
  lbfgs: { metrics: { ...counted, alpha: 'stepFraction', pairs: 'pairs' }, messages: ['lineSearch', 'curvature'] },
  owlqn: { metrics: { evaluations: 'evaluations', alpha: 'stepFraction' }, messages: ['curvature'] },
  coordinateDescent: { metrics: { ...counted, maxChange: 'maxChange' }, messages: [] },
  gradient: { metrics: counted, messages: [] },
  trustRegion: {
    metrics: {
      ...counted,
      radius: 'trustRadius',
      rho: 'reductionRatio',
      subproblemIterations: 'subproblemIterations',
    },
    messages: ['stepOutcome'],
  },
}

/**
 * A minimiser's own records of a step, read from what it observes. Numbers that are not finite are left out.
 *
 * @param minimiser - The minimiser's name (`Algorithm.name`): `newton`, `lbfgs`, `trustRegion` and the others. Any
 * other name has no records.
 * @param observation - What its `observe` reported of the state.
 * @returns The records under the names of {@link SolverRecord}.
 * @example
 * ```ts
 * import { solverRecordOf } from 'omai-engine/optim'
 * solverRecordOf('newton', { metrics: { loss: 1, tau: 0, nfev: 3 } }) // => { evaluations: 3, hessianShift: 0 }
 * solverRecordOf('em', { metrics: { nfev: 3 } }) // => {}
 * ```
 */
export function solverRecordOf(minimiser: string, observation: Observation | undefined): SolverRecord {
  const kept = KEPT[minimiser]
  if (kept === undefined || observation === undefined) return {}
  const out: Record<string, unknown> = {}
  for (const [own, name] of Object.entries(kept.metrics)) {
    const value = observation.metrics?.[own]
    if (value !== undefined && Number.isFinite(value)) out[name] = value
  }
  for (const m of observation.messages ?? []) {
    if ((kept.messages as readonly string[]).includes(m.kind)) out[m.kind] = m.payload
  }
  return out as SolverRecord
}

/**
 * The records a minimiser can report, as the channels of a trace schema, under the names of {@link SolverRecord}.
 *
 * @param minimiser - The minimiser's name.
 * @returns The metrics and messages to declare; none for a name that is not a minimiser's.
 * @example
 * ```ts
 * import { solverRecordSchema } from 'omai-engine/optim'
 * Object.keys(solverRecordSchema('lbfgs').messages) // => ['lineSearch', 'curvature']
 * ```
 */
export function solverRecordSchema(minimiser: string): {
  readonly metrics: Readonly<Record<string, MetricChannel>>
  readonly messages: Readonly<Record<string, MessageChannel>>
} {
  const kept = KEPT[minimiser]
  const declared = (name: keyof SolverRecord): { readonly description: string } => ({
    description: (solverRecordChannels as unknown as Record<string, { readonly description: string }>)[`solver/${name}`]
      ?.description as string,
  })
  const entries = (names: readonly (keyof SolverRecord)[]): Record<string, { readonly description: string }> =>
    Object.fromEntries(names.map((name) => [name, declared(name)]))
  return { metrics: entries(Object.values(kept?.metrics ?? {})), messages: entries(kept?.messages ?? []) }
}

/**
 * Write a step's records through a fit's writer: each one the record has, and only those switched on.
 *
 * @param write - The writer of a table that has {@link solverRecordChannels}.
 * @param record - The records of the step.
 * @example
 * ```ts
 * import { solverRecordChannels, writeSolverRecord } from 'omai-engine/optim'
 * import { channelWriter, defaultLogContext, recorder, startRun } from 'omai-engine/trace'
 * const rec = recorder()
 * const ctx = defaultLogContext(startRun(rec, { name: 'x', seed: 0, config: {} }), 0)
 * writeSolverRecord(channelWriter(ctx, solverRecordChannels), { halvings: 2 })
 * rec.events.flatMap((e) => (e.type === 'metric' ? [[e.name, e.value]] : [])) // => [['solver/halvings', 2]]
 * ```
 */
export function writeSolverRecord<F extends SolverRecordChannels>(write: ChannelWriter<F>, record: SolverRecord): void {
  const writer = write as unknown as (name: string, value: () => unknown) => void
  for (const [name, value] of Object.entries(record)) writer(`solver/${name}`, () => value)
}

/** The paths `loggedSolver` logs on every step, whichever solver. */
export type SolverPath = 'solver/objective' | 'solver/gradNorm' | 'solver/step'

/** The path only the `gradient` mode logs. */
export type GradientPath = 'solver/lr'

/**
 * The paths `loggedSolver` logs, for a method's contract. It is a fragment: spread it into the method's own contract
 * (`defineContract({ ...solverContract, 'model/loss': scalar() })`) and the method's paths include {@link SolverPath}.
 */
export const solverContract: Contract<unknown, SolverPath> = defineContract({
  'solver/objective': scalar({
    description: 'the objective at the iterate',
    direction: 'lower',
    quantity: 'objective',
  }),
  'solver/gradNorm': scalar({
    description: 'the Euclidean norm of the gradient at the iterate (the solvers stop on its infinity norm, `gradTol`)',
    direction: 'lower',
    quantity: 'stationarity',
  }),
  'solver/step': scalar({
    description: 'the length of the last step (or trust radius, as the solver calls it)',
    quantity: 'step',
  }),
})

/** The path only the `gradient` mode logs, for the contract of a method that can take it. */
export const gradientContract: Contract<unknown, GradientPath> = defineContract({
  'solver/lr': scalar({ description: 'the learning rate of the last step, from the optimiser and its schedule' }),
})

/**
 * A solver table's algorithm as a logged algorithm: the table's solver for the configuration, wrapped so each step
 * logs the objective, the gradient's norm and the step length (`solver/objective`, `solver/gradNorm`, `solver/step`),
 * and the learning rate where the solver has one (`solver/lr`), lets the model log what is its own from the iterate
 * (`extra`), and serialises the state for seeking. `loggedSolver` is this for `smoothSolvers`; a family with its own
 * table (`glmSolvers`) logs by the same convention through this.
 *
 * The algorithm's paths are the solver's ({@link SolverPath}, {@link GradientPath}) and the type parameter `K`, the
 * model's own, which `extra` may log; a method's contract must have all of them (the `gradient` mode logs
 * `solver/lr`, so spread {@link gradientContract} too unless the method excludes that mode). `K` is inferred from the
 * method's path type where the algorithm is returned from `make`.
 *
 * @param table - The table of modes, whose states carry `x`, `value`, `grad` and `step`.
 * @param problem - What the modes build over.
 * @param config - A value of the table's space.
 * @param key - The run's key.
 * @param extra - Called each step with the iterate and the state's channels, to log what the model adds.
 * @param options - `records: true` logs the minimiser's own records of each step too ({@link solverRecordChannels},
 * which the method's contract must have). Off by default, so that nothing new is written for a caller who did not ask.
 * @returns The algorithm.
 * @example
 * ```ts
 * import { loggedSolverOf, smoothSolvers } from 'omai-engine/optim'
 * import { key } from 'omai-engine/random'
 * import { square, sum, type Value } from 'omai-engine/tensor'
 * const problem = { objective: (x: Value) => sum(square(x)), x0: [3, 4] }
 * const algorithm = loggedSolverOf(smoothSolvers, problem, { kind: 'gradientDescent', step: 'fixed', learningRate: 0.25 }, key(0))
 * const seen: Record<string, number> = {}
 * algorithm.step(algorithm.init(key(0)), { log: (path: string, v: number) => { seen[path] = v }, key: key(1) } as never)
 * [algorithm.name, seen['solver/objective']] // => ['gradientDescent', 6.25]
 * ```
 */
export function loggedSolverOf<Problem, K extends string = never>(
  table: ModeTable<Problem, VectorParams>,
  problem: Problem,
  config: SpaceValue,
  key: Key,
  extra?: (x: Float64Array, ctx: StepContext<SolverPath | GradientPath | K>, reached: SolverReached) => void,
  options: { readonly records?: boolean } = {},
): Algorithm<unknown, SolverPath | GradientPath | K> {
  const inner = stallCompletes(table.make(problem, config, key))
  const paths = Object.keys(solverRecordChannels)
  // Observing costs a little, so it is done only when one of the records is asked for at this step.
  const record = (state: unknown, ctx: StepContext<string>): void => {
    if (!paths.some((path) => ctx.wants(path))) return
    const write = channelWriter(ctx, solverRecordChannels)
    writeSolverRecord(write, solverRecordOf(inner.name, inner.observe?.(state, ctx.t + 1)))
  }
  return {
    name: inner.name,
    config: config as Json,
    init: (k) => inner.init(k),
    step: (state, ctx) => {
      const next = inner.step(state, ctx)
      const r = next as SolverReached
      ctx.log('solver/objective', r.value)
      ctx.log('solver/gradNorm', dnrm2(r.grad))
      ctx.log('solver/step', r.step)
      if (r.lr !== undefined) ctx.log('solver/lr', r.lr)
      if (options.records === true) record(next, ctx as unknown as StepContext<string>)
      extra?.(r.x, ctx, r)
      return next
    },
    ...(inner.done === undefined ? {} : { done: inner.done }),
    ...(inner.reason === undefined ? {} : { reason: inner.reason }),
  }
}

/**
 * A minimiser as a model's fit, by the end-status rule: a line search that can make no further step short of the
 * gradient test (the minimisers' `stopped`) is the solver stopping before it converged, which nothing outside asked
 * for, so the fit ends `completed` with the solver's message. Every other end is the solver's own. The models of the
 * slot (`slotAlgorithm`, `loggedSolverOf`) end this way; a caller that runs a minimiser of the slot as a fit of its
 * own wraps it with this.
 *
 * @param algorithm - The minimiser (an algorithm a solver table made).
 * @returns The same algorithm, with a stall ending `completed` and its reason the stall's message.
 * @example
 * ```ts
 * import { stallCompletes } from 'omai-engine/optim'
 * const stalled = { name: 'lbfgs', config: {}, init: () => 0, step: (s: number) => s, done: () => 'stopped' as const, reason: () => 'line search failed' }
 * const fit = stallCompletes(stalled)
 * [fit.done?.(0, 3), fit.reason?.(0, 3, 'completed')] // => ['completed', 'line search failed']
 * ```
 */
export function stallCompletes<S, K extends string = string>(algorithm: Algorithm<S, K>): Algorithm<S, K> {
  const { done, reason } = algorithm
  if (done === undefined) return algorithm
  return {
    ...algorithm,
    done: (s, t) => {
      const status = done(s, t)
      return status === 'stopped' ? 'completed' : status
    },
    ...(reason === undefined
      ? {}
      : {
          // The solver words its own stall: ask it as it ended.
          reason: (s: S, t: number, status: RunStatus) =>
            reason(s, t, status === 'completed' && done(s, t) === 'stopped' ? 'stopped' : status),
        }),
  }
}

/**
 * A smooth solver as a logged algorithm: the library's minimiser for the configured solver, wrapped so each step
 * logs the objective, the gradient's norm and the step length (`solver/objective`, `solver/gradNorm`, `solver/step`),
 * and the learning rate where the solver has one (`solver/lr`, the `gradient` mode), lets the method log what is its own from the iterate (`extra`), and serialises its state for seeking.
 *
 * @param problem - The objective and the start.
 * @param config - A value of `smoothSolvers.space` (the tag and the chosen solver's knobs).
 * @param key - The run's key.
 * @param extra - Called each step with the iterate, to log what the method adds.
 * @param options - As {@link loggedSolverOf}.
 * @returns The algorithm, typed by the solver's paths and the method's own (`K`, see {@link loggedSolverOf}).
 * @example
 * ```ts
 * import { loggedSolver } from 'omai-engine/optim'
 * import { key } from 'omai-engine/random'
 * import { square, sum, type Value } from 'omai-engine/tensor'
 * const problem = { objective: (x: Value) => sum(square(x)), x0: [3, 4] }
 * const algorithm = loggedSolver(problem, { kind: 'gradientDescent', step: 'fixed', learningRate: 0.25 }, key(0))
 * const seen: Record<string, number> = {}
 * algorithm.step(algorithm.init(key(0)), { log: (path: string, v: number) => { seen[path] = v }, key: key(1) } as never)
 * seen['solver/objective'] // => 6.25
 * ```
 */
export function loggedSolver<K extends string = never>(
  problem: SmoothProblem,
  config: SpaceValue,
  key: Key,
  extra?: (x: Float64Array, ctx: StepContext<SolverPath | GradientPath | K>) => void,
  options: { readonly records?: boolean } = {},
): Algorithm<unknown, SolverPath | GradientPath | K> {
  return loggedSolverOf<SmoothProblem, K>(smoothSolvers, problem, config, key, extra, options)
}

/**
 * {@link loggedSolver} with the paths it logs in its schema, so that the tape of a run outside a session says what they
 * are and which is the objective. A caller that logs paths of its own through `extra` uses `loggedSolver` and declares
 * them with a contract.
 *
 * @param problem - The objective and the start.
 * @param config - A value of `smoothSolvers.space`.
 * @param key - The run's key.
 * @returns The algorithm, with `solverContract` (and `gradientContract` for the `gradient` mode) as its schema.
 * @example
 * ```ts
 * import { declaredSolver } from 'omai-engine/optim'
 * import { key } from 'omai-engine/random'
 * import { square, sum, type Value } from 'omai-engine/tensor'
 * const problem = { objective: (x: Value) => sum(square(x)), x0: [3, 4] }
 * const algorithm = declaredSolver(problem, { kind: 'newton' }, key(0))
 * Object.keys(algorithm.schema?.metrics ?? {}) // => ['solver/objective', 'solver/gradNorm', 'solver/step']
 * ```
 */
export function declaredSolver(
  problem: SmoothProblem,
  config: SpaceValue,
  key: Key,
): Algorithm<unknown, SolverPath | GradientPath> {
  // Only the stochastic mode logs a learning rate.
  const { kind } = config as { readonly kind: string }
  const paths = kind === 'gradient' ? { ...solverContract, ...gradientContract } : solverContract
  return { ...loggedSolver(problem, config, key), schema: withContract(channels({}), paths) }
}

/** What `loggedSolver`'s paths keep by default. */
export const solverDefaults: Readonly<Record<SolverPath, LogSpec>> = {
  'solver/objective': Log(),
  'solver/gradNorm': Log(),
  'solver/step': Log(),
}

/** What the `gradient` mode's learning-rate path keeps by default. */
export const gradientDefaults: Readonly<Record<GradientPath, LogSpec>> = {
  'solver/lr': Log(),
}
