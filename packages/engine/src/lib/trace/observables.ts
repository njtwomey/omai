/**
 * The observability conformance check, in the style of `checkPrimitive`: a helper in the core that a test file in each domain
 * calls over a table of cases, one per method, so that what a method declares, what it emits and how it says it ended are
 * checked the same way for every method, and a new method cannot add a gap that an old one has fixed. A case is built
 * with `solverCase`, `onlineCase`, `bayesianCase`, `trainerCase`, `simulationCase`, `methodCase`, `contractCase`, `estimatorCase` or `pathCase` (the kind of method, and what is
 * run: an algorithm, a method run as a session, an estimator fitted, or a function that is handed a tracer);
 * `checkObservables` runs it and returns the problems, each a string that begins with the rule that found it
 * (`R2.shape: ...`). Rules R11 to R14 hold a run to what a session promises: the same seed gives the same tape, a past step
 * sought is exact, a fork on the same options continues exactly, and one on another seed draws anew where the steps are random
 * (`randomSteps`) and continues exactly where only the start is (`startOnly`). The rules, and which of them a kind of method needs, are one table, `observableRules`; the checklist they
 * enforce is in `docs/observability/README.md`. The helper is domain-agnostic and reads no file: the case tables, the
 * day-one exemptions and the completeness check against the agent index belong to the domains and to
 * `src/testing/observables.ts`.
 *
 * @index function Check one method against the observability rules; the case tables live in the domains.
 */

import type { Json } from '../base/index.ts'
import { type Key, key as makeKey } from '../random/index.ts'
import { dict } from '../space/index.ts'
import { type Algorithm, type RunResult, runAlgorithm } from './algorithm.ts'
import { checkpointEvery, resume, seek } from './checkpoint.ts'
import { type Contract, contractSchema, isPattern, Log, matchesPath, type Subscription } from './contract.ts'
import type { CheckpointEvent, EndEvent, Run, RunEvent, RunStatus, TraceEvent } from './events.ts'
import { type TracePolicy, tracePolicy } from './policy.ts'
import { metricsOfQuantity } from './query.ts'
import { channels, type MetricQuantity, type TraceSchema, validateAgainstSchema } from './schema.ts'
import { encodeState } from './serialise.ts'
import { type Config, defineMethod, type Method, type Mode, type Session, session } from './session.ts'
import { recorder, type Tracer } from './tracer.ts'

/**
 * The kind of a method, which decides which rules apply (see `observableRules`): a `solver` minimises or maximises a
 * function; an `estimator` is a fitted model; a `path` function returns a grid of fits (a regularisation path, a
 * cross-validation sweep); an `online` learner updates on each example it is given; a `bayesian` method keeps a posterior
 * or maximises an evidence; a `trainer` fits the weights of a neural network by minibatches, and must report its loss and
 * the global norm of its gradient (rule R3 reads a gradient norm, not a change, as its stop test); a `simulation` runs a
 * system forward (an integrator, a time-stepping solver, an automaton, a control loop) to a time or a step count, and has
 * no objective and no stop test of its own, so rule R3 does not apply to it.
 */
export type ObservableKind = 'solver' | 'estimator' | 'path' | 'online' | 'bayesian' | 'trainer' | 'simulation'

/** The rules, by the number the audit gave them (`docs/observability/optim-linear.md`, section 7). */
export type RuleId =
  | 'R0'
  | 'R1'
  | 'R2'
  | 'R3'
  | 'R4'
  | 'R5'
  | 'R6'
  | 'R7'
  | 'R8'
  | 'R9'
  | 'R10'
  | 'R11'
  | 'R12'
  | 'R13'
  | 'R14'

/**
 * Whether a rule applies to a kind of method: `required` (every case of the kind is checked; a case may drop a rule or
 * a part of it only with a reason in its `skip`), `optional` (checked when the case has what the rule needs, such as a
 * failure fixture, a contract or an estimator, and nothing is wrong when it has not), or not applicable, with the reason.
 */
export type Applicability = 'required' | 'optional' | { readonly na: string }

/** One rule of the table: what it checks, the checklist items it enforces, its parts and where it applies. */
export interface ObservableRule {
  readonly summary: string
  /** The items of the checklist (`docs/observability/README.md`, section 2) it enforces. */
  readonly checklist: string
  /** The parts of the rule: a problem is reported as `R2.shape`, and a case skips, or is exempt, by rule or by rule and part. */
  readonly parts: readonly string[]
  readonly kinds: Readonly<Record<ObservableKind, Applicability>>
}

const NO_EXPORT_TO_CHECK = 'an algorithm is run directly; only an estimator has a method and a contract of its own'

const NO_SESSION = 'a path function returns its grid of fits at once: there is no session to seek or fork'

/**
 * The rules and, for each kind of method, whether it applies: the one table behind the checks (the README prints it).
 *
 * @index table The observability rules, by kind of method: required, optional or not applicable.
 * @example
 * ```ts
 * import { observableRules } from 'omai-engine/trace'
 * observableRules.R1.kinds.solver // => 'required'
 * observableRules.R6.kinds.solver // => 'optional'
 * Object.keys(observableRules).length // => 15
 * ```
 */
export const observableRules: Readonly<Record<RuleId, ObservableRule>> = {
  R0: {
    summary: 'the case runs: building it and running it throw nothing',
    checklist: '-',
    parts: ['case'],
    kinds: {
      solver: 'required',
      estimator: 'required',
      path: 'required',
      online: 'required',
      bayesian: 'required',
      trainer: 'required',
      simulation: 'required',
    },
  },
  R1: {
    summary: 'declared equals emitted, on the root run',
    checklist: 'C9',
    parts: ['never-emitted', 'undeclared', 'schema'],
    kinds: {
      solver: 'required',
      estimator: 'required',
      path: 'optional',
      online: 'required',
      bayesian: 'required',
      trainer: 'required',
      simulation: 'required',
    },
  },
  R2: {
    summary:
      'metadata: every path described, a direction on objective and stationarity scalars, a shape on tensors, and the rest a ratchet',
    checklist: 'C7',
    parts: ['description', 'direction', 'shape', 'floor'],
    kinds: {
      solver: 'required',
      estimator: 'required',
      path: 'optional',
      online: 'required',
      bayesian: 'required',
      trainer: 'required',
      simulation: 'required',
    },
  },
  R3: {
    summary:
      'the method declares a metric of quantity objective and one of stationarity, gap, residual or change (a trainer: one of stationarity, its gradient norm)',
    checklist: 'S1, S2, S6, T1, T3',
    parts: ['objective', 'stop'],
    kinds: {
      solver: 'required',
      estimator: 'required',
      path: { na: 'a path function returns a grid of fits; the solver under each fit is a case of its own' },
      online: {
        na: 'an online learner has no iterate to be stationary at: its loss, regret and mistakes are per round (checklist O1)',
      },
      bayesian: 'required',
      trainer: 'required',
      simulation: {
        na: 'a simulation runs a system forward to a time or a step count: it has no objective and no stop test (what it conserves or measures is a state quantity, not an objective)',
      },
    },
  },
  R4: {
    summary:
      'the root run ends with a status of the vocabulary and, unless it converged, a reason; it ends converged with ' +
      'no reason only when it declares a stop quantity (a count or a budget ends completed), and never stopped (the ' +
      'checker stops nothing from outside)',
    checklist: 'C5, C6, S10, F1',
    parts: ['end', 'status', 'reason', 'converged', 'stopped'],
    kinds: {
      solver: 'required',
      estimator: 'required',
      path: 'required',
      online: 'required',
      bayesian: 'required',
      trainer: 'required',
      simulation: 'required',
    },
  },
  R5: {
    summary: 'with no tracer, observe is never called',
    checklist: 'C8',
    parts: [],
    kinds: {
      solver: 'required',
      estimator: 'required',
      path: { na: 'a path function has no observe of its own; the algorithms it runs are cases of their own' },
      online: 'required',
      bayesian: 'required',
      trainer: 'required',
      simulation: 'required',
    },
  },
  R6: {
    summary: 'with one path subscribed, no dear derived path is computed',
    checklist: 'C8',
    parts: [],
    kinds: {
      solver: 'optional',
      estimator: 'optional',
      path: 'optional',
      online: 'optional',
      bayesian: 'optional',
      trainer: 'optional',
      simulation: 'optional',
    },
  },
  R7: {
    summary:
      'a budget of two steps ends with a status of the vocabulary and a reason; a failure fixture ends diverged or failed with a reason',
    checklist: 'F1, F2',
    parts: ['budget', 'failure'],
    kinds: {
      solver: 'required',
      estimator: 'required',
      path: 'optional',
      online: 'required',
      bayesian: 'required',
      trainer: 'required',
      simulation: 'required',
    },
  },
  R8: {
    summary:
      'an estimator has a method, every derived and frame path of its contract is described, every cheap probe answers',
    checklist: 'E1, C7',
    parts: ['method', 'described', 'probe'],
    kinds: {
      solver: { na: NO_EXPORT_TO_CHECK },
      estimator: 'required',
      path: { na: 'a path function has no method or contract' },
      online: 'optional',
      bayesian: 'optional',
      trainer: 'optional',
      simulation: 'optional',
    },
  },
  R9: {
    summary:
      'completeness: every indexed algorithm and estimator of the domain has a case or a reason; every case names a real export',
    checklist: 'all',
    parts: ['index', 'export', 'case'],
    kinds: {
      solver: 'required',
      estimator: 'required',
      path: 'required',
      online: 'required',
      bayesian: 'required',
      trainer: 'required',
      simulation: 'required',
    },
  },
  R10: {
    summary:
      'no path has two events at one step in one run, and the series recorded once per step (per-layer beside global) share their step labels',
    checklist: 'C3',
    parts: ['duplicate', 'labels'],
    kinds: {
      solver: 'required',
      estimator: 'required',
      path: 'optional',
      online: 'required',
      bayesian: 'required',
      trainer: 'required',
      simulation: 'required',
    },
  },
  R11: {
    summary: 'the same seed gives the same tape: a second run of the case records the same events, timings aside',
    checklist: 'C11',
    parts: [],
    kinds: {
      solver: 'required',
      estimator: 'required',
      path: 'required',
      online: 'required',
      bayesian: 'required',
      trainer: 'required',
      simulation: 'required',
    },
  },
  R12: {
    summary: 'seek is exact: the state a session gives for a past step is the state of a fresh session advanced to it',
    checklist: 'C12',
    parts: [],
    kinds: {
      solver: 'required',
      estimator: 'required',
      path: { na: NO_SESSION },
      online: 'required',
      bayesian: 'required',
      trainer: 'required',
      simulation: 'required',
    },
  },
  R13: {
    summary: 'a fork with the same options continues exactly: it reaches the same step, status and state as the run',
    checklist: 'C13',
    parts: [],
    kinds: {
      solver: 'required',
      estimator: 'required',
      path: { na: NO_SESSION },
      online: 'required',
      bayesian: 'required',
      trainer: 'required',
      simulation: 'required',
    },
  },
  R14: {
    summary:
      'a fork on another seed draws anew where the steps draw random numbers (randomSteps) and continues exactly where only the start does (startOnly)',
    checklist: 'C13',
    parts: [],
    kinds: {
      solver: 'optional',
      estimator: 'optional',
      path: { na: NO_SESSION },
      online: 'optional',
      bayesian: 'optional',
      trainer: 'optional',
      simulation: 'optional',
    },
  },
}

/** What an estimator offers the check: `fit`, and for those on the log contract a `method` and a `session`. */
export interface EstimatorLike<D> {
  /** Fits, recording to the fitted model's own tape (`run`) the channels `logs` subscribes, with inner runs under `inner`. */
  fit(data: D, options?: { readonly logs?: Subscription; readonly inner?: TracePolicy; readonly key?: Key }): unknown
  /** The estimator's method on a dataset (every estimator of the library has one; rule R8 says so when it has not). */
  method?(data: D): unknown
  /**
   * A session of the fit on a dataset, under the estimator's own configuration. A fit of one call has a session of one
   * step (its method says `oneCall`), whose step holds the fit's own run.
   */
  session?(
    data: D,
    options?: {
      readonly logs?: Subscription
      readonly mode?: Mode
      readonly steps?: number
      readonly past?: boolean
      readonly key?: Key
    },
  ): unknown
}

/** What is run for a case. */
export type ObservableSubject =
  | { readonly type: 'algorithm'; readonly make: () => Algorithm<unknown> }
  | { readonly type: 'method'; readonly make: () => Method<unknown, Config, string>; readonly config?: Config }
  | {
      readonly type: 'estimator'
      readonly make: () => EstimatorLike<unknown>
      readonly data: unknown
    }
  | { readonly type: 'call'; readonly call: (tracer: Tracer, policy: TracePolicy) => unknown }

/** A fixture that must end badly: an algorithm that meets a non-finite objective, an infeasible program. */
export interface FailureFixture {
  readonly make: () => Algorithm<unknown>
  /** The statuses it may end with. */
  readonly status: readonly RunStatus[]
}

/**
 * One row of a domain's table: a method, how to run it, what to expect. Built with `solverCase` and the others, not by
 * hand. The id is the name of the export it exercises, then `:variant` when one export has several rows
 * (`loggedSolver:lbfgs`).
 */
export interface ObservableCase {
  readonly id: string
  readonly kind: ObservableKind
  /** The step budget of the main run. */
  readonly steps: number
  readonly subject: ObservableSubject
  readonly failure?: FailureFixture
  /** Rules, or parts of them (`R3.stop`), that do not apply to this method, each with the reason. */
  readonly skip: Readonly<Record<string, string>>
  /** The base or family the method is built on (`observableTrainer`), for exemptions that one cause in it explains. */
  readonly base?: string
  /** Whether its steps draw random numbers (minibatches, proposals, exploration), so a fork on another seed must differ. */
  readonly randomSteps?: boolean
  /** Whether its randomness is at the start only (its first state, what it builds), so a fork on another seed must not differ. */
  readonly startOnly?: boolean
}

/**
 * A fixture that must end badly: an algorithm built on a problem that cannot be solved (a non-finite objective, an
 * infeasible program). Rule R7 runs it and wants it to end `diverged` or `failed` (or the statuses given) with a reason.
 *
 * @param make - Builds the algorithm on the bad problem.
 * @param status - The statuses it may end with (default `diverged` or `failed`).
 * @returns The fixture.
 * @example
 * ```ts
 * import { failureFixture } from 'omai-engine/trace'
 * const halving = { name: 'halving', config: {}, init: () => 8, step: (x: number) => x / 2 }
 * failureFixture(() => halving).status // => ['diverged', 'failed']
 * ```
 */
export function failureFixture<S, K extends string>(
  make: () => Algorithm<S, K>,
  status: readonly RunStatus[] = ['diverged', 'failed'],
): FailureFixture {
  return { make: make as unknown as () => Algorithm<unknown>, status }
}

/** What a case may add: a step budget, a failure fixture and the rules that do not apply to it. */
export interface CaseOptions {
  /** The step budget of the main run (default 30). */
  readonly steps?: number
  /** A run that must end badly, with a reason (see {@link failureFixture}). */
  readonly failure?: FailureFixture
  /** Rules, or parts of them (`R3.stop`), that do not apply to this method, each with the reason. */
  readonly skip?: Readonly<Record<string, string>>
  /**
   * The base or family the method is built on (`observableTrainer`): an exemption may name it instead of each of its
   * cases, when one cause in the base explains them all.
   */
  readonly base?: string
  /**
   * The steps draw random numbers (minibatches, proposals, exploration, noise), not only the start: rule R14 then wants a
   * fork on another seed to leave the run.
   */
  readonly randomSteps?: boolean
  /**
   * The randomness is at the start only: the first state and what is built draw, the steps do not (a shuffle of every epoch
   * drawn with the first state counts as the start). Rule R14 then wants a fork on another seed to continue exactly like
   * the run, so that a step that starts to draw is seen.
   */
  readonly startOnly?: boolean
}

const DEFAULT_STEPS = 30

function caseOf(id: string, kind: ObservableKind, subject: ObservableSubject, options: CaseOptions): ObservableCase {
  return {
    id,
    kind,
    steps: options.steps ?? DEFAULT_STEPS,
    subject,
    ...(options.failure === undefined ? {} : { failure: options.failure }),
    skip: options.skip ?? {},
    ...(options.base === undefined ? {} : { base: options.base }),
    ...(options.randomSteps === true ? { randomSteps: true } : {}),
    ...(options.startOnly === true ? { startOnly: true } : {}),
  }
}

// The case holds an algorithm as an Algorithm<unknown>: its state and its paths are the algorithm's own business.
function algorithmCase<S, K extends string>(
  kind: ObservableKind,
  id: string,
  make: () => Algorithm<S, K>,
  options: CaseOptions,
): ObservableCase {
  return caseOf(id, kind, { type: 'algorithm', make: make as unknown as () => Algorithm<unknown> }, options)
}

/**
 * A case of kind `solver`: an algorithm that minimises or maximises a function, run with every channel recorded.
 *
 * @param id - The export it exercises, then `:variant` for another configuration of the same export.
 * @param make - Builds the algorithm on a small problem (a fresh one each time).
 * @param options - Step budget, failure fixture, rules that do not apply.
 * @returns The case.
 * @example
 * ```ts
 * import { solverCase } from 'omai-engine/trace'
 * const halving = { name: 'halving', config: {}, init: () => 8, step: (x: number) => x / 2 }
 * solverCase('halving', () => halving, { steps: 5 }).steps // => 5
 * ```
 */
export function solverCase<S, K extends string>(
  id: string,
  make: () => Algorithm<S, K>,
  options: CaseOptions = {},
): ObservableCase {
  return algorithmCase('solver', id, make, options)
}

/**
 * A case of kind `online`: a learner that updates on each example, a bandit, an expert-advice algorithm.
 *
 * @param id - The export it exercises, then `:variant`.
 * @param make - Builds the algorithm on a small stream.
 * @param options - Step budget, failure fixture, rules that do not apply.
 * @returns The case.
 * @example
 * ```ts
 * import { onlineCase } from 'omai-engine/trace'
 * const counter = { name: 'count', config: {}, init: () => 0, step: (n: number) => n + 1 }
 * onlineCase('count', () => counter, { steps: 3 }).kind // => 'online'
 * ```
 */
export function onlineCase<S, K extends string>(
  id: string,
  make: () => Algorithm<S, K>,
  options: CaseOptions = {},
): ObservableCase {
  return algorithmCase('online', id, make, options)
}

/**
 * A case of kind `trainer`: an algorithm that fits the weights of a neural network by minibatches (a training loop, a
 * meta-learning or adversarial loop). Beside the rules of a solver it must carry a gradient norm: a change of the weights
 * is not the stop test of a trainer (rule R3).
 *
 * @param id - The export it exercises, then `:variant` for another configuration of the same export.
 * @param make - Builds the algorithm on a small network and a few rows (a fresh one each time).
 * @param options - Step budget, failure fixture, rules that do not apply.
 * @returns The case.
 * @example
 * ```ts
 * import { trainerCase } from 'omai-engine/trace'
 * const counter = { name: 'count', config: {}, init: () => 0, step: (n: number) => n + 1 }
 * trainerCase('count', () => counter, { steps: 3 }).kind // => 'trainer'
 * ```
 */
export function trainerCase<S, K extends string>(
  id: string,
  make: () => Algorithm<S, K>,
  options: CaseOptions = {},
): ObservableCase {
  return algorithmCase('trainer', id, make, options)
}

/**
 * A case of kind `simulation`: an algorithm that runs a system forward in time or by a step count with nothing to minimise
 * and no tolerance to meet (a flow, a time-stepping PDE solver, an automaton, a control loop, an iterated map). Rule R3 does
 * not apply; what the rules ask of it is the rest: that it declares what it emits, says why it ended, ends `diverged` (not
 * `completed`) when the state leaves the finite numbers, and logs nothing when nobody is watching.
 *
 * @param id - The export it exercises, then `:variant` for another configuration of the same export.
 * @param make - Builds the algorithm on a small system (a fresh one each time).
 * @param options - Step budget, failure fixture, rules that do not apply.
 * @returns The case.
 * @example
 * ```ts
 * import { simulationCase } from 'omai-engine/trace'
 * const counter = { name: 'count', config: {}, init: () => 0, step: (n: number) => n + 1 }
 * simulationCase('count', () => counter, { steps: 3 }).kind // => 'simulation'
 * ```
 */
export function simulationCase<S, K extends string>(
  id: string,
  make: () => Algorithm<S, K>,
  options: CaseOptions = {},
): ObservableCase {
  return algorithmCase('simulation', id, make, options)
}

/**
 * A case of kind `bayesian`: an algorithm that keeps a posterior or maximises an evidence (the evidence counts as its
 * objective in rule R3).
 *
 * @param id - The export it exercises, then `:variant`.
 * @param make - Builds the algorithm on a small problem.
 * @param options - Step budget, failure fixture, rules that do not apply.
 * @returns The case.
 * @example
 * ```ts
 * import { bayesianCase } from 'omai-engine/trace'
 * const counter = { name: 'count', config: {}, init: () => 0, step: (n: number) => n + 1 }
 * bayesianCase('count', () => counter).kind // => 'bayesian'
 * ```
 */
export function bayesianCase<S, K extends string>(
  id: string,
  make: () => Algorithm<S, K>,
  options: CaseOptions = {},
): ObservableCase {
  return algorithmCase('bayesian', id, make, options)
}

/**
 * A case of a method run as a session: an algorithm that logs by a contract and has no schema of its own. The session
 * records every path of the contract.
 *
 * @param kind - The kind of method.
 * @param id - The export it exercises, then `:variant`.
 * @param make - Builds the method on a small problem.
 * @param options - Step budget, failure fixture, rules that do not apply, and the configuration of the session.
 * @returns The case.
 * @example
 * ```ts
 * import { dict } from 'omai-engine/space'
 * import { defineMethod, methodCase, scalar } from 'omai-engine/trace'
 * const make = () => ({ name: 'count', config: {}, init: () => 0, step: (n: number) => n + 1 })
 * const method = defineMethod({ name: 'count', config: dict({}), make, contract: { n: scalar({ description: 'the count' }) } })
 * methodCase('solver', 'count', () => method).id // => 'count'
 * ```
 */
export function methodCase<S, C extends Config, K extends string>(
  kind: ObservableKind,
  id: string,
  make: () => Method<S, C, K>,
  options: CaseOptions & { readonly config?: Partial<C> } = {},
): ObservableCase {
  return caseOf(
    id,
    kind,
    {
      type: 'method',
      make: make as unknown as () => Method<unknown, Config, string>,
      ...(options.config === undefined ? {} : { config: options.config as Config }),
    },
    options,
  )
}

/**
 * A case of an algorithm that logs by a contract and has no schema of its own (a line search, an online posterior): the
 * algorithm is wrapped in a method of that contract and run as a session, so every path of the contract is recorded.
 *
 * @param kind - The kind of method.
 * @param id - The export it exercises, then `:variant`.
 * @param make - Builds the algorithm on a small problem.
 * @param contract - The contract the algorithm logs by.
 * @param options - Step budget, failure fixture, rules that do not apply.
 * @returns The case.
 * @example
 * ```ts
 * import { contractCase, scalar } from 'omai-engine/trace'
 * const counter = { name: 'count', config: {}, init: () => 0, step: (n: number) => n + 1 }
 * contractCase('solver', 'count', () => counter, { n: scalar({ description: 'the count' }) }).id // => 'count'
 * ```
 */
export function contractCase<S, K extends string>(
  kind: ObservableKind,
  id: string,
  make: () => Algorithm<S, K>,
  contract: Contract<S, K>,
  options: CaseOptions = {},
): ObservableCase {
  return methodCase(kind, id, () => defineMethod<S, Config, K>({ name: id, config: dict({}), make, contract }), options)
}

/**
 * A case of an estimator: a fitted model, run through its session. A session of many steps is the tape the rules read;
 * a fit of one call (its session has one step, which holds the fit's run) is read through the fitted model's own run,
 * and its session is held to rules R8 and R11 to R14.
 *
 * @param id - The export it exercises, then `:variant`.
 * @param make - Builds the estimator, with its configuration.
 * @param data - The dataset it is fitted on.
 * @param options - Step budget, failure fixture, rules that do not apply; and `kind`, the checklist its rules are those
 *   of (default `estimator`; `online`, `bayesian` and `trainer` for estimators of those kinds).
 * @returns The case.
 * @example
 * ```ts
 * import { estimatorCase } from 'omai-engine/trace'
 * import { standardScaler } from 'omai-engine/learn/preprocessing'
 * estimatorCase('standardScaler', () => standardScaler(), { x: [[1], [3]] }).kind // => 'estimator'
 * ```
 */
export function estimatorCase<D>(
  id: string,
  make: () => EstimatorLike<D>,
  data: D,
  options: CaseOptions & { readonly kind?: 'estimator' | 'online' | 'bayesian' | 'trainer' } = {},
): ObservableCase {
  return caseOf(
    id,
    options.kind ?? 'estimator',
    { type: 'estimator', make: make as unknown as () => EstimatorLike<unknown>, data },
    options,
  )
}

/**
 * A case of kind `path`: a function that returns a grid of fits. It is handed a tracer and a policy to pass on; a function
 * that cannot take them leaves an empty tape, which is what rule R4 reports.
 *
 * @param id - The export it exercises.
 * @param call - Runs the function on a small problem, passing the tracer and the policy where it accepts them.
 * @param options - Rules that do not apply.
 * @returns The case.
 * @example
 * ```ts
 * import { pathCase } from 'omai-engine/trace'
 * pathCase('grid', () => [1, 2, 3]).kind // => 'path'
 * ```
 */
export function pathCase(
  id: string,
  call: (tracer: Tracer, policy: TracePolicy) => unknown,
  options: Pick<CaseOptions, 'skip' | 'base'> = {},
): ObservableCase {
  return caseOf(id, 'path', { type: 'call', call }, options)
}

/**
 * The policy a case is run under: every metric, tensor and message, frames, summaries, every step, no checkpoints.
 *
 * @example
 * ```ts
 * import { observablePolicy } from 'omai-engine/trace'
 * observablePolicy.metrics // => true
 * ```
 */
export const observablePolicy: TracePolicy = tracePolicy({
  metrics: true,
  tensors: true,
  roles: ['param', 'grad', 'state', 'activation', 'output'],
  messages: true,
  frames: true,
})

/**
 * The metadata a method declares, counted: scalars with a direction and with a unit, tensors with a shape, messages with
 * a payload. The ratchet of rule R2 holds a method to what it had.
 */
export interface MetadataCounts {
  readonly directions: number
  readonly units: number
  readonly shapes: number
  readonly payloads: number
}

/** What `inspectObservables` returns: the problems, and the metadata the method declares (none when it declares nothing). */
export interface ObservableInspection {
  readonly problems: readonly string[]
  readonly metadata: MetadataCounts | undefined
}

// The vocabulary of how a run ends, as a record, so a new status is a compile error here.
const VOCABULARY: Readonly<Record<RunStatus, true>> = {
  completed: true,
  converged: true,
  diverged: true,
  stopped: true,
  failed: true,
}

/**
 * The rule and part a problem belongs to: `R2.shape: tensor x has no shape` is `R2.shape`; `R5: ...` is `R5`.
 *
 * @param problem - A problem returned by `checkObservables`.
 * @returns Its rule key.
 * @example
 * ```ts
 * import { ruleOf } from 'omai-engine/trace'
 * ruleOf('R2.shape: tensor x has no shape') // => 'R2.shape'
 * ```
 */
export function ruleOf(problem: string): string {
  const at = problem.indexOf(':')
  return at < 0 ? problem : problem.slice(0, at)
}

// The rule of a key, without its part: R2.shape is R2.
const ruleIdOf = (key: string): RuleId => key.split('.')[0] as RuleId

const describeError = (e: unknown): string => (e instanceof Error ? e.message : String(e))

// ---------------------------------------------------------------------------------------------------------------------
// What a case produced, in one shape whichever way it was run.

// The session as the check reads it: what an estimator's session and a method's session have in common.
interface SessionLike {
  readonly t: number
  readonly contract: Contract<unknown>
  readonly method: Method<unknown, Config, string>
  readonly config: Config
  run(): Run
  probe(t: number, path: string): unknown
}

interface Tape {
  /** The events of the root run. */
  readonly events: readonly TraceEvent[]
  readonly end: EndEvent | undefined
  /** What the method declared: its schema, or its contract's, or what the run event recorded. */
  readonly declared: TraceSchema | undefined
  /** The session, for a method or an estimator. */
  readonly session: SessionLike | undefined
  /** The estimator fits in one call: the tape is the fitted model's own run, and the session has one step. */
  readonly oneCall?: boolean
  /** For a fit of one call, what every run on its tape declares (its own and its solvers' under it). */
  readonly whole?: TraceSchema
}

function tapeOf(all: readonly TraceEvent[], declared: TraceSchema | undefined, s?: SessionLike): Tape {
  const root = all.find((e): e is RunEvent => e.type === 'run' && e.parent === undefined)
  const events = root === undefined ? [] : all.filter((e) => e.runId === root.runId)
  const recorded = root?.channels === undefined ? undefined : (root.channels as unknown as TraceSchema)
  return {
    events,
    end: events.find((e): e is EndEvent => e.type === 'end'),
    declared: declared ?? recorded,
    session: s,
  }
}

// What every run of a tape declares, together: a plain fit's own channels and its solvers'.
function wholeSchema(all: readonly TraceEvent[]): TraceSchema | undefined {
  const declared = all.flatMap((e) =>
    e.type === 'run' && e.channels !== undefined ? [e.channels as unknown as TraceSchema] : [],
  )
  if (declared.length === 0) return undefined
  return channels({
    metrics: Object.assign({}, ...declared.map((s) => s.metrics)),
    tensors: Object.assign({}, ...declared.map((s) => s.tensors)),
    messages: Object.assign({}, ...declared.map((s) => s.messages)),
  })
}

// A method's session, run to its budget, as the check reads it (a session is typed by its state and paths).
function methodSession(
  method: Method<unknown, Config, string>,
  config: Config | undefined,
  steps: number,
  logs: Subscription,
): SessionLike {
  const options = {
    ...(config === undefined ? {} : { config }),
    logs,
    mode: 'eager' as const,
    steps,
    seed: 0,
    past: false,
  }
  return session(method, options) as unknown as SessionLike
}

// Runs the subject once with every channel on, for the given number of steps.
function runSubject(subject: ObservableSubject, steps: number): Tape {
  switch (subject.type) {
    case 'algorithm': {
      const algorithm = subject.make()
      const rec = recorder()
      runAlgorithm(algorithm, { maxSteps: steps, seed: 0, tracer: rec, policy: observablePolicy })
      return tapeOf(rec.run().events, algorithm.schema)
    }
    case 'method': {
      const s = methodSession(subject.make(), subject.config, steps, 'all')
      return tapeOf(s.run().events, contractSchema(s.contract), s)
    }
    case 'estimator': {
      const estimator = subject.make()
      const options = { logs: 'all' as const, mode: 'eager' as const, steps, past: false, key: makeKey(0) }
      const s = estimator.session?.(subject.data, options) as SessionLike | undefined
      if (s !== undefined && s.method.oneCall !== true) return tapeOf(s.run().events, contractSchema(s.contract), s)
      // A fit of one call is read through the fitted model's own run, which its session holds under its one step.
      const fitted = estimator.fit(subject.data, { logs: 'all', inner: observablePolicy, key: makeKey(0) })
      const all = (fitted as { readonly run?: Run }).run?.events ?? []
      const whole = wholeSchema(all)
      return {
        ...tapeOf(all, undefined, s),
        oneCall: true,
        ...(whole === undefined ? {} : { whole }),
      }
    }
    case 'call': {
      const rec = recorder()
      subject.call(rec, observablePolicy)
      return tapeOf(rec.run().events, undefined)
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// The rules.

// R1: declared equals emitted. A pattern of the contract (taps) and a derived path are not names the tape holds inline.
function declaredAgainstEmitted(tape: Tape, everyDeclared: boolean): string[] {
  const { declared, events } = tape
  const emitted = { metric: new Set<string>(), tensor: new Set<string>(), message: new Set<string>() }
  for (const e of events) {
    if (e.type === 'metric') emitted.metric.add(e.name)
    else if (e.type === 'tensor') emitted.tensor.add(e.name)
    else if (e.type === 'message') emitted.message.add(e.kind)
  }
  if (declared === undefined) {
    const any = emitted.metric.size + emitted.tensor.size + emitted.message.size > 0
    return any ? ['R1.schema: the method emits events and declares no schema or contract'] : []
  }
  const contract = tape.session?.contract ?? {}
  const derived = Object.entries(contract)
    .filter(([, source]) => source.kind === 'derived')
    .map(([path]) => path)
  const patterns = Object.keys(contract).filter(isPattern)
  const inContract = (name: string): boolean => derived.includes(name) || patterns.some((p) => matchesPath(p, name))
  // A typed channel that says only some configurations write it need not be on this run.
  const sometimes = (name: string): boolean => {
    const source = contract[name] as { readonly declared?: { readonly when?: string } } | undefined
    return source?.declared?.when !== undefined
  }
  const problems: string[] = []
  const missing = (kind: 'metric' | 'tensor' | 'message', names: readonly string[]): void => {
    for (const name of names)
      if (!emitted[kind].has(name) && !isPattern(name) && !sometimes(name))
        problems.push(`R1.never-emitted: ${kind} ${name} is declared and never emitted`)
  }
  if (everyDeclared) {
    missing('metric', Object.keys(declared.metrics))
    missing('tensor', Object.keys(declared.tensors))
    missing('message', Object.keys(declared.messages))
  }
  for (const problem of validateAgainstSchema(events, declared)) {
    if (!problem.startsWith('undeclared ')) problems.push(`R1.schema: ${problem}`)
    else if (!inContract(problem.split(' ')[2] ?? '')) problems.push(`R1.undeclared: ${problem}`)
  }
  return problems
}

// The metadata a schema carries, counted.
function metadataOf(schema: TraceSchema): MetadataCounts {
  const metrics = Object.values(schema.metrics)
  return {
    directions: metrics.filter((m) => m.direction !== undefined).length,
    units: metrics.filter((m) => m.unit !== undefined).length,
    shapes: Object.values(schema.tensors).filter((t) => t.shape !== undefined).length,
    payloads: Object.values(schema.messages).filter((m) => m.payload !== undefined).length,
  }
}

/** The quantities of which one way is better, so a metric that carries one declares a direction. */
const DIRECTED: ReadonlySet<MetricQuantity> = new Set<MetricQuantity>(['objective', 'stationarity', 'gap', 'residual'])

// R2: described; a direction on the quantities that need one; a shape on every tensor; no fall below the floor.
function metadataProblems(schema: TraceSchema, floor: MetadataCounts | undefined): string[] {
  const problems: string[] = []
  const described = (kind: string, name: string, description: string): void => {
    if (description.trim() === '') problems.push(`R2.description: ${kind} ${name} has no description`)
  }
  for (const [name, m] of Object.entries(schema.metrics)) {
    described('metric', name, m.description)
    if (m.quantity !== undefined && DIRECTED.has(m.quantity) && m.direction === undefined)
      problems.push(`R2.direction: metric ${name} is the ${m.quantity} and has no direction`)
  }
  for (const [name, t] of Object.entries(schema.tensors)) {
    described('tensor', name, t.description)
    if (t.shape === undefined) problems.push(`R2.shape: tensor ${name} has no shape`)
  }
  for (const [name, m] of Object.entries(schema.messages)) described('message', name, m.description)
  if (floor !== undefined) {
    const now = metadataOf(schema)
    for (const key of ['directions', 'units', 'shapes', 'payloads'] as const)
      if (now[key] < floor[key])
        problems.push(`R2.floor: the method lost metadata: ${key} fell from ${floor[key]} to ${now[key]}`)
  }
  return problems
}

// R3: the quantities a method declares. The evidence stands for the objective of a Bayesian method.
function quantityProblems(kind: ObservableKind, schema: TraceSchema): string[] {
  const has = (q: MetricQuantity): boolean => metricsOfQuantity(schema, q).length > 0
  const problems: string[] = []
  const evidence = kind === 'bayesian' && has('evidence')
  if (!has('objective') && !evidence)
    problems.push(`R3.objective: no metric has the quantity objective${kind === 'bayesian' ? ' or evidence' : ''}`)
  if (kind === 'trainer') {
    if (!has('stationarity'))
      problems.push('R3.stop: a trainer has no metric with the quantity stationarity (its gradient norm)')
  } else if (!has('stationarity') && !has('gap') && !has('residual') && !has('change'))
    problems.push('R3.stop: no metric has the quantity stationarity, gap, residual or change')
  return problems
}

// The quantities of a stop test: a run that declares one of them can end converged on its own.
const STOP_QUANTITIES: readonly MetricQuantity[] = ['stationarity', 'gap', 'residual', 'change']

// R4, and the end checks of R7's budget: the end event, its status and its reason. With the run's declared schema, R4
// also holds converged to the end-status rule: a run that counts (a metric of the quantity progress) and declares no stop
// quantity ended on its count, which is completed with a reason, unless its end gives the reason it converged (a
// composite whose members all converged).
function endProblems(rule: 'R4' | 'R7.budget', end: EndEvent | undefined, declared?: TraceSchema): string[] {
  const part = (p: string): string => (rule === 'R4' ? `R4.${p}` : rule)
  if (end === undefined) return [`${part('end')}: the root run has no end event on the tape`]
  if (!Object.hasOwn(VOCABULARY, end.status))
    return [`${part('status')}: the end status ${String(end.status)} is not in the vocabulary`]
  if (end.status !== 'converged' && (end.reason === undefined || end.reason.trim() === ''))
    return [`${part('reason')}: the run ended ${end.status} with no reason`]
  // The checker stops nothing from outside: a run of its own that ends stopped names the wrong actor (its own test ends
  // converged, a count or a budget completed).
  if (rule === 'R4' && end.status === 'stopped')
    return [
      'R4.stopped: the run ended stopped although nothing stopped it from outside: its own stop test ends converged, ' +
        'a count or a budget completed, with the reason',
    ]
  if (
    rule === 'R4' &&
    declared !== undefined &&
    end.status === 'converged' &&
    (end.reason === undefined || end.reason.trim() === '') &&
    metricsOfQuantity(declared, 'progress').length > 0 &&
    !STOP_QUANTITIES.some((q) => metricsOfQuantity(declared, q).length > 0)
  )
    return [
      'R4.converged: the run counts (progress) and ended converged with no reason and no stop quantity (stationarity, ' +
        'gap, residual or change): a count ends completed with a reason',
    ]
  return []
}

// R10: no path has two events at one step, and a series recorded once per step has the steps of the objective: a series
// with as many events as the objective whose steps are all those of the objective moved by the same amount (the per-layer
// series of a loop labelled with the step before the update, beside the global ones labelled with the step after it).
function stepLabelProblems(tape: Tape): string[] {
  const series = new Map<string, number[]>()
  for (const e of tape.events) {
    if (e.type !== 'metric' && e.type !== 'tensor') continue
    const key = `${e.type} ${e.name}`
    const steps = series.get(key)
    if (steps === undefined) series.set(key, [e.step])
    else steps.push(e.step)
  }
  const problems: string[] = []
  for (const [key, steps] of series) {
    const seen = new Set<number>()
    const again = steps.find((s) => seen.size === seen.add(s).size)
    if (again !== undefined) problems.push(`R10.duplicate: ${key} has two events at step ${again}`)
  }
  const objectives = tape.declared === undefined ? [] : metricsOfQuantity(tape.declared, 'objective')
  const count = (name: string): number => series.get(`metric ${name}`)?.length ?? 0
  const objective = objectives.filter((name) => count(name) > 1).sort((a, b) => count(b) - count(a))[0]
  const clock = objective === undefined ? undefined : series.get(`metric ${objective}`)
  if (objective === undefined || clock === undefined) return problems
  // A dear derived path is recorded on log-spaced steps, not once per step: on a short run its steps can line up with
  // the objective's moved by one, which says nothing about its labels.
  const contract = tape.session?.contract ?? {}
  const spaced = new Set(
    Object.entries(contract)
      .filter(([, source]) => source.kind === 'derived' && source.cost === 'dear')
      .map(([path]) => path),
  )
  const moved: string[] = []
  for (const [key, steps] of series) {
    if (key === `metric ${objective}` || steps.length !== clock.length) continue
    if (spaced.has(key.slice(key.indexOf(' ') + 1))) continue
    const by = (steps[0] ?? 0) - (clock[0] ?? 0)
    if (by !== 0 && steps.every((s, i) => s - (clock[i] ?? 0) === by)) moved.push(`${key} (${by > 0 ? '+' : ''}${by})`)
  }
  if (moved.length > 0) {
    const more = moved.length > 3 ? ` and ${moved.length - 3} more` : ''
    problems.push(
      `R10.labels: ${moved.slice(0, 3).join(', ')}${more} are recorded at the steps of the objective ${objective} moved by a constant`,
    )
  }
  return problems
}

// The algorithm with its observe counted.
function counting(algorithm: Algorithm<unknown>, counter: { calls: number }): Algorithm<unknown> {
  const observe = algorithm.observe
  if (observe === undefined) return algorithm
  return {
    ...algorithm,
    observe: (state, t) => {
      counter.calls += 1
      return observe(state, t)
    },
  }
}

// R5: with no tracer, observe is never called.
function unwatchedProblems(subject: ObservableSubject, steps: number, tape: Tape): string[] {
  const counter = { calls: 0 }
  if (subject.type === 'algorithm') runAlgorithm(counting(subject.make(), counter), { maxSteps: steps, seed: 0 })
  else {
    const base = subject.type === 'method' ? subject.make() : tape.session?.method
    if (base === undefined) return []
    const counted: Method<unknown, Config, string> = {
      ...base,
      make: (config, key) => counting(base.make(config, key), counter),
    }
    methodSession(counted, subject.type === 'method' ? subject.config : tape.session?.config, steps, 'off')
  }
  return counter.calls === 0 ? [] : [`R5: observe was called ${counter.calls} times with no tracer`]
}

// R6: with one scalar path subscribed, no dear derived path of the contract is computed.
function dearProblems(s: SessionLike, steps: number): string[] {
  const entries = Object.entries(s.contract)
  const one = entries.find(([path, source]) => source.kind === 'scalar' && !isPattern(path))
  if (one === undefined || !entries.some(([, source]) => source.kind === 'derived' && source.cost === 'dear')) return []
  let computed = 0
  const counted = Object.fromEntries(
    entries.map(([path, source]) => [
      path,
      source.kind === 'derived' && source.cost === 'dear'
        ? {
            ...source,
            compute: (state: unknown, args?: Json) => {
              computed += 1
              return source.compute(state, args)
            },
          }
        : source,
    ]),
  ) as Contract<unknown>
  methodSession({ ...s.method, contract: counted }, s.config, steps, { [one[0]]: Log() })
  return computed === 0 ? [] : [`R6: ${computed} dear derived paths were computed with only ${one[0]} subscribed`]
}

// R8: the contract of an estimator.
function estimatorProblems(subject: ObservableSubject, s: SessionLike | undefined): string[] {
  if (subject.type !== 'estimator') return []
  const problems: string[] = []
  const estimator = subject.make()
  if (estimator.method === undefined || estimator.session === undefined)
    problems.push('R8.method: the estimator has no method and session')
  if (s === undefined) return problems
  for (const [path, source] of Object.entries(s.contract)) {
    if ((source.kind === 'derived' || source.kind === 'frame') && source.description.trim() === '')
      problems.push(`R8.described: ${source.kind} path ${path} has no description`)
    if (source.kind !== 'derived' || source.cost === 'dear' || isPattern(path)) continue
    try {
      if (s.probe(s.t, path) === undefined) problems.push(`R8.probe: the cheap probe ${path} answers undefined`)
    } catch (e) {
      problems.push(`R8.probe: the cheap probe ${path} threw: ${describeError(e)}`)
    }
  }
  return problems
}

// R7's failure fixture: it must end with one of its statuses and a reason. A fixture whose step throws is a way to fail:
// the runner ends its tape `failed` with the message before the error goes on, so the tape is read as any other. One that
// cannot be built throws from `make`, and the case did not run (R0).
function failureProblems(failure: FailureFixture, steps: number): string[] {
  const rec = recorder()
  const algorithm = failure.make()
  let threw = false
  try {
    runAlgorithm(algorithm, { maxSteps: steps, seed: 0, tracer: rec, policy: observablePolicy })
  } catch {
    threw = true
  }
  const end = tapeOf(rec.run().events, undefined).end
  if (end === undefined)
    return [`R7.failure: the failure fixture ${threw ? 'threw and left' : 'ended and left'} no end event`]
  if (!failure.status.includes(end.status))
    return [`R7.failure: the failure fixture ended ${end.status}, expected ${failure.status.join(' or ')}`]
  return end.reason === undefined || end.reason.trim() === ''
    ? [`R7.failure: the failure fixture ended ${end.status} with no reason`]
    : []
}

// R11: the same seed gives the same tape. A tape is compared as text, event by event, with the timing messages left out
// (a clock is the one thing two runs may disagree on). Typed arrays, maps and sets are written out as their contents,
// non-finite numbers by name, so two equal tapes (or states) print alike.
function canonical(value: unknown): string {
  // Keys sorted, so a state rebuilt from a checkpoint (whose fields may come in another order) prints alike; an object
  // inside itself is a cycle, one met twice on different branches is written out twice, as a checkpoint has it.
  const within = new Set<object>()
  const walk = (x: unknown): unknown => {
    if (typeof x === 'number') return Number.isFinite(x) ? x : String(x)
    if (typeof x === 'bigint') return `${x}n`
    if (typeof x === 'function') return 'function'
    if (typeof x !== 'object' || x === null) return x
    if (ArrayBuffer.isView(x)) return Array.from(x as unknown as ArrayLike<number>, (v) => walk(v))
    if (within.has(x)) return 'cycle'
    within.add(x)
    let out: unknown
    if (x instanceof Map) out = ['Map', ...[...x.entries()].map(walk)]
    else if (x instanceof Set) out = ['Set', ...[...x.values()].map(walk)]
    else if (Array.isArray(x)) out = x.map(walk)
    else {
      const record = x as Readonly<Record<string, unknown>>
      out = Object.fromEntries(
        Object.keys(record)
          .sort()
          .filter((key) => record[key] !== undefined)
          .map((key) => [key, walk(record[key])]),
      )
    }
    within.delete(x)
    return out
  }
  return JSON.stringify(walk(value))
}

const untimed = (events: readonly TraceEvent[]): string[] =>
  events.filter((e) => !(e.type === 'message' && e.kind === 'timing')).map(canonical)

function repeatProblems(subject: ObservableSubject, steps: number, first: Tape): string[] {
  const a = untimed(first.events)
  const b = untimed(runSubject(subject, steps).events)
  const at = a.findIndex((line, i) => line !== b[i])
  if (at < 0 && a.length === b.length) return []
  const where = at < 0 ? `the second run has ${b.length} events, the first ${a.length}` : `event ${at} differs`
  const shown = at < 0 ? '' : `: ${(a[at] ?? '').slice(0, 120)} against ${(b[at] ?? '').slice(0, 120)}`
  return [`R11: two runs on seed 0 record different tapes (${where}${shown})`]
}

/** How many steps the session rules run: enough for a checkpoint, a seek and a fork on either side, and cheap. */
const SESSION_STEPS = 8

// The session as rules R12 to R14 use it: stepped, sought and forked, its states compared.
type SteppedSession = Session<unknown, Config, string>

// A session of the subject that records nothing but its checkpoints, on seed 0: for a method or an estimator that has
// one (an algorithm is checked through its checkpoints, below).
function subjectSession(subject: ObservableSubject, steps: number, past: boolean): SteppedSession | undefined {
  const options = { logs: 'off' as const, mode: 'live' as const, steps, past }
  switch (subject.type) {
    case 'method':
      return session(subject.make(), {
        ...options,
        ...(subject.config === undefined ? {} : { config: subject.config }),
        seed: 0,
      })
    case 'estimator': {
      const estimator = subject.make()
      if (estimator.session === undefined) return undefined
      return estimator.session(subject.data, { ...options, key: makeKey(0) }) as SteppedSession
    }
    case 'algorithm':
    case 'call':
      return undefined
  }
}

// A state as text: through the algorithm's codec (its own, or the generic one), or written out when no codec carries it.
function fingerprint(algorithm: Algorithm<unknown>, state: unknown): string {
  try {
    return canonical(encodeState(algorithm, state))
  } catch {
    return canonical(state)
  }
}

// R12, R13 and R14 on one session run to its budget: seek to the middle against a fresh session advanced there, a fork
// there on the same options against the run, and (for random steps) a fork there on another seed.
function sessionProblems(c: ObservableCase, runs: (key: string) => boolean): string[] {
  const steps = Math.min(c.steps, SESSION_STEPS)
  // A state the generic codec cannot carry cannot be checkpointed; such a session keeps no past and replays instead.
  let past = true
  let straight: SteppedSession | undefined
  try {
    straight = subjectSession(c.subject, steps, true)
    straight?.advance()
  } catch {
    past = false
    straight = subjectSession(c.subject, steps, false)
    straight?.advance()
  }
  // A session of one step (a fit of one call) is sought and forked at step 0, before its fit; any other from its middle.
  if (straight === undefined || straight.t < (straight.method.oneCall === true ? 1 : 2)) return []
  const s = straight
  const k = Math.floor(s.t / 2)
  const end = fingerprint(s.algorithm, s.state)
  const problems: string[] = []
  const check = (rule: string, what: string, f: () => string | undefined): void => {
    try {
      const problem = f()
      if (problem !== undefined) problems.push(`${rule}: ${problem}`)
    } catch (e) {
      problems.push(`${rule}: ${what} threw: ${describeError(e)}`)
    }
  }
  if (runs('R12'))
    check('R12', `seeking step ${k}`, () => {
      const fresh = subjectSession(c.subject, steps, past) as SteppedSession
      if (k > 0) fresh.advance({ steps: k })
      const same = fresh.t === k && fingerprint(s.algorithm, s.stateAt(k)) === fingerprint(fresh.algorithm, fresh.state)
      return same ? undefined : `the state sought at step ${k} differs from a fresh session advanced to ${k}`
    })
  if (runs('R13'))
    check('R13', `a fork at step ${k}`, () => {
      const fork = s.fork(k)
      fork.advance()
      const same = fork.t === s.t && fork.status === s.status && fingerprint(fork.algorithm, fork.state) === end
      return same
        ? undefined
        : `a fork at step ${k} on the same options ends unlike the run (step ${fork.t} against ${s.t})`
    })
  if (runs('R14') && (c.randomSteps === true || c.startOnly === true))
    check('R14', `a fork at step ${k} on seed 1`, () => {
      const fork = s.fork(k, { seed: 1 })
      fork.advance()
      const same = fork.t === s.t && fingerprint(fork.algorithm, fork.state) === end
      if (c.startOnly === true)
        return same
          ? undefined
          : `a fork at step ${k} on seed 1 leaves the run on seed 0, though its randomness is at the start only`
      return same
        ? `a fork at step ${k} on seed 1 continues exactly like the run on seed 0, though its steps are random`
        : undefined
    })
  return problems
}

// Whether a checkpoint holds a state: a run encodes its checkpoints when they are read, and one whose state the codec
// cannot carry fails then.
function encodes(checkpoint: CheckpointEvent): boolean {
  try {
    return checkpoint.state !== undefined
  } catch {
    return false
  }
}

// R12 to R14 for an algorithm run on its own: its checkpoints, every step, are what a session seeks and forks from. The
// state at the middle sought from them against a fresh run stopped there; a run resumed from the checkpoint there on the
// same seed against the run; and, for random steps, one resumed on seed 1. An algorithm whose state the codec cannot
// carry has no checkpoints, and nothing to seek: rule R11 alone holds it to its seed.
function checkpointProblems(
  c: ObservableCase,
  make: () => Algorithm<unknown>,
  runs: (key: string) => boolean,
): string[] {
  const steps = Math.min(c.steps, SESSION_STEPS)
  const rec = recorder()
  let straight: RunResult<unknown>
  try {
    straight = runAlgorithm(make(), { maxSteps: steps, seed: 0, tracer: rec, policy: checkpointEvery(1) })
  } catch {
    return []
  }
  if (straight.steps < 2) return []
  const algorithm = make()
  const k = Math.floor(straight.steps / 2)
  const tape = rec.run()
  // The run's own checkpoints, not those of the runs it starts inside its steps.
  const runId = tape.events.find((e) => e.type === 'run')?.runId
  const at = tape.events.find((e): e is CheckpointEvent => e.type === 'checkpoint' && e.runId === runId && e.step === k)
  if (at === undefined || !encodes(at)) return []
  const end = fingerprint(algorithm, straight.state)
  const problems: string[] = []
  const check = (rule: string, what: string, f: () => string | undefined): void => {
    try {
      const problem = f()
      if (problem !== undefined) problems.push(`${rule}: ${problem}`)
    } catch (e) {
      problems.push(`${rule}: ${what} threw: ${describeError(e)}`)
    }
  }
  if (runs('R12'))
    check('R12', `seeking step ${k}`, () => {
      const fresh = runAlgorithm(make(), { maxSteps: k, seed: 0 })
      const same = fingerprint(algorithm, seek(make(), tape, k, { seed: 0 })) === fingerprint(algorithm, fresh.state)
      return same ? undefined : `the state sought at step ${k} differs from a fresh run stopped at ${k}`
    })
  if (runs('R13'))
    check('R13', `resuming at step ${k}`, () => {
      const again = resume(make(), at, { seed: 0, maxSteps: steps - k, tracer: recorder(), policy: checkpointEvery(1) })
      const same = again.steps === straight.steps && again.status === straight.status
      return same && fingerprint(algorithm, again.state) === end
        ? undefined
        : `a run resumed at step ${k} on the same seed ends unlike the run (step ${again.steps} against ${straight.steps})`
    })
  if (runs('R14') && (c.randomSteps === true || c.startOnly === true))
    check('R14', `resuming at step ${k} on seed 1`, () => {
      const other = resume(make(), at, { seed: 1, maxSteps: steps - k, tracer: recorder(), policy: checkpointEvery(1) })
      const same = other.steps === straight.steps && fingerprint(algorithm, other.state) === end
      if (c.startOnly === true)
        return same
          ? undefined
          : `a run resumed at step ${k} on seed 1 leaves the run on seed 0, though its randomness is at the start only`
      return same
        ? `a run resumed at step ${k} on seed 1 continues exactly like the run on seed 0, though its steps are random`
        : undefined
    })
  return problems
}

// The subject of a case is what its kind says it is.
function subjectProblems(c: ObservableCase): string[] {
  const type = c.subject.type
  if (c.kind === 'estimator' && type !== 'estimator')
    return ['R0.case: a case of kind estimator needs an estimator subject']
  if (c.kind === 'path' && type !== 'call') return ['R0.case: a case of kind path needs a call subject']
  if (c.kind !== 'path' && type === 'call') return ['R0.case: only a case of kind path takes a call subject']
  if (c.randomSteps === true && c.startOnly === true) return ['R0.case: a case is randomSteps or startOnly, not both']
  return []
}

/**
 * Run one case and report what it found: the problems, each beginning with its rule (`R2.shape: tensor x has no shape`),
 * and the metadata the method declares. The case is run with every channel recorded (`observablePolicy`), once more with
 * no tracer (R5), once more with a budget of two steps (R7), and, where it has them, with a failure fixture and with one
 * path subscribed (R6). The rules and parts a case skips, and the rules that do not apply to its kind, are left out.
 *
 * @param c - The case.
 * @param floor - What the method declared when the ratchet was set; rule R2 reports a fall below it.
 * @returns The problems and the metadata counts.
 * @example
 * ```ts
 * import { inspectObservables, solverCase } from 'omai-engine/trace'
 * const halving = { name: 'halving', config: {}, init: () => 8, step: (x: number) => x / 2 }
 * Object.keys(inspectObservables(solverCase('halving', () => halving, { steps: 5 }))) // => ['problems', 'metadata']
 * ```
 */
export function inspectObservables(c: ObservableCase, floor?: MetadataCounts): ObservableInspection {
  const wrong = subjectProblems(c)
  if (wrong.length > 0) return { problems: wrong, metadata: undefined }
  const subject = c.subject
  const skipped = (key: string): boolean => Object.hasOwn(c.skip, key) || Object.hasOwn(c.skip, ruleIdOf(key))
  // Whether a rule runs: it applies to the kind (required, or optional with what it needs at hand) and the case keeps it.
  const runs = (key: string, available = true): boolean => {
    const cell = observableRules[ruleIdOf(key)].kinds[c.kind]
    return typeof cell !== 'object' && !skipped(key) && (cell === 'required' || available)
  }
  const problems: string[] = []
  const guard = (what: string, f: () => string[]): void => {
    try {
      problems.push(...f())
    } catch (e) {
      problems.push(`R0.case: ${what} threw: ${describeError(e)}`)
    }
  }
  let tape: Tape | undefined
  guard('the run', () => {
    tape = runSubject(subject, c.steps)
    return []
  })
  if (tape === undefined) return { problems, metadata: undefined }
  const t: Tape = tape
  const declared = t.declared
  const hasSession = t.session !== undefined
  const runnable = subject.type === 'algorithm' || subject.type === 'method' || hasSession
  // A fit of one call is read through its own run: one call, which declares every channel the estimator has (some only
  // for some configurations, and the solvers' under their own runs) and has no steps, so no objective or stop of its
  // own. Its channels are checked by its channel tests; here, that it writes only what it declares and ends.
  const plainFit = subject.type === 'estimator' && (!hasSession || t.oneCall === true)
  guard('R1', () => (runs('R1', declared !== undefined) ? declaredAgainstEmitted(t, !plainFit) : []))
  const described = plainFit ? (t.whole ?? declared) : declared
  guard('R2', () => (described !== undefined && runs('R2') ? metadataProblems(described, floor) : []))
  // A method that declares nothing declares no objective either, unless it has no tape at all (a plain estimator or a
  // path function: rule R4 reports that).
  guard('R3', () => {
    if (!runs('R3') || plainFit || (declared === undefined && subject.type === 'call')) return []
    return quantityProblems(c.kind, declared ?? channels({}))
  })
  guard('R4', () => (runs('R4') ? endProblems('R4', t.end, plainFit ? undefined : declared) : []))
  guard('R5', () => (runnable && runs('R5') ? unwatchedProblems(subject, c.steps, t) : []))
  guard('R6', () => (t.session !== undefined && runs('R6') ? dearProblems(t.session, 3) : []))
  guard('R7 (a budget of two steps)', () =>
    runnable && runs('R7.budget') ? endProblems('R7.budget', runSubject(subject, 2).end) : [],
  )
  guard('R7 (the failure fixture)', () =>
    c.failure !== undefined && runs('R7.failure') ? failureProblems(c.failure, c.steps) : [],
  )
  guard('R8', () => (subject.type === 'estimator' && runs('R8', true) ? estimatorProblems(subject, t.session) : []))
  guard('R10', () => (runs('R10') ? stepLabelProblems(t) : []))
  guard('R11', () => (runs('R11') ? repeatProblems(subject, c.steps, t) : []))
  guard('R12 to R14 (seek and fork)', () =>
    !(runs('R12') || runs('R13') || runs('R14', c.randomSteps === true || c.startOnly === true))
      ? []
      : subject.type === 'algorithm'
        ? checkpointProblems(c, subject.make, runs)
        : hasSession || subject.type === 'method'
          ? sessionProblems(c, runs)
          : [],
  )
  return {
    problems: problems.filter((p) => !skipped(ruleOf(p))),
    metadata: described === undefined ? undefined : metadataOf(described),
  }
}

/**
 * Check one case against the observability rules: the helper behind a domain's table of methods, as `checkPrimitive` is
 * behind its table of primitives.
 *
 * @param c - The case.
 * @param floor - The metadata counts the ratchet of rule R2 holds the method to.
 * @returns One string per problem, each beginning with the rule (and part) that found it; empty when the case conforms.
 * @index function Check one method against the observability rules; the case tables live in the domains.
 * @example
 * ```ts
 * import { checkObservables, ruleOf, solverCase } from 'omai-engine/trace'
 * const halving = { name: 'halving', config: {}, init: () => 8, step: (x: number) => x / 2 }
 * checkObservables(solverCase('halving', () => halving, { steps: 3 })).map(ruleOf) // => ['R3.objective', 'R3.stop']
 * ```
 */
export function checkObservables(c: ObservableCase, floor?: MetadataCounts): readonly string[] {
  return inspectObservables(c, floor).problems
}

/**
 * A group of day-one exemptions: the cases that fail one rule (or part of one) today, and why that is allowed. A case
 * stays in the list only while it fails the rule; when it passes, the test says to remove it, so the lists only shrink.
 */
export interface ObservableExemption {
  /** The rule or the part of one (`R2.shape`, `R4`). */
  readonly rule: string
  readonly why: string
  readonly cases: readonly string[]
}

/**
 * An exemption by base: one cause in a base or family (`observableTrainer`) that makes its cases fail one rule (or part
 * of one). It holds while one case of the base in the domain still fails the rule; the test says to remove it after.
 */
export interface ObservableBaseExemption {
  /** The rule or the part of one (`R2.shape`, `R14`). */
  readonly rule: string
  /** The `base` of the cases it covers. */
  readonly base: string
  readonly why: string
}

/**
 * What a domain keeps beside its case table: the exemptions, by rule, and the floors of the metadata ratchet (per case:
 * its id, then the scalars with a direction, the scalars with a unit, the tensors with a shape, the messages with a payload).
 * Generated by the test in a write mode (`docs/observability/README.md`), never written by hand.
 */
export interface ObservableExemptions {
  readonly rules: readonly ObservableExemption[]
  /** Exemptions by base: every case built on the base (its `base`) may fail the rule, for the one reason given. */
  readonly bases?: readonly ObservableBaseExemption[]
  readonly floors: readonly (readonly [
    id: string,
    directions: number,
    units: number,
    shapes: number,
    payloads: number,
  ])[]
}

/**
 * The export a case exercises: its id up to the first colon.
 *
 * @param id - The id of a case.
 * @returns The name of the export.
 * @example
 * ```ts
 * import { exportOf } from 'omai-engine/trace'
 * exportOf('linearModel:ridge') // => 'linearModel'
 * ```
 */
export function exportOf(id: string): string {
  return id.split(':')[0] ?? id
}

/**
 * R9, the completeness of a domain's table: every indexed method has a case or an entry of `notCovered` with a reason,
 * every case and every entry names a real export, an id is used once, and nothing is both covered and not covered.
 *
 * @param indexed - The names of the domain's methods in the agent index (`@index algorithm` and `@index estimator`).
 * @param cases - The domain's cases.
 * @param notCovered - The exports that have no case, each with the reason.
 * @param exports - What the domain exports (its barrel as a namespace).
 * @returns One string per problem; empty when the table is complete.
 * @example
 * ```ts
 * import { completenessProblems, solverCase } from 'omai-engine/trace'
 * const halving = { name: 'halving', config: {}, init: () => 8, step: (x: number) => x / 2 }
 * const cases = [solverCase('halving', () => halving)]
 * completenessProblems(['halving', 'other'], cases, {}, { halving: () => halving, other: () => halving })
 * // => ['R9.index: other is in the agent index and has no case and no notCovered entry']
 * ```
 */
export function completenessProblems(
  indexed: readonly string[],
  cases: readonly ObservableCase[],
  notCovered: Readonly<Record<string, string>>,
  exports: Readonly<Record<string, unknown>>,
): string[] {
  const problems: string[] = []
  const covered = new Set(cases.map((c) => exportOf(c.id)))
  const seen = new Set<string>()
  for (const c of cases) {
    if (seen.has(c.id)) problems.push(`R9.case: the id ${c.id} is used by two cases`)
    seen.add(c.id)
    if (exports[exportOf(c.id)] === undefined)
      problems.push(`R9.export: the case ${c.id} names ${exportOf(c.id)}, which the domain does not export`)
  }
  for (const [name, reason] of Object.entries(notCovered)) {
    if (exports[name] === undefined)
      problems.push(`R9.export: notCovered names ${name}, which the domain does not export`)
    if (reason.trim() === '') problems.push(`R9.case: notCovered ${name} has no reason`)
    if (covered.has(name)) problems.push(`R9.case: ${name} has a case and is also listed as not covered`)
  }
  for (const name of indexed)
    if (!covered.has(name) && !Object.hasOwn(notCovered, name))
      problems.push(`R9.index: ${name} is in the agent index and has no case and no notCovered entry`)
  return problems
}
