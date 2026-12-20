/**
 * The iterative base: an estimator whose fit is an `Algorithm` of the library run as a session, made with `observable`
 * (`observable.ts`), which requires the channel tables. A particular declares the algorithm over the data, how its state becomes parameters, the verbs those parameters give, and what the state
 * can tell beyond the solver's own channels; the base owns the loop, the `fit/iteration/end` event, restarts, the
 * solver's channels as `solver/...` paths, `model/params` and the kind's standard probes, serialisation, the
 * scikit-learn `fit` surface (a session run to completion with the method's defaults), the records' rows, and a
 * `session` to drive the same fit live, with `fittedAt(t)` for the fitted value at any reached step.
 *
 * @index structure Iterative base: an estimator whose fit is an Algorithm run live.
 */

import type { Json } from '../../base/index.ts'
import type { Exposition } from '../../exposition/index.ts'
import type { Key } from '../../random/index.ts'
import type { DictSpace } from '../../space/index.ts'
import type {
  Algorithm,
  Config,
  Contract,
  ForkOptions,
  Method,
  ProbeTable,
  Run,
  Session,
  Subscription,
  TimingChoice,
} from '../../trace/index.ts'
import type { Estimator, EstimatorKind, FitOptions, Fitted, FittedFacts, LearnData, Verbs } from '../estimator.ts'
import type { OptionSpec } from '../options.ts'
import type { KindPath, ModelProbeContext } from './kinds.ts'
import { extendSession, type PassedSessionOptions } from './session-verbs.ts'

/**
 * The paths of a session of the iterative base: the particular's own (`K`), the base's (`fit/iteration/end`,
 * `model/params`, the kind's probes) and the solver's channels (`solver/<name>`, named by the algorithm's schema at run
 * time, hence a template literal). With `K` left at `string` every path is allowed, as before.
 *
 * @example
 * ```ts
 * import type { IterativePath } from 'omai-engine/estimator'
 * type P = IterativePath<'tree/split'>   // 'tree/split' | 'fit/iteration/end' | 'model/params' | ... | `solver/${string}`
 * ```
 */
export type IterativePath<K extends string = string> =
  | K
  | 'fit/iteration/end'
  | 'model/params'
  | KindPath
  | `solver/${string}`

/**
 * What a particular method declares over the iterative base.
 *
 * The last parameter is the type of the paths the particular adds to the base's (`string` by default: unchecked). To
 * type them, in the file of the particular (the same mechanical steps as {@link defineContract}):
 *
 * 1. `export type FooPath = 'foo/a' | 'foo/b'` (template literals for computed parts).
 * 2. `contract(data, h): Contract<S, FooPath>` returning `defineContract({ ... })`.
 * 3. `algorithm(...): Algorithm<S, FooPath>`, so its `ctx.log`, `ctx.emit` and `ctx.wants` are checked; a library
 *    algorithm that is itself typed (`Algorithm<S, SolverPath>`) is returned as it is when its paths are in `FooPath`.
 * 4. Type `logs` and give the estimator its type: `IterativeEstimator<H, S, P, V, FooPath>`. The estimator's `method`
 *    and `session` then carry `IterativePath<FooPath>`: `logs:` keys and `probe` paths of a session are checked.
 *
 * The solver's channels (`solver/<name>` renames of the algorithm's `observe`) and the base's paths need no entry in
 * `FooPath`; only what the particular's algorithm logs by path and what its `contract` adds.
 */
export interface IterativeParticular<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  K extends string = string,
> {
  readonly name: string
  readonly kind: EstimatorKind
  /** The hyperparameters, with their defaults. */
  readonly defaults: H
  /**
   * What the options take where the defaults cannot say it (see `optionTable`: the words of an option that takes one
   * of a list, `'any'`, the kind of an option with no default); `{}` when the defaults say it all. With it, the
   * estimator checks the hyperparameters it is made with and keeps the table under its own `name`, so a factory, its
   * `with` and a clone in cross-validation check the same way and the names cannot disagree. Without it, a factory
   * calls `checkOptions` itself.
   */
  readonly options?: Partial<OptionSpec<H>>
  /** The knobs a demo or a search varies (the rest of `H` keeps its values). */
  readonly hyperSpace?: (hyper: H) => DictSpace
  /** The library's algorithm over the data: untouched solvers from `lib/`. */
  algorithm(data: LearnData, hyper: H, key: Key): Algorithm<S, K>
  /** The fitted parameters of a state (plain JSON, what `revive` rebuilds verbs from). */
  params(state: S, data: LearnData, hyper: H): P
  /** The verbs and facts of fitted parameters. */
  verbs(params: P, hyper: H): V
  /**
   * What the state can tell beyond the solver's channels: aliases, derived paths, events. A path of `K` that the solver
   * or a probe of `probes` gives is not listed again.
   */
  contract?(data: LearnData, hyper: H): Partial<Contract<S, K>>
  /**
   * The particular's own probes, as a table (see `probe`): each is given the data, the hyperparameters and the fitted
   * value of a state beside the state, and becomes a derived path of the contract with its arguments checked. A session
   * of an observable estimator types them (`ObservableSession.probe`).
   */
  readonly probes?: ProbeTable<S, ModelProbeContext<S, H>>
  /** Paths of the contract left out of a run, header and all: channels it records only when asked for. */
  readonly undeclared?: readonly string[]
  /** The step budget of a fit, which may depend on the data (default 10,000; the algorithm's `done` usually ends it sooner). */
  readonly maxSteps?: (hyper: H, data: LearnData) => number
  /** Restarts: how many, and which final state wins. */
  readonly restarts?: { readonly count: (hyper: H) => number; readonly better: (a: S, b: S) => boolean }
  /** Structural records from the final state (a tree, a coefficient table). */
  records?(state: S, data: LearnData, hyper: H): readonly Exposition[]
  /**
   * Step-like records from the tape; `undefined` when there is nothing to project (a fit leaves it out). A fit that
   * records its exposition also passes its final `state`, so that a record the state can give needs no tape.
   */
  readonly projections?: Readonly<
    Record<string, (run: Run, data: LearnData, hyper: H, state?: S) => Exposition | undefined>
  >
  /** What `fit` keeps by default (default nothing: the raw algorithm). */
  readonly logs?: Subscription<NoInfer<IterativePath<K>>>
  /** Time every fit and session, as the `timing` of a session (a model switches it on with its channels). */
  readonly timing?: TimingChoice
}

/** A fitted value of the iterative base: the fitted estimator, its records and the tape of its fit. */
export type IterativeFitted<P extends Json, V> = Fitted<P> &
  V & { readonly exposition: readonly Exposition[]; readonly run: Run }

/**
 * Options of {@link IterativeEstimator.session}: every option of trace's `session` but the two the base sets itself
 * (`config`, from the hyperparameters, and `data`; see {@link PassedSessionOptions}), and the fit options. So the
 * caller chooses what a fit cannot: `checkpointEvery` (how often the whole state is kept, for seeking and forking;
 * each checkpoint costs the size of the state), `past: false` (none: an earlier step is the run replayed from its
 * start), `start`, `timing`. What the base fills in when it is left out: the key (`key`, else `seed`, else the
 * context's for the estimator's name), `steps` (the estimator's budget), `mode` (`live`) and `logs` (the
 * estimator's). The first parameter is the type of the session's paths (`logs` keys are checked against it;
 * `string`: any), the second the state a `start` gives.
 */
export interface IterativeSessionOptions<K extends string = string, S = unknown>
  extends PassedSessionOptions<S, K>,
    Omit<FitOptions, 'logs'> {}

/**
 * A session of a fit on the iterative base: the session's verbs, plus the fitted value at any reached step. Its forks
 * are iterative sessions too. The last parameter is the type of the session's paths (see {@link IterativePath}).
 */
export interface IterativeSession<S, P extends Json, V extends Verbs & FittedFacts, K extends string = string>
  extends Session<S, Config, K> {
  /**
   * The fitted value at a step (the verbs of the kind, built from the parameters of `stateAt(t)`), so "the model at
   * step 40 on new data" is `fittedAt(40).predict(x)`. Any reached step, through the checkpoints; at the head, the
   * value `fit` would return.
   */
  fittedAt(t: number): Fitted<P> & V
  fork(t: number, options?: ForkOptions<S, K>): IterativeSession<S, P, V, K>
}

/**
 * An estimator on the iterative base: scikit-learn's surface, plus its method and a session of its fit. `K` is the
 * type of the paths the particular adds (see {@link IterativeParticular}); the method and the sessions carry it
 * together with the base's, `IterativePath<K>`. `L` is what a session's `logs` may name (those paths, unless an
 * estimator that declares every one of its channels names fewer).
 */
export interface IterativeEstimator<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  K extends string = string,
  L extends string = IterativePath<K>,
> extends Estimator<H, IterativeFitted<P, V>> {
  /** The method of this estimator on a dataset (to drive as a session, or to read its contract). */
  method(data: LearnData): Method<S, Config, IterativePath<K>>
  /** A session of the fit on a dataset: the tape to advance, seek, probe and fork, and the fitted value at any step. */
  session(data: LearnData, options?: IterativeSessionOptions<L>): IterativeSession<S, P, V, IterativePath<K>>
  with(changes: Partial<H>): IterativeEstimator<H, S, P, V, K, L>
}

/**
 * A session with the fitted value at any reached step: the session's verbs delegated one by one (`t`, `state` and
 * `status` are getters, so no spread), and `fittedAt(t)` the kind's verbs built from the state there. The bases that
 * run a library algorithm as a fit (iterative, trainer) share it; forks are fitted sessions too.
 *
 * @param s - The session.
 * @param fitted - The fitted value of a state under a configuration.
 * @returns The session with `fittedAt`.
 * @example
 * ```ts
 * import { fittedSession } from 'omai-engine/estimator'
 * import { defineMethod, session } from 'omai-engine/trace'
 * import { dict } from 'omai-engine/space'
 * const m = defineMethod({
 *   name: 'count', config: dict({}),
 *   make: () => ({ name: 'count', config: {}, init: () => 0, step: (s) => s + 1, serialise: (s) => s, deserialise: (j) => j }),
 *   contract: {},
 * })
 * const s = fittedSession(session(m, { steps: 5, mode: 'eager' }), (n) => ({ estimator: 'count', kind: 'other', params: { n } }))
 * s.fittedAt(3).params // => { n: 3 }
 * ```
 */
export function fittedSession<S, P extends Json, V extends Verbs & FittedFacts, K extends string = string>(
  s: Session<S, Config, K>,
  fitted: (state: S, config: Config) => Fitted<P> & V,
): IterativeSession<S, P, V, K> {
  return extendSession(s, (inner) => ({
    fittedAt: (t: number): Fitted<P> & V => fitted(inner.stateAt(t), inner.config),
  })) as IterativeSession<S, P, V, K>
}
