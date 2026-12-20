/**
 * Sessions of the bases: their options and their extra verbs. The options of an estimator's or an agent's session are
 * trace's `SessionOptions` less the two a base sets itself (`config` and `data`), so every option a session takes
 * (`checkpointEvery`, `past`, `start`, `seed`, `timing`, and any added later) reaches the session of every base;
 * `passedSessionOptions` is how a base passes them on and `fitOptionsOf` the fit options among them. `extendSession`
 * delegates a session's verbs one by one (`t`, `state` and `status` are getters, so no spread), `stop` among them, and
 * adds what a base offers beside them (the fitted value at a step, the agent at a step), keeping the extras on the
 * sessions forked from it.
 */

import type { Config, ForkOptions, Session, SessionOptions } from '../../trace/index.ts'
import type { FitOptions } from '../estimator.ts'

/**
 * The options of trace's `session` that a base sets itself and never takes from its caller: `config`, from the
 * hyperparameters, and `data`, the card of the dataset the method was made for. Every other session option is the
 * caller's, and every base passes it on (`session-options.test-d.ts` fails on one that a base drops).
 *
 * @example
 * ```ts
 * import type { BaseOwnedSessionOption } from 'omai-engine/estimator'
 * const owned: BaseOwnedSessionOption[] = ['config', 'data']
 * owned.length // => 2
 * ```
 */
export type BaseOwnedSessionOption = 'config' | 'data'

/**
 * The session options a base takes from its caller and passes on: trace's `SessionOptions`, less what the base owns.
 * `S` is the state a `start` gives, `K` the paths `logs` may name.
 *
 * @example
 * ```ts
 * import type { PassedSessionOptions } from 'omai-engine/estimator'
 * const options: PassedSessionOptions = { steps: 200, checkpointEvery: 50 }
 * options.checkpointEvery // => 50
 * ```
 */
export type PassedSessionOptions<S = unknown, K extends string = string> = Omit<
  SessionOptions<S, Config, K>,
  BaseOwnedSessionOption
>

/**
 * The fit options that are not session options: what a base reads itself (which channels a member keeps, the context
 * of its key, the caller's held-out rows) and never passes to the session.
 *
 * @example
 * ```ts
 * import type { FitOnlyOption } from 'omai-engine/estimator'
 * const name: FitOnlyOption = 'explain'
 * name // => 'explain'
 * ```
 */
export type FitOnlyOption = Exclude<keyof FitOptions, keyof SessionOptions<unknown, Config>>

// A fit option added to `FitOptions` that is not a session option fails to compile here until it is listed.
const FIT_ONLY: Readonly<Record<FitOnlyOption, true>> = {
  ctx: true,
  explain: true,
  member: true,
  members: true,
  validation: true,
}

// Every fit option, for the fit options among a session's.
const FIT_OPTIONS: Readonly<Record<keyof FitOptions, true>> = {
  ...FIT_ONLY,
  key: true,
  parent: true,
  logs: true,
  inner: true,
}

/** The entries of an options object whose names are (or are not) in a list. */
function picked(options: object, names: object, keep: boolean): Record<string, unknown> {
  return Object.fromEntries(Object.entries(options).filter(([name]) => Object.hasOwn(names, name) === keep))
}

/**
 * The options of a base's session to pass on to trace's `session`: every one the caller gave but the fit options a
 * base reads itself ({@link FitOnlyOption}). A base spreads them first and then sets what it owns (`config`) and what
 * it fills in when the caller left it out (the key, the step budget, what to keep), so an option trace adds reaches
 * the session without the base naming it.
 *
 * @param options - The caller's options of the session.
 * @returns The session options among them.
 * @example
 * ```ts
 * import { passedSessionOptions } from 'omai-engine/estimator'
 * passedSessionOptions({ steps: 40, checkpointEvery: 4, explain: false }) // => { steps: 40, checkpointEvery: 4 }
 * ```
 */
export function passedSessionOptions<S = unknown, K extends string = string>(
  options: PassedSessionOptions<S, K> & Partial<Pick<FitOptions, FitOnlyOption>>,
): PassedSessionOptions<S, K> {
  return picked(options, FIT_ONLY, false) as PassedSessionOptions<S, K>
}

/**
 * The fit options among a session's: what a fit inside the session's steps is given (the key, the context, what a
 * member keeps), without the options of the session itself (its interval of checkpoints, its start, its mode).
 *
 * @param options - The caller's options of the session.
 * @returns The fit options among them.
 * @example
 * ```ts
 * import { fitOptionsOf } from 'omai-engine/estimator'
 * fitOptionsOf({ steps: 40, checkpointEvery: 4, explain: false }) // => { explain: false }
 * ```
 */
export function fitOptionsOf(options: PassedSessionOptions & Omit<FitOptions, 'logs'>): FitOptions {
  return picked(options, FIT_OPTIONS, true) as FitOptions
}

/**
 * What a fork of a session may change: the `ForkOptions` of `Session.fork` under the name the estimator bases have always
 * given it. The bases pass the options on to the session they wrap, so a fork of an estimator's session is asked as any
 * session's is.
 *
 * @example
 * ```ts
 * import type { SessionForkOptions } from 'omai-engine/estimator'
 * const options: SessionForkOptions<{ readonly i: number }> = { seed: 3, edit: (state) => ({ ...state, i: 0 }) }
 * options.seed // => 3
 * ```
 */
export type SessionForkOptions<S = unknown, K extends string = string> = ForkOptions<S, K>

/**
 * A session with extra verbs, which its forks keep. The last parameter is the type of the session's paths.
 *
 * @example
 * ```ts
 * import type { SessionWith } from 'omai-engine/estimator'
 * type Counting = SessionWith<{ readonly i: number }, { readonly doubled: (t: number) => number }>
 * const doubled: Counting['doubled'] = (t) => 2 * t
 * doubled(3) // => 6
 * ```
 */
export type SessionWith<S, X, K extends string = string> = Omit<Session<S, Config, K>, 'fork'> &
  X & {
    fork(t: number, options?: ForkOptions<S, K>): SessionWith<S, X, K>
  }

/**
 * The session `s` with the verbs `extra` builds from it, on its forks too: `extra` is called again on each fork, so
 * the verbs read the fork's own steps. The estimator bases add `fittedAt` this way and the agent base `agentAt`; a
 * domain that wraps an estimator's fitted value wraps its session's `fittedAt` the same way.
 *
 * @param s - The session.
 * @param extra - The verbs to add, built from the session (or a fork of it).
 * @returns A session with the verbs of `s` and those of `extra`.
 * @example
 * ```ts
 * import { extendSession } from 'omai-engine/estimator'
 * import { defineMethod, scalar, session } from 'omai-engine/trace'
 * import { dict } from 'omai-engine/space'
 * const count = defineMethod({
 *   name: 'count', config: dict({}),
 *   make: () => ({ name: 'count', config: {}, init: () => 0, step: (s: number, ctx) => { ctx.log('n', s); return s + 1 } }),
 *   contract: { n: scalar() },
 * })
 * const s = extendSession(session(count, { mode: 'eager', steps: 3 }), (inner) => ({
 *   doubled: (t: number) => 2 * inner.stateAt(t),
 * }))
 * s.doubled(3) // => 6
 * s.fork(1).doubled(1) // => 2
 * ```
 */
export function extendSession<S, X extends object, K extends string = string>(
  s: Session<S, Config, K>,
  extra: (s: Session<S, Config, K>) => X,
): SessionWith<S, X, K> {
  return {
    method: s.method,
    config: s.config,
    seed: s.seed,
    algorithm: s.algorithm,
    contract: s.contract,
    get t() {
      return s.t
    },
    get state() {
      return s.state
    },
    get status() {
      return s.status
    },
    advance: s.advance,
    ...(s.stop === undefined ? {} : { stop: s.stop }),
    stateAt: s.stateAt,
    fork: (t, options) => extendSession(s.fork(t, options), extra),
    probe: s.probe,
    project: s.project,
    run: s.run,
    stepsOf: s.stepsOf,
    ...extra(s),
  }
}
