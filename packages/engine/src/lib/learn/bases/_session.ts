/**
 * Sessions with extra verbs: `extendSession` delegates a session's verbs one by one (`t`, `state` and `status` are
 * getters, so no spread), `stop` among them, and adds what a base offers beside them (the fitted value at a step, the
 * agent at a step), keeping the extras on the sessions forked from it.
 */

import type { Config, Session, Subscription, TracePolicy } from '../../trace/index.ts'

/**
 * What a fork of a session may change, as a trace session takes it (the `ForkOptions` of `Session.fork`): the seed the
 * steps draw from, knob values over the session's, what the fork records instead of what the session does (`logs`),
 * what runs inside its steps keeps (`inner`), and an `edit` of the state it starts from. The bases pass it on to the
 * session they wrap, so a fork of an estimator's session is asked as any session's is.
 *
 * @example
 * ```ts
 * import type { SessionForkOptions } from 'omai-engine/learn'
 * const options: SessionForkOptions<{ readonly i: number }> = { seed: 3, edit: (state) => ({ ...state, i: 0 }) }
 * options.seed // => 3
 * ```
 */
export interface SessionForkOptions<S = unknown, K extends string = string> {
  /** Draw the steps from this seed instead. */
  readonly seed?: number
  /** Knob values over the session's. */
  readonly config?: Partial<Config>
  /** What the fork keeps, instead of what the session does. */
  readonly logs?: Subscription<NoInfer<K>>
  /** What runs inside the fork's steps keep. */
  readonly inner?: TracePolicy | 'off'
  /** Change the state the fork starts from: it is handed a copy, and returns the state to go on from. */
  edit?(state: S): S
}

/** A session with extra verbs, which its forks keep. The last parameter is the type of the session's paths. */
export type SessionWith<S, X, K extends string = string> = Omit<Session<S, Config, K>, 'fork'> &
  X & {
    fork(t: number, options?: SessionForkOptions<S, K>): SessionWith<S, X, K>
  }

/** The session `s` with the verbs `extra` builds from it, on its forks too. */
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
