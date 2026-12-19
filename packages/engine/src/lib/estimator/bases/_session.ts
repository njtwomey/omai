/**
 * Sessions with extra verbs: `extendSession` delegates a session's verbs one by one (`t`, `state` and `status` are
 * getters, so no spread), `stop` among them, and adds what a base offers beside them (the fitted value at a step, the
 * agent at a step), keeping the extras on the sessions forked from it.
 */

import type { Config, ForkOptions, Session } from '../../trace/index.ts'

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

/** A session with extra verbs, which its forks keep. The last parameter is the type of the session's paths. */
export type SessionWith<S, X, K extends string = string> = Omit<Session<S, Config, K>, 'fork'> &
  X & {
    fork(t: number, options?: ForkOptions<S, K>): SessionWith<S, X, K>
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
