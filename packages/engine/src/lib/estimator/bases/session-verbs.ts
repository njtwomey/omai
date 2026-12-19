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
