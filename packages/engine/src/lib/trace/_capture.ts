/**
 * How a checkpoint takes a state: `captureState` returns what `RunHandle.checkpoint` records, either the encoded JSON (when
 * the state cannot be copied, or checkpoints are asked to be eager) or a function that encodes a copy of the state the first
 * time the checkpoint is read; `expectCheckpointable` is the check a session makes on its first state, so that a state the
 * generic codec cannot carry fails when the session opens rather than at a later seek. Internal to `trace`: the stepper
 * marks checkpoints with it and a session starts a fork's tape with it.
 */

import { type Json, OmaiError } from '../base/index.ts'
import type { Algorithm } from './algorithm.ts'
import { copyState, decodeState, encodeState, stateFromJson, stateToJson } from './serialise.ts'

/** The `serialise` functions whose states the generic copy has refused: they are encoded at once from then on. */
const refused = new WeakSet<object>()

/**
 * Whether checkpoints are encoded when they are made, as they were before they became lazy: the environment variable
 * `OMAI_EAGER_CHECKPOINTS=1`, for finding out whether a `serialise` depends on more than its state (it would encode a later
 * value when run lazily) and for the tests that compare the two.
 */
export function eagerCheckpoints(): boolean {
  const env = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env
  return env?.['OMAI_EAGER_CHECKPOINTS'] === '1'
}

/** The error of a state that the generic codec cannot checkpoint, naming the algorithm and what to do. */
function uncheckpointable(name: string, why: string): OmaiError {
  return new OmaiError(
    'value',
    `${name}: its state cannot be checkpointed by the generic codec (${why}); give the algorithm serialise and deserialise, or run it without a past (a session with past: false, a policy without checkpoints)`,
  )
}

const messageOf = (error: unknown): string => (error instanceof Error ? error.message : String(error))

/**
 * Check that a state comes back the same through the algorithm's codec, so that seeking, forking and probing a past step
 * will work: for an algorithm with no codec of its own, the generic one must accept the state and give back one that
 * encodes to the same JSON. An algorithm with a codec of its own is trusted with it.
 *
 * @param algorithm - The algorithm.
 * @param state - A state it made (a session checks its first).
 * @throws OmaiError with code `value` naming the algorithm, when the generic codec refuses the state or changes it.
 */
export function expectCheckpointable<S>(algorithm: Algorithm<S>, state: S): void {
  if (algorithm.serialise !== undefined) return
  let encoded: string
  let again: string
  try {
    encoded = JSON.stringify(stateToJson(state))
    again = JSON.stringify(stateToJson(stateFromJson(JSON.parse(encoded) as Json)))
  } catch (error) {
    throw uncheckpointable(algorithm.name, messageOf(error))
  }
  if (encoded !== again) throw uncheckpointable(algorithm.name, 'it does not come back the same')
}

/**
 * A state's JSON through the algorithm's codec ({@link encodeState}), with the error of {@link expectCheckpointable} when
 * the generic codec refuses it.
 *
 * @param algorithm - The algorithm.
 * @param state - The state.
 * @returns Its JSON.
 */
export function encodeChecked<S>(algorithm: Algorithm<S>, state: S): Json {
  if (algorithm.serialise !== undefined) return algorithm.serialise(state)
  try {
    return stateToJson(state)
  } catch (error) {
    throw uncheckpointable(algorithm.name, messageOf(error))
  }
}

/**
 * A state of its own, as a checkpoint would give it back: a generic copy for an algorithm with no codec of its own, else
 * its codec there and back.
 *
 * @param algorithm - The algorithm.
 * @param state - The state.
 * @returns The copy.
 */
export function detachedState<S>(algorithm: Algorithm<S>, state: S): S {
  if (algorithm.serialise === undefined) return copyState(state)
  return decodeState(algorithm, copyState(encodeState(algorithm, state)))
}

/**
 * What to record for a checkpoint of `state`: a function that encodes the state when it is first read (a copy of it, so
 * later steps cannot change what is encoded), or the JSON itself when the state cannot be copied. The state is encoded by
 * the algorithm's own `serialise`, or by the generic codec when it has none. In order of preference: the algorithm's
 * `snapshot`; a generic copy (`copyState`).
 *
 * @param algorithm - The algorithm.
 * @param state - The state to checkpoint.
 * @returns The JSON, or a function that makes it.
 * @throws OmaiError with code `value` when the algorithm has no codec of its own and the generic one refuses the state.
 */
export function captureState<S>(algorithm: Algorithm<S>, state: S): Json | (() => Json) {
  const encode = (s: S) => (): Json => encodeChecked(algorithm, s)
  if (eagerCheckpoints()) return encodeChecked(algorithm, state)
  if (algorithm.snapshot !== undefined) return encode(algorithm.snapshot(state))
  const own = algorithm.serialise
  if (own === undefined || !refused.has(own)) {
    try {
      return encode(copyState(state))
    } catch (error) {
      // A map, a set, a function, a class instance or a cycle: not a state this copy can keep. With a codec of its own
      // the algorithm encodes it now, as before; without one there is nothing that could.
      if (own === undefined) throw uncheckpointable(algorithm.name, messageOf(error))
      refused.add(own)
    }
  }
  return encodeChecked(algorithm, state)
}
