/**
 * How a checkpoint takes a state: `captureState` returns what `RunHandle.checkpoint` records, either the encoded JSON (when
 * the state cannot be copied, or checkpoints are asked to be eager) or a function that encodes a copy of the state the first
 * time the checkpoint is read. Internal to `trace`: the stepper marks checkpoints with it and a session starts a fork's tape
 * with it.
 */

import type { Json } from '../base/index.ts'
import type { Algorithm } from './algorithm.ts'
import { copyState } from './serialise.ts'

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

/**
 * What to record for a checkpoint of `state`: a function that encodes the state when it is first read (a copy of it, so
 * later steps cannot change what is encoded), or the JSON itself when the state cannot be copied. In order of preference: the
 * state itself when the algorithm is `persistent`; the algorithm's `snapshot`; a generic copy (`copyState`).
 *
 * @param algorithm - An algorithm that serialises.
 * @param state - The state to checkpoint.
 * @returns The JSON, or a function that makes it.
 */
export function captureState<S>(algorithm: Algorithm<S>, state: S): Json | (() => Json) {
  const serialise = algorithm.serialise
  if (serialise === undefined) throw new Error('captureState: the algorithm does not serialise')
  const encode = (s: S) => (): Json => serialise.call(algorithm, s)
  if (eagerCheckpoints()) return serialise.call(algorithm, state)
  if (algorithm.persistent === true) return encode(state)
  if (algorithm.snapshot !== undefined) return encode(algorithm.snapshot(state))
  if (!refused.has(serialise)) {
    try {
      return encode(copyState(state))
    } catch {
      // A map, a set, a function, a class instance or a cycle: not a state this copy can keep, so encode it now, as before.
      refused.add(serialise)
    }
  }
  return serialise.call(algorithm, state)
}
