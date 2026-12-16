/**
 * What the tensor layer knows about a recording (compiled gradients, `compileValueAndGrad` of `omai-engine/autodiff`):
 * the values of a recording stand for concrete tensors whose data may not be read, so a check that reads concrete
 * values goes through here to become a step of the recording. Outside a recording everything here does nothing.
 */

import { bind, definePrimitive, type Primitive } from './primitive.ts'
import type { Tensor } from './tensor.ts'
import { isTraced, type Value } from './traced.ts'

/**
 * Whether a value belongs to a recording, directly or underneath other traces (a reverse-mode value whose primal is a
 * recorded value). Nothing is read.
 *
 * @param x - A value.
 * @returns `true` when a recording stands for its data.
 * @concept function-transformations
 * @example
 * ```ts
 * import { isRecorded, tensor } from 'omai-engine/tensor'
 * isRecorded(tensor([1, 2])) // => false
 * ```
 */
export function isRecorded(x: Value): boolean {
  let v: Value | undefined = x
  while (v !== undefined && isTraced(v)) {
    if (v.trace.recording !== undefined) return true
    v = (v as { readonly primal?: Value }).primal
  }
  return false
}

type Fails = (inputs: readonly Tensor[]) => boolean

// Whether a recorded check has failed since the innermost `watchRecordedChecks` began.
let failed = false

const checkPrimitive: Primitive<Fails> = definePrimitive<Fails>({
  name: 'recordedCheck',
  abstractEval: () => [],
  impl: (xs, fails) => {
    if (fails(xs)) failed = true
    return []
  },
})

// The value underneath the traces that only carry a primal: the recorded value, or the concrete one.
function underneath(x: Value): Value | undefined {
  let v: Value | undefined = x
  while (v !== undefined && isTraced(v) && v.trace.recording === undefined) {
    v = (v as { readonly primal?: Value }).primal
  }
  return v
}

/**
 * A check of concrete values as a step of a recording. When some value is recorded, the check becomes a step that
 * raises a flag (seen by {@link watchRecordedChecks}) instead of throwing, the call is then computed the ordinary way,
 * and this returns `true`: the caller skips its own check. Otherwise it returns `false` and does nothing.
 *
 * @param values - The values the check reads.
 * @param fails - Whether the check fails, from the concrete values.
 * @returns `true` when the check was recorded.
 * @concept function-transformations
 * @example
 * ```ts
 * import { recordCheck, tensor } from 'omai-engine/tensor'
 * recordCheck([tensor(1)], () => true) // => false
 * ```
 */
export function recordCheck(values: readonly Value[], fails: Fails): boolean {
  if (!values.some(isRecorded)) return false
  const under = values.map(underneath)
  if (under.some((v) => v === undefined)) return false
  bind(checkPrimitive, under as Value[], fails)
  return true
}

/**
 * Run a function and say whether a recorded check failed while it ran.
 *
 * @param fn - The call.
 * @returns What it returned, and whether a check failed.
 * @concept function-transformations
 * @example
 * ```ts
 * import { watchRecordedChecks } from 'omai-engine/tensor'
 * watchRecordedChecks(() => 3) // => { value: 3, failed: false }
 * ```
 */
export function watchRecordedChecks<T>(fn: () => T): { readonly value: T; readonly failed: boolean } {
  const before = failed
  failed = false
  try {
    const value = fn()
    return { value, failed }
  } finally {
    failed = before
  }
}
