/**
 * Compiled gradients. `compileValueAndGrad` records the array operations of one call of a function's value and gradient,
 * forward and backward together, and replays them on later calls, so the function's own code, the dispatcher, the shape
 * checks and the backward pass do not run again. The recording is compared with the ordinary gradient at a second point
 * before it is used and again every so often, and a call it cannot answer is computed the ordinary way
 * (`docs/design/compiled-gradients.md`).
 *
 * @index function Record a gradient's array operations once and replay them.
 */

import { allFinite, OmaiError } from '../base/index.ts'
import {
  type ArenaOptions,
  add,
  arange,
  cast,
  clone,
  cpu,
  type FixedKernel,
  inArena,
  isTensor,
  isTraced,
  mod,
  mul,
  type Primitive,
  reshape,
  retain,
  shapesEqual,
  sizeOf,
  sub,
  type Tensor,
  type Trace,
  type Traced,
  type TreeDef,
  treeFlatten,
  treeUnflatten,
  type Value,
  watchRecordedChecks,
} from '../tensor/index.ts'
import { claimTrace, transformDepth, withLevel } from './_level.ts'
import { valueAndGrad } from './transforms.ts'

/** Options of {@link compileValueAndGrad}. */
export interface CompileOptions extends ArenaOptions {
  /** Compare with the ordinary gradient again after this many replayed calls (default 1000, at least 1). */
  readonly checkEvery?: number
}

/** What a compiled function has done so far. */
export interface CompileReport {
  /**
   * `empty`: nothing recorded yet. `unverified`: recorded, not yet seen to agree at a second point, so every call is also
   * computed the ordinary way. `compiled`: calls are replayed. `refused`: every call is computed the ordinary way.
   */
  readonly state: 'empty' | 'unverified' | 'compiled' | 'refused'
  /** Why the recording was refused, or `null`. */
  readonly refusal: string | null
  /** The array operations in the recording, forward and backward. */
  readonly operations: number
  /** The operations that run a fixed-shape loop in place of their library kernel. */
  readonly loops: number
  /** Calls answered by the recording. */
  readonly replayed: number
  /** Calls answered by the ordinary gradient, the first among them. */
  readonly ordinary: number
  /** Comparisons of a replay with the ordinary gradient. */
  readonly compared: number
}

/** A function's value and gradient that records its operations once and replays them. */
export interface CompiledValueAndGrad<P> {
  (params: P): { readonly value: Value; readonly grad: P; readonly aux: undefined }
  /** What the recording has done so far. */
  report(): CompileReport
}

// A value of a recording: a slot with a shape and a dtype, and no data. Code that looks for data (`primalOf`, a read of
// `data`) refuses the recording, even where the error that follows is caught. A class, so that nothing which walks plain
// records reads the getters.
class RecordedValue implements Traced {
  readonly kind = 'traced'
  readonly trace: Trace
  readonly slot: number
  readonly dtype: Value['dtype']
  readonly shape: Value['shape']

  constructor(trace: Trace, slot: number, like: Tensor) {
    this.trace = trace
    this.slot = slot
    this.dtype = like.dtype
    this.shape = like.shape
  }

  get primal(): undefined {
    this.trace.recording?.refuse('a value was read while recording')
    return undefined
  }

  get data(): undefined {
    this.trace.recording?.refuse('the data of a value were read while recording')
    return undefined
  }
}

// The most elements an input or output of a step may have for it to run a fixed-shape loop. Measured on one Mac: up to
// this size every loop is faster than its kernel (by 1.1 to 20 times); from a few thousand elements the backend's loops
// over broadcast shapes and slices are the faster ones. It also bounds the storage a recording keeps.
const LOOP_LIMIT = 1024

interface Step {
  readonly run: (inputs: readonly Tensor[]) => readonly Tensor[]
  readonly inputs: readonly number[]
  readonly outputs: readonly number[]
  /** Where the step's inputs are gathered for `run`; emptied after it, so that nothing is held between calls. */
  readonly args: (Tensor | undefined)[]
  /** The slots no later step reads: cleared after this one, so a replay holds no more than the call it recorded. */
  readonly release: number[]
}

interface Recording {
  /** The slots before a call: the constants, and holes for the inputs and every intermediate. */
  readonly template: readonly (Tensor | undefined)[]
  readonly inputs: readonly number[]
  /** The value's slot, then one per leaf of the gradient. */
  readonly outputs: readonly number[]
  readonly steps: readonly Step[]
  /** The structure of the recorded argument (see `structureKey`). */
  readonly structure: string
  /** The recorded argument: a later call must have its shapes and dtypes. */
  readonly at: readonly Tensor[]
  /** The steps that run a fixed-shape loop, whose results the next call writes over. */
  readonly loops: number
  /** Set while the steps run: a step that called the same function again would write over the storage of this call. */
  running: boolean
}

// Record one call of the ordinary value and gradient: a trace under the reverse-mode one, whose values are slots. Every
// operation that reaches it is run by its kernel and noted; an operation on constants alone never reaches it, so it is
// computed once here and its result is a constant of the recording.
function record<P>(
  f: (params: P) => Value,
  leaves: readonly Tensor[],
  def: TreeDef,
): Recording | { readonly refusal: string } {
  return withLevel((level) => {
    const held: Tensor[] = []
    const constants = new Map<Tensor, number>()
    // The slots of `constants`: what they hold is the same on every call.
    const fixed = new Set<number>()
    const steps: Step[] = []
    let refusal: string | null = null
    let inKernel = false
    let loops = 0
    const refuse = (reason: string): void => {
      refusal ??= reason
    }
    const slotFor = (t: Tensor): number => held.push(t) - 1
    const constantSlot = (t: Tensor): number => {
      let slot = constants.get(t)
      if (slot === undefined) {
        slot = slotFor(t)
        constants.set(t, slot)
        fixed.add(slot)
      }
      return slot
    }
    const trace: Trace = claimTrace<Trace>({
      level,
      recording: { refuse },
      lift: (x) => {
        if (isTraced(x)) throw new OmaiError('not-differentiable', 'compile: cannot record another transformation')
        return new RecordedValue(trace, constantSlot(x), x)
      },
      process: <Q>(primitive: Primitive<Q>, inputs: readonly Traced[], params: Q): readonly Value[] => {
        if (inKernel) refuse(`a kernel computed with a value of the recording (${primitive.name})`)
        const from = inputs.map((x) => (x as RecordedValue).slot)
        inKernel = true
        let results: readonly Tensor[]
        try {
          results = primitive.impl(
            from.map((i) => held[i] as Tensor),
            params,
          )
        } catch (e) {
          // Caught or not by the code around it: a path taken on an error is a path taken on values.
          refuse(`${primitive.name} raised while recording`)
          throw e
        } finally {
          inKernel = false
        }
        const to = results.map(slotFor)
        const args = from.map((i) => held[i] as Tensor)
        const loop = loopFor(
          primitive,
          args,
          params,
          results,
          from.map((i) => fixed.has(i)),
        )
        if (loop !== null) loops++
        const run = loop ?? kernelOf(primitive, params)
        steps.push({ run, inputs: from, outputs: to, args: from.map(() => undefined), release: [] })
        return to.map((i) => new RecordedValue(trace, i, held[i] as Tensor))
      },
    })
    const inputs = leaves.map(slotFor)
    const traced = inputs.map((i) => new RecordedValue(trace, i, held[i] as Tensor))
    let run: { readonly value: ReturnType<ReturnType<typeof valueAndGrad<P>>>; readonly failed: boolean }
    try {
      run = watchRecordedChecks(() => valueAndGrad(f)(treeUnflatten(def, traced) as P))
    } catch (e) {
      return {
        refusal: refusal ?? `the function raised while recording: ${e instanceof Error ? e.message : String(e)}`,
      }
    }
    const { value: out, failed } = run
    const results = [out.value, ...treeFlatten(out.grad).leaves]
    const outputs = results.map((v) => (isTraced(v) ? (v as RecordedValue).slot : constantSlot(v as Tensor)))
    if (failed) refuse('a parameter check failed while recording')
    if (refusal !== null) return { refusal }
    release(steps, constants, outputs)
    const template = held.map((t, i) => (fixed.has(i) ? retain(t) : undefined))
    const at = leaves.map((t) => retain(t))
    return { template, inputs, outputs, steps, structure: structureKey(def), at, loops, running: false }
  })
}

// The library kernel of a step, made away from the recording run: a closure made in `record` would keep every array of
// that run alive for as long as the recording.
function kernelOf<Q>(primitive: Primitive<Q>, params: Q): FixedKernel {
  return (inputs) => primitive.impl(inputs, params)
}

// Mark, at each step, the computed slots that it is the last to read (or that nothing reads).
function release(steps: readonly Step[], constants: ReadonlyMap<Tensor, number>, outputs: readonly number[]): void {
  const kept = new Set([...constants.values(), ...outputs])
  const last = new Map<number, number>()
  steps.forEach((s, at) => {
    for (const slot of s.outputs) last.set(slot, at)
    for (const slot of s.inputs) last.set(slot, at)
  })
  for (const [slot, at] of last) if (!kept.has(slot)) steps[at]?.release.push(slot)
}

// The fixed-shape loop of a step, where its primitive has one, the sizes are small, and it gave here what the kernel gave.
function loopFor<Q>(
  primitive: Primitive<Q>,
  inputs: readonly Tensor[],
  params: Q,
  results: readonly Tensor[],
  constant: readonly boolean[],
): FixedKernel | null {
  if (primitive.fixed === undefined) return null
  if ([...inputs, ...results].some((t) => sizeOf(t.shape) > LOOP_LIMIT)) return null
  const loop = primitive.fixed(inputs, params, constant)
  return loop !== null && identical(loop(inputs), results) ? loop : null
}

function replay(r: Recording, leaves: readonly Tensor[]): Tensor[] {
  const slots = r.template.slice()
  for (let i = 0; i < leaves.length; i++) slots[r.inputs[i] as number] = leaves[i]
  for (const step of r.steps) {
    const { inputs, outputs, args, release: dead } = step
    for (let k = 0; k < inputs.length; k++) args[k] = slots[inputs[k] as number] as Tensor
    const out = step.run(args as Tensor[])
    for (let k = 0; k < outputs.length; k++) slots[outputs[k] as number] = out[k]
    for (let k = 0; k < inputs.length; k++) args[k] = undefined
    for (const slot of dead) slots[slot] = undefined
  }
  // A result may lie in a loop's storage, or be a constant of the recording: the caller gets a copy of its own.
  return r.outputs.map((i) =>
    r.loops > 0 || r.template[i] !== undefined ? clone(slots[i] as Tensor) : (slots[i] as Tensor),
  )
}

const isFiniteResult = (out: readonly Tensor[]): boolean => out.every((t) => allFinite(t.data as ArrayLike<number>))

// Equal to the bit (NaN equals NaN, -0 differs from 0).
function identical(a: readonly Tensor[], b: readonly Tensor[]): boolean {
  if (a.length !== b.length) return false
  return a.every((x, i) => {
    const y = b[i] as Tensor
    if (x.dtype !== y.dtype || x.shape.length !== y.shape.length || x.shape.some((n, k) => n !== y.shape[k]))
      return false
    for (let k = 0; k < x.data.length; k++) if (!Object.is(x.data[k], y.data[k])) return false
    return true
  })
}

// A single array, the usual argument of a target, costs nothing to compare.
const structureKey = (def: TreeDef): string => (def.kind === 'leaf' ? '' : JSON.stringify(def))

const matches = (r: Recording, def: TreeDef, leaves: readonly Tensor[]): boolean =>
  structureKey(def) === r.structure &&
  leaves.length === r.at.length &&
  leaves.every((l, i) => l.dtype === r.at[i]?.dtype && shapesEqual(l.shape, r.at[i]?.shape as Tensor['shape']))

// The second point of a new recording: each coordinate moved by between -0.15 and 0.35, by a fixed rule.
function secondPoint(x: Tensor): Tensor {
  const n = sizeOf(x.shape)
  const spread = mul(sub(mod(mul(arange(n), 0.6180339887498949), 1), 0.3), 0.5)
  return add(x, cast(reshape(spread, x.shape), x.dtype)) as Tensor
}

/**
 * A function's value and gradient, compiled: the first call records the array operations of an ordinary
 * `valueAndGrad`, later calls replay them on the new values. The gradient is the ordinary one to the bit. A recorded
 * operation of at most 1,024 elements runs a loop written for its shapes where its primitive has one
 * (`Primitive.fixed`), and its library kernel otherwise.
 *
 * `f` must be a function of its argument alone. A recording treats everything else as fixed: what `f` closes over,
 * random draws, and any side effect of its code, which does not run again. Code that reads a value of its argument
 * (`primalOf`) is never recorded, and every call of such a function is computed the ordinary way. A call is also
 * computed the ordinary way when a parameter check of a distribution fails, when a result is not finite, when the
 * argument's structure, shapes or dtypes differ from the recording's, and inside another transformation. A
 * recording is compared with the ordinary gradient at a second point before it is used and again every `checkEvery`
 * calls, and dropped for good when they differ.
 *
 * @param f - A function from a pytree of values to a scalar value.
 * @param options - `checkEvery`, and `arena` (see `valueAndGrad`).
 * @returns A function from a pytree to `{ value, grad }`, with `report()` to say what the recording has done.
 * @throws OmaiError with code `value` when `checkEvery` is not a positive integer, and whatever `valueAndGrad` throws.
 * @concept reverse-mode-autodiff
 * @index function A value and gradient that records its operations once and replays them.
 * @example
 * ```ts
 * import { compileValueAndGrad } from 'omai-engine/autodiff'
 * import { mul, sum, tensor, toArray, type Value } from 'omai-engine/tensor'
 * const f = compileValueAndGrad((w: Value) => sum(mul(w, w)))
 * toArray(f(tensor([1, 2])).grad) // => [2, 4]
 * toArray(f(tensor([3, 4])).grad) // => [6, 8]
 * f.report().replayed // => 1
 * ```
 */
export function compileValueAndGrad<P>(f: (params: P) => Value, options: CompileOptions = {}): CompiledValueAndGrad<P> {
  const every = options.checkEvery ?? 1000
  if (!(Number.isInteger(every) && every >= 1)) {
    throw new OmaiError('value', 'compileValueAndGrad: checkEvery must be a positive integer')
  }
  const arena: ArenaOptions = options.arena === undefined ? {} : { arena: options.arena }
  const direct = valueAndGrad(f, arena)
  let recording: Recording | null = null
  let refusal: string | null = null
  let verified = false
  let replayed = 0
  let ordinary = 0
  let compared = 0
  let since = 0

  type Result = { readonly value: Value; readonly grad: P; readonly aux: undefined }
  const plain = (params: P): Result => {
    ordinary++
    const { value, grad } = direct(params)
    return { value, grad, aux: undefined }
  }
  const flat = (r: Result): Tensor[] => [r.value, ...treeFlatten(r.grad).leaves] as Tensor[]
  const refuse = (reason: string): void => {
    refusal = reason
    recording = null
  }
  // The recording at these leaves, or null when it raised or a check failed in it.
  const attempt = (r: Recording, leaves: readonly Tensor[]): Tensor[] | null => {
    if (r.running) return null
    r.running = true
    try {
      const { value, failed } = watchRecordedChecks(() => inArena(() => replay(r, leaves), arena))
      return failed ? null : value
    } catch {
      return null
    } finally {
      r.running = false
    }
  }
  // Compare what the recording gave at `leaves` with the ordinary result there; a finite ordinary result it does not
  // give to the bit drops the recording.
  const compare = (out: readonly Tensor[] | null, truth: Result, leaves: readonly Tensor[]): void => {
    const want = flat(truth)
    if (!isFiniteResult(want) || recording === null) return
    compared++
    if (out === null) refuse('the recording raised, or failed a check, where the ordinary gradient is finite')
    else if (!identical(out, want)) refuse('the recording differs from the ordinary gradient')
    else {
      since = 0
      // Agreement at the recording point itself says nothing about what was fixed there.
      verified ||= !identical(leaves, recording.at)
    }
  }
  const first = (params: P, leaves: readonly Tensor[], def: TreeDef): Result => {
    const truth = plain(params)
    // Record where the gradient is finite; elsewhere there is nothing to compare a recording with.
    if (!isFiniteResult(flat(truth))) return truth
    const made = record(f, leaves, def)
    if ('refusal' in made) {
      refuse(made.refusal)
      return truth
    }
    recording = made
    compare(attempt(made, leaves), truth, leaves)
    if (refusal !== null) return truth
    const other = leaves.map(secondPoint)
    let there: Result
    try {
      there = plain(treeUnflatten(def, other) as P)
    } catch {
      // The second point is outside the function's domain: later calls are compared until one agrees.
      return truth
    }
    ordinary--
    compare(attempt(made, other), there, other)
    return truth
  }

  const call = (params: P): Result => {
    if (refusal !== null || transformDepth() > 0) return plain(params)
    const { leaves, def } = treeFlatten(params)
    if (!leaves.every((l) => isTensor(l) && l.backend === cpu && (l.dtype === 'float64' || l.dtype === 'float32'))) {
      return plain(params)
    }
    const at = leaves as Tensor[]
    if (recording === null) return first(params, at, def)
    if (!matches(recording, def, at)) return plain(params)
    const out = attempt(recording, at)
    if (verified && since < every && out !== null && isFiniteResult(out)) {
      replayed++
      since++
      return { value: out[0] as Value, grad: treeUnflatten(def, out.slice(1)) as P, aux: undefined }
    }
    const truth = plain(params)
    compare(out, truth, at)
    return truth
  }

  return Object.assign(call, {
    report: (): CompileReport => ({
      state: refusal !== null ? 'refused' : recording === null ? 'empty' : verified ? 'compiled' : 'unverified',
      refusal,
      operations: recording?.steps.length ?? 0,
      loops: recording?.loops ?? 0,
      replayed,
      ordinary,
      compared,
    }),
  })
}
