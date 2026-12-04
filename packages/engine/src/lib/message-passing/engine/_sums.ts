/**
 * The belief of a variable with many edges kept as a running sum. The belief a factor update reads is the sum of the messages of the
 * variable's edges, and adding them up again at every update makes a sweep cost the square of the number of factors that share the
 * variable (a shared mean, a hyperparameter with a hundred or a thousand observations). For the variables of an additive family with
 * `TRACKED_DEGREE` edges or more, a step instead keeps their sums and changes one by the difference of the message it wrote and the one it
 * replaced, so reading the belief or the belief without an edge costs the size of a message. A sum is the sum in another association than
 * the left-to-right one of `beliefOf`, so its last bits differ; each carries a running bound on its rounding error, and is added up exactly
 * again (the refresh) when the bound passes `DRIFT_BOUND` of its size, when a message is not finite, and at the end of every sweep. The
 * sums are a part of the state (`MpState.sums`, serialised with it, so a resumed run takes the steps the original took); a state whose
 * messages were not made by an engine step has none, and they are added up when first read. Fewer edges than `TRACKED_DEGREE` keep the
 * exact sum of every update (their bits are the ones of the pass over the edges). Internal to message passing.
 */

import type { CompiledGraph } from '../core/graph.ts'
import type { Eta } from '../core/types.ts'
import { zeroArray } from '../numerics/_arrays.ts'
import { beliefOf } from './cavity.ts'
import type { MpState } from './state.ts'

/** The number of edges from which the belief of a variable of an additive family is kept as a running sum. */
export const TRACKED_DEGREE = 64

/**
 * How large the bound on the rounding error of a running sum may grow, as a share of the entry it bounds, before the sum is added up
 * exactly again. The bound is a worst case (every update's error counted in one direction), so the error itself is smaller by about
 * the square root of the number of updates. At 1e-13 a variable of 250 to 8,000 edges is added up again every 100 to 400 updates (the
 * entries that cancel set the pace), which costs one pass over its edges, and the sum stays within 1e-12 of the left-to-right sum entry
 * by entry and as close to the true sum as that one is (errors of 1e-15 of the sum of the absolute values of the terms, against a
 * compensated sum, in `_sums.test.ts`).
 */
export const DRIFT_BOUND = 1e-13

/** The unit roundoff of a double: the relative error of one addition or subtraction. */
const UNIT_ROUNDOFF = 2 ** -53

/** The variables that keep a running sum, in order of variable index, and the slot of each (`-1` for the others). */
export interface Tracked {
  readonly variables: readonly number[]
  readonly slotOf: readonly number[]
}

const trackedGraphs = new WeakMap<CompiledGraph, Tracked>()

/**
 * The variables of a graph whose belief is kept as a running sum: those of an additive family with `TRACKED_DEGREE` edges or more.
 *
 * @param g - The compiled graph.
 * @returns The variables, and the slot of each variable in `MpState.sums`.
 */
export function trackedOf(g: CompiledGraph): Tracked {
  const known = trackedGraphs.get(g)
  if (known !== undefined) return known
  const variables = g.variables.flatMap((v, i) =>
    v.family.additive === true && v.edges.length >= TRACKED_DEGREE ? [i] : [],
  )
  const slots = new Map(variables.map((v, slot) => [v, slot] as const))
  const tracked: Tracked = { variables, slotOf: g.variables.map((_, i) => slots.get(i) ?? -1) }
  trackedGraphs.set(g, tracked)
  return tracked
}

/**
 * The rows of sums that were made together with an array of messages: a state's `sums` are used only with the messages they were made
 * with (the engine's step records the pair), so a state whose messages were copied and changed elsewhere (a structured or stochastic
 * run, a hand-built state) never reads sums that do not match them. A weak map, like the engine's other records of what an array holds.
 */
const madeWith = new WeakMap<object, object>()

/** A row of sums: the sum of the messages of a variable, then the bound on the rounding error of each entry. */
type Row = number[]

/**
 * The sums of one engine step: the rows it started from (those of its state, when they match its messages), updated as the step writes
 * messages, and handed to the state it makes. A row is copied the first time the step changes it, so the states before it keep theirs.
 */
export class RunningSums {
  readonly #g: CompiledGraph
  readonly #tracked: Tracked
  readonly #messages: readonly (readonly number[])[]
  readonly #rows: (Row | null)[]
  readonly #owned: boolean[]

  private constructor(
    g: CompiledGraph,
    tracked: Tracked,
    messages: readonly (readonly number[])[],
    rows: (Row | null)[],
  ) {
    this.#g = g
    this.#tracked = tracked
    this.#messages = messages
    this.#rows = rows
    this.#owned = rows.map(() => false)
  }

  /**
   * The sums for a step that starts from `previous` and writes into `messages` (a copy of `previous.messages` that the step changes).
   *
   * @param g - The compiled graph.
   * @param previous - The state the step starts from.
   * @param messages - The messages the step writes into.
   * @returns The sums, or `undefined` when no variable of the graph keeps one.
   */
  static of(
    g: CompiledGraph,
    previous: Pick<MpState, 'messages' | 'sums'>,
    messages: readonly (readonly number[])[],
  ): RunningSums | undefined {
    const tracked = trackedOf(g)
    if (tracked.variables.length === 0) return undefined
    const carried = previous.sums !== undefined && madeWith.get(previous.messages) === previous.sums
    const rows: (Row | null)[] = carried
      ? (previous.sums as readonly (Row | null)[]).slice()
      : tracked.variables.map(() => null)
    return new RunningSums(g, tracked, messages, rows)
  }

  /** The row of a tracked slot, added up from the messages when it has not been made. */
  #row(slot: number): Row {
    const row = this.#rows[slot]
    if (row !== null && row !== undefined) return row
    return this.#exact(slot)
  }

  /** The row of a slot made again from the messages: the exact sum of the variable's edges, with no error bound. */
  #exact(slot: number): Row {
    const variable = this.#tracked.variables[slot] as number
    const sum = beliefOf(this.#g, this.#messages, variable)
    const row = [...sum, ...zeroArray(sum.length)]
    this.#rows[slot] = row
    this.#owned[slot] = true
    return row
  }

  /**
   * The belief of a variable, from its running sum.
   *
   * @param variable - The variable's index.
   * @returns A new array, or `undefined` when the variable keeps no sum.
   */
  belief(variable: number): Eta | undefined {
    const slot = this.#tracked.slotOf[variable] as number
    if (slot < 0) return undefined
    const row = this.#row(slot)
    return row.slice(0, row.length / 2)
  }

  /**
   * The belief of a variable without the message of one edge: its running sum less the message the edge has now (the same subtraction
   * as the cavity of a unit power).
   *
   * @param variable - The variable's index.
   * @param edge - The edge, one of the variable's.
   * @returns A new array, or `undefined` when the variable keeps no sum.
   */
  without(variable: number, edge: number): Eta | undefined {
    const slot = this.#tracked.slotOf[variable] as number
    if (slot < 0) return undefined
    const row = this.#row(slot)
    const own = this.#messages[edge] as Eta
    const k = row.length / 2
    const out = row.slice(0, k)
    for (let i = 0; i < k; i++) out[i] = (out[i] as number) - (own[i] ?? 0)
    return out
  }

  /**
   * Take a message that has been written into the step's messages into the sum of its variable: the sum changes by the difference of
   * the new message and the one it replaced, and the bound on its rounding error by what that addition can lose. When the bound passes
   * `DRIFT_BOUND` of an entry, or an entry is not finite, the sum is added up exactly again.
   *
   * @param edge - The edge written.
   * @param old - The message it had.
   * @param next - The message it has now (already in the messages).
   */
  moved(edge: number, old: Eta, next: Eta): void {
    if (old === next) return
    const slot = this.#tracked.slotOf[(this.#g.edges[edge] as CompiledGraph['edges'][number]).variable] as number
    if (slot < 0) return
    const previous = this.#rows[slot]
    // A row not made yet is added up from the messages when it is first read, and they hold the new message.
    if (previous === null || previous === undefined) return
    const row = this.#owned[slot] === true ? previous : previous.slice()
    this.#rows[slot] = row
    this.#owned[slot] = true
    const k = row.length / 2
    let exact = false
    for (let i = 0; i < k; i++) {
      const change = (next[i] ?? 0) - (old[i] ?? 0)
      if (change === 0) continue
      const sum = (row[i] as number) + change
      const bound = (row[k + i] as number) + UNIT_ROUNDOFF * (Math.abs(change) + Math.abs(sum))
      row[i] = sum
      row[k + i] = bound
      if (!(bound <= DRIFT_BOUND * Math.abs(sum))) exact = true
    }
    if (exact) this.#exact(slot)
  }

  /**
   * Replace the sums by the exact beliefs the step has just added up for every variable (the end of a sweep), with no error bound.
   *
   * @param beliefs - The belief of every variable by index, as `sweepChange` made them.
   */
  restart(beliefs: readonly (readonly number[])[]): void {
    for (const [slot, variable] of this.#tracked.variables.entries()) {
      const belief = beliefs[variable] as readonly number[]
      this.#rows[slot] = [...belief, ...zeroArray(belief.length)]
      this.#owned[slot] = true
    }
  }

  /**
   * The rows for the state the step makes, recorded as made with `messages`.
   *
   * @param messages - The messages of the new state.
   * @returns The rows, to be stored as `MpState.sums`.
   */
  seal(messages: readonly (readonly number[])[]): readonly (readonly number[] | null)[] {
    madeWith.set(messages, this.#rows)
    return this.#rows
  }
}

/**
 * The sums of a state read back from its JSON, kept when they fit the graph (one row for each tracked variable, of twice the size of its
 * messages, or none yet) and recorded as made with its messages; a state saved before the sums existed, or for another graph, has none.
 *
 * @param g - The compiled graph.
 * @param messages - The messages of the state read back.
 * @param saved - What the JSON held under `sums`.
 * @returns The rows to store, or `undefined` when there are none to keep.
 */
export function adoptSums(
  g: CompiledGraph,
  messages: readonly (readonly number[])[],
  saved: unknown,
): readonly (readonly number[] | null)[] | undefined {
  const tracked = trackedOf(g)
  if (!Array.isArray(saved) || tracked.variables.length === 0 || saved.length !== tracked.variables.length)
    return undefined
  const fits = saved.every(
    (row: unknown, slot) =>
      row === null ||
      (Array.isArray(row) &&
        row.length ===
          2 * (g.variables[tracked.variables[slot] as number] as CompiledGraph['variables'][number]).family.size),
  )
  if (!fits) return undefined
  const rows = saved as (Row | null)[]
  madeWith.set(messages, rows)
  return rows
}
