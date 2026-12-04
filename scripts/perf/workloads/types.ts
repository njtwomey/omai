/**
 * The shape of a workload of the before and after benchmark (`scripts/perf/compare.ts`): a small function of the engine's public
 * API, written once and run against two source trees. A workload loads the engine domains it needs through `use` (the root of the
 * tree being measured is the runner's business, not the workload's), prepares its inputs in `setup` (not timed) and returns the call
 * that is timed. Only APIs that exist in both trees may be used: a workload that throws in the older tree is reported as skipped.
 */
import type { Libs } from './libs.ts'

/** Loads the `index.ts` of an engine domain (for example `'numerics/linalg'`) from the tree under measurement. */
export type Use = <K extends keyof Libs>(domain: K) => Promise<Libs[K]>

/** One workload. */
export interface Workload {
  /** A short unique name, `<group>/<slug>`. */
  readonly id: string
  /** The group of the table it sits in. */
  readonly group: string
  /** What it does and at what size, one line (an inner repeat is named: "x 200"). */
  readonly title: string
  /**
   * Prepares the inputs and returns the timed call. The call is deterministic (fixed keys) and returns its result: a number, a
   * string, a tensor, arrays, typed arrays or plain objects of those. The runner hashes the result of the first call.
   */
  readonly setup: (use: Use) => Promise<() => unknown>
  /** A bit difference is expected and decided (the reason is shown next to the mark): the result hash may differ between the trees. */
  readonly changes?: string
  /** The milliseconds one measurement window runs (several calls are timed together when a call is shorter): 150 by default. */
  readonly budgetMs?: number
}
