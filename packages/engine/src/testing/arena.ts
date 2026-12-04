/**
 * What the tests that compare a run with and without the arena of small tensors share: the arena switched on or off around a
 * run, whatever the environment says (OMAI_ARENA=off, OMAI_ARENA_POISON=1), and the setting put back afterwards. Node only; not
 * published.
 */
import { configureArena } from '../lib/tensor/index.ts'

/**
 * Run a function with the transforms' arena on or off, and restore the settings when it ends.
 *
 * @param enabled - Whether the arena is on.
 * @param run - The run.
 * @returns What `run` returned.
 */
export function withArena<T>(enabled: boolean, run: () => T): T {
  const before = configureArena({ enabled })
  try {
    return run()
  } finally {
    configureArena(before)
  }
}
