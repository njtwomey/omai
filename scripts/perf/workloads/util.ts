/** Small helpers shared by the workload files. */

/**
 * Calls `f` `n` times and returns the last result: the inner repeat that makes a workload of microseconds long enough to time.
 *
 * @param n - How many calls (at least one).
 * @param f - The call.
 * @returns The result of the last call.
 */
export function repeat<T>(n: number, f: () => T): T {
  let r = f()
  for (let i = 1; i < n; i++) r = f()
  return r
}
