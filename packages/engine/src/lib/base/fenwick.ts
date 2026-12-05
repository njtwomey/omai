/**
 * The Fenwick (binary indexed) tree: point updates, prefix sums and the search for the position where a running total
 * passes a value, each in logarithmic time, so counters that are updated and summed over and over (the cumulative
 * frequencies of an adaptive entropy coder, the ranks seen so far in a concordance count) need no pass over all of
 * their positions.
 */

/**
 * A Fenwick tree over `size` positions holding numbers (counts, as a rule: sums of integers below 2^53 are exact).
 * Positions are counted from 0.
 */
export interface Fenwick {
  /** The number of positions. */
  readonly size: number
  /** Add `delta` to the value at `index`. */
  add: (index: number, delta: number) => void
  /** The value at `index`. */
  get: (index: number) => number
  /** The sum of the values at the first `count` positions (0 to `size`). */
  prefix: (count: number) => number
  /** The sum of all values. */
  total: () => number
  /**
   * The largest `count` from 0 to `size` whose `prefix` is at most `target`: the position where a running total
   * passes `target`, as a cumulative-frequency lookup needs. Values must not be negative; a `NaN` or negative
   * target gives 0.
   */
  find: (target: number) => number
  /** Replace every value (`size` of them) and rebuild the tree in linear time. */
  reset: (values: ArrayLike<number>) => void
  /** Replace every value by `f(value, index)` and rebuild the tree in linear time (halving counts, say). */
  map: (f: (value: number, index: number) => number) => void
}

/**
 * A Fenwick tree, empty (all zeros) or holding the given values.
 *
 * @param size - The number of positions.
 * @param values - The starting values (`size` of them; default all zero).
 * @returns The tree.
 * @example
 * ```ts
 * import { fenwick } from 'omai-engine/base'
 * const counts = fenwick(5, [1, 1, 1, 1, 1])
 * counts.add(2, 3)
 * counts.prefix(3) // => 6
 * counts.find(5) // => 2
 * counts.total() // => 8
 * ```
 */
export function fenwick(size: number, values?: ArrayLike<number>): Fenwick {
  const tree = new Float64Array(size + 1)
  const value = new Float64Array(size)
  let sum = 0
  // The highest power of two not above `size`: the first step of the descent in `find`.
  let top = 1
  while (top * 2 <= size) top *= 2
  // The tree and the running total from `value`: each node passes its total to the node that covers it, in one pass.
  const rebuild = (): void => {
    sum = 0
    for (let i = 0; i < size; i++) {
      tree[i + 1] = value[i] as number
      sum += value[i] as number
    }
    for (let i = 1; i <= size; i++) {
      const parent = i + (i & -i)
      if (parent <= size) tree[parent] = (tree[parent] as number) + (tree[i] as number)
    }
  }
  const reset = (next: ArrayLike<number>): void => {
    for (let i = 0; i < size; i++) value[i] = next[i] ?? 0
    rebuild()
  }
  if (values !== undefined) reset(values)
  return {
    size,
    add: (index, delta) => {
      value[index] = (value[index] as number) + delta
      sum += delta
      for (let i = index + 1; i <= size; i += i & -i) tree[i] = (tree[i] as number) + delta
    },
    get: (index) => value[index] as number,
    prefix: (count) => {
      let s = 0
      for (let i = count; i > 0; i -= i & -i) s += tree[i] as number
      return s
    },
    total: () => sum,
    find: (target) => {
      let position = 0
      let rest = target
      for (let step = top; step > 0 && size > 0; step >>= 1) {
        const next = position + step
        if (next <= size && (tree[next] as number) <= rest) {
          position = next
          rest -= tree[next] as number
        }
      }
      return position
    },
    reset,
    map: (f) => {
      for (let i = 0; i < size; i++) value[i] = f(value[i] as number, i)
      rebuild()
    },
  }
}
