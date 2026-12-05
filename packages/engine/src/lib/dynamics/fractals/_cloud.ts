/**
 * The shared buffer behind the clouds that `chaosGame` and `mapCloud` grow: the cloud of a state is a view of the first
 * values of a buffer that the following states go on filling behind it, so a step copies nothing. Private to
 * `fractals/`.
 */

/**
 * The number of values of each cloud buffer that the newest state holds. A step writes its points behind the state's
 * cloud in the same buffer when that state is the newest holder of a buffer with room (the cloud is a view of the first
 * values, which no later write touches), and copies into a larger buffer otherwise: a state stepped twice, a state read
 * back from a checkpoint, a buffer that is full.
 */
const cloudFill = new WeakMap<ArrayBufferLike, number>()

/**
 * A buffer with room for `extra` more values behind `cloud`, `cloud`'s own when it has the room and no state has written
 * behind it yet, else a copy of the cloud in a buffer of at least twice its size (at most `limit` values). The values
 * behind the newest holder's cloud are zero, as in a new array.
 *
 * @param cloud - The state's cloud.
 * @param extra - How many values the step adds.
 * @param limit - The most values a buffer is made for (the cap on the cloud).
 * @returns The array to write the new values into, from index `cloud.length`.
 */
export function roomBehind(cloud: Float64Array, extra: number, limit: number): Float64Array {
  const used = cloud.length
  const need = used + extra
  if (cloud.byteOffset === 0 && cloudFill.get(cloud.buffer) === used && cloud.buffer.byteLength >= 8 * need)
    return new Float64Array(cloud.buffer)
  const grown = new Float64Array(Math.min(limit, Math.max(need, 2 * used)))
  grown.set(cloud)
  return grown
}

/**
 * The cloud a step returns once it has written behind the state's: the first `length` values of `behind`'s buffer, which
 * its holder is marked as the newest of.
 *
 * @param behind - The array `roomBehind` returned.
 * @param length - The values the new cloud holds.
 * @returns The view.
 */
export function cloudView(behind: Float64Array, length: number): Float64Array {
  cloudFill.set(behind.buffer, length)
  return new Float64Array(behind.buffer, 0, length)
}
