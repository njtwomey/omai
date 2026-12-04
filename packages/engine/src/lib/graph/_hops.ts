// Breadth-first hop distances over buffers the caller keeps from one source to the next, for the measures that run one
// search per node (closeness, eccentricity, the average path length). Not re-exported.
import type { Adjacency } from './graph.ts'

/** The buffers of {@link hopDistances}: hop counts (-1 where unreached) and the queue, which lists the nodes reached in order. */
export interface HopBuffers {
  readonly dist: Int32Array
  readonly queue: Int32Array
}

/** Buffers for graphs of `n` nodes. */
export function hopBuffers(n: number): HopBuffers {
  return { dist: new Int32Array(n), queue: new Int32Array(n) }
}

/**
 * Breadth-first search from `source` along `a`, overwriting `buffers.dist` with the hop count to each node (-1 for the nodes
 * not reached) and `buffers.queue` with the nodes reached, nearest first.
 *
 * @returns How many nodes were reached, the source included (they are `buffers.queue[0 .. count - 1]`).
 */
export function hopDistances(a: Adjacency, source: number, buffers: HopBuffers): number {
  const { dist, queue } = buffers
  const { indptr, indices } = a
  dist.fill(-1)
  dist[source] = 0
  queue[0] = source
  let tail = 1
  for (let head = 0; head < tail; head++) {
    const u = queue[head] as number
    const next = (dist[u] as number) + 1
    for (let k = indptr[u] as number; k < (indptr[u + 1] as number); k++) {
      const v = indices[k] as number
      if (dist[v] !== -1) continue
      dist[v] = next
      queue[tail++] = v
    }
  }
  return tail
}
