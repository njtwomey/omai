import { sortIdsByKey } from '../../base/index.ts'
import type { Tensor } from '../tensor.ts'
import { lanes, wrap } from './_util.ts'

// Sorting along an axis. Each lane is copied out as keys, its NaN positions set aside in order (NaN sorts last in either
// direction, as in numpy), and the other positions sorted by their keys with `sortIdsByKey` (`base`), a stable bottom-up merge
// sort of an `Int32Array`: insertion-sorted runs, then merges that take the left position on ties. Descending order sorts the
// negated values (`-a < -b` exactly when `a > b`; -0 and +0 stay equal). Stability makes the permutation the only one in which
// equal values (+0 and -0 included) keep their original order, so it is the permutation the comparator sort this replaces gave
// (`Array.prototype.sort` with `a - b`: 1e5 values 35 ms, now about 10 ms).

export function argsort(x: Tensor, axis: number, descending: boolean): Tensor<'int32'> {
  const { outer, n, inner } = lanes(x.shape, axis)
  const out = new Int32Array(x.data.length)
  const data = x.data
  const keys = new Float64Array(n)
  const ids = new Int32Array(n)
  const ids2 = new Int32Array(n)
  const nans = new Int32Array(n)
  for (let o = 0; o < outer; o++) {
    for (let k = 0; k < inner; k++) {
      const base = o * n * inner + k
      let m = 0
      let nan = 0
      for (let i = 0; i < n; i++) {
        const v = data[base + i * inner] as number
        if (Number.isNaN(v)) {
          nans[nan] = i
          nan++
        } else {
          keys[i] = descending ? -v : v
          ids[m] = i
          m++
        }
      }
      const sorted = sortIdsByKey(keys, ids, m, ids2)
      for (let i = 0; i < m; i++) out[base + i * inner] = sorted[i] as number
      for (let i = 0; i < nan; i++) out[base + (m + i) * inner] = nans[i] as number
    }
  }
  return wrap('int32', x.shape, out)
}

/**
 * The first `k` indices of each lane in the order of {@link argsort} (stable, NaN last; `largest` is the descending order),
 * found without sorting the lane: a heap holds the `k` best pairs (key, index) seen so far with the worst on top, and a later
 * element replaces the top only if its key is strictly better (on a tie the earlier index stays, as the stable sort keeps it
 * first). Emptying the heap gives the `k` pairs in order; NaN indices, in order, fill the places the numbers leave. O(n log k)
 * against the full sort's O(n log n). A `k` above the lane length takes the whole lane.
 */
export function argtopk(x: Tensor, k: number, axis: number, largest: boolean): Tensor<'int32'> {
  const { outer, n, inner } = lanes(x.shape, axis)
  const kk = Math.min(k, n)
  const shape = x.shape.map((d, a) => (a === axis ? kk : d))
  const out = new Int32Array(outer * kk * inner)
  const data = x.data
  const heapKeys = new Float64Array(kk)
  const heapIds = new Int32Array(kk)
  const nans = new Int32Array(kk)
  for (let o = 0; o < outer; o++) {
    for (let q = 0; q < inner; q++) {
      const base = o * n * inner + q
      let size = 0
      let nan = 0
      for (let i = 0; i < n; i++) {
        const v = data[base + i * inner] as number
        if (Number.isNaN(v)) {
          if (nan < kk) {
            nans[nan] = i
            nan++
          }
        } else if (size < kk) {
          heapPush(heapKeys, heapIds, size, largest ? -v : v, i)
          size++
        } else if (size > 0 && (largest ? -v : v) < (heapKeys[0] as number)) {
          heapKeys[0] = largest ? -v : v
          heapIds[0] = i
          heapDown(heapKeys, heapIds, size)
        }
      }
      const row = o * kk * inner + q
      const kept = size
      for (let p = kept - 1; p >= 0; p--) {
        out[row + p * inner] = heapIds[0] as number
        size--
        heapKeys[0] = heapKeys[size] as number
        heapIds[0] = heapIds[size] as number
        heapDown(heapKeys, heapIds, size)
      }
      for (let p = kept; p < kk; p++) out[row + p * inner] = nans[p - kept] as number
    }
  }
  return wrap('int32', shape, out)
}

/** Whether the pair `(ka, ia)` comes after `(kb, ib)`: a larger key, or an equal key and a later index. */
function after(ka: number, ia: number, kb: number, ib: number): boolean {
  return ka > kb || (ka === kb && ia > ib)
}

/** Add a pair to a heap of `size` pairs with the last in order at the top. */
function heapPush(keys: Float64Array, ids: Int32Array, size: number, key: number, id: number): void {
  let c = size
  while (c > 0) {
    const p = (c - 1) >> 1
    if (!after(key, id, keys[p] as number, ids[p] as number)) break
    keys[c] = keys[p] as number
    ids[c] = ids[p] as number
    c = p
  }
  keys[c] = key
  ids[c] = id
}

/** Restore the heap order of `size` pairs after the top was replaced. */
function heapDown(keys: Float64Array, ids: Int32Array, size: number): void {
  const key = keys[0] as number
  const id = ids[0] as number
  let c = 0
  for (;;) {
    let child = 2 * c + 1
    if (child >= size) break
    const right = child + 1
    if (right < size && after(keys[right] as number, ids[right] as number, keys[child] as number, ids[child] as number))
      child = right
    if (!after(keys[child] as number, ids[child] as number, key, id)) break
    keys[c] = keys[child] as number
    ids[c] = ids[child] as number
    c = child
  }
  keys[c] = key
  ids[c] = id
}
