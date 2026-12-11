/**
 * KV-cache allocators for serving a language model: a paged allocator (fixed-size blocks handed out on demand through a
 * per-sequence block table, blocks of a shared prompt prefix stored once by reference count, copy-on-write when a
 * shared block is written, all-or-nothing admission and preemption) and the contiguous baseline it replaced (one
 * region of prompt plus maximum output reserved per sequence, first fit). The allocators manage addresses, not tensors:
 * they say which block or slot holds token t of sequence s, so a serving simulation, a scheduler or a figure of memory
 * use can run on them, and a real cache can use their tables to index its storage.
 */
import { OmaiError } from '../base/index.ts'
import {
  any,
  arange,
  cast,
  equal,
  expandDims,
  greater,
  greaterEqual,
  less,
  logicalAnd,
  reshape,
  scatter,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'

/** The codes of {@link KvAllocator.slots}: what a slot of the pool holds. */
export const KV_SLOT = {
  /** Not allocated. */
  free: 0,
  /** Allocated to a sequence but holding no token yet (the unused tail of its last block or reserve). */
  reserved: 1,
  /** Holding a token of one sequence. */
  token: 2,
  /** In a block held by more than one sequence (a shared prefix, or the blocks of a fork). */
  shared: 3,
} as const

/** A sequence is named by a number or a string. */
export type SequenceId = number | string

/** Slots of the pool in each state, as counts of token slots (blocks times block size for the paged allocator). */
export interface KvCacheStats {
  /** Slots handed to sequences (stored plus the reserved tails; a shared block counts once). */
  readonly allocated: number
  /** Slots holding a token (a shared block counts once). */
  readonly stored: number
  /** Slots not handed out. */
  readonly free: number
}

/** The outcome of {@link KvAllocator.append}. */
export interface AppendResult {
  /** False when the token could not be stored (no free block, or the contiguous reserve is used up); nothing changed. */
  readonly ok: boolean
  /** The block that was taken for the token (paged allocator only). */
  readonly newBlock?: number
  /** Set when `newBlock` is a copy-on-write copy: the shared block whose stored tokens the caller must copy into it. */
  readonly copiedFrom?: number
}

/** Options of {@link KvAllocator.admit}. */
export interface AdmitOptions {
  /**
   * The token ids of a prompt prefix that other sequences may share (for example a system prompt): the first
   * `prefix.length` of the sequence's tokens. The paged allocator stores each full block of it once, found by a hash of
   * the tokens up to and including the block, so two prompts share exactly the blocks up to where they first differ.
   * The contiguous allocator ignores it (every sequence stores its own copy).
   */
  readonly prefix?: readonly number[]
}

/** What the paged and the contiguous allocator have in common. */
export interface KvAllocator {
  /**
   * Admit a sequence whose first `tokens` tokens are stored at once (its prompt). All or nothing: when the pool cannot
   * hold it, nothing changes and the result is false.
   */
  admit(id: SequenceId, tokens: number, options?: AdmitOptions): boolean
  /** Store one more token of a sequence, taking a new block when the last is full. All or nothing. */
  append(id: SequenceId): AppendResult
  /** Release a sequence: every block it holds that no other sequence holds goes back to the pool. */
  free(id: SequenceId): void
  /**
   * Evict a sequence to make room: frees all of it at once (never part of it) and returns how many tokens it held, so
   * the caller can admit it again later and recompute them.
   */
  preempt(id: SequenceId): number
  /** The tokens a sequence holds. */
  length(id: SequenceId): number
  /** The sequences held, in the order they were admitted. */
  ids(): SequenceId[]
  /** The state of every slot of the pool as {@link KV_SLOT} codes, an int tensor `[slots]` in address order. */
  slots(): Value
  /** Slots allocated, stored and free. */
  stats(): KvCacheStats
}

/** The paged allocator of {@link pagedKvCache}. */
export interface PagedKvCache extends KvAllocator {
  readonly blocks: number
  readonly blockSize: number
  /**
   * Start a new sequence that shares every block of an existing one (each block's reference count goes up by one). A
   * write to a shared block first copies it ({@link AppendResult.copiedFrom}), so the two diverge without touching
   * each other. Beam search and parallel sampling fork a sequence this way.
   */
  fork(id: SequenceId, child: SequenceId): void
  /** The blocks of a sequence in order of position: token t is in block `table[floor(t / blockSize)]`. */
  table(id: SequenceId): number[]
}

/** The contiguous allocator of {@link contiguousKvCache}. */
export interface ContiguousKvCache extends KvAllocator {
  readonly slotCount: number
  /** The slots reserved for a sequence: `size` slots from `start`. */
  region(id: SequenceId): { readonly start: number; readonly size: number }
}

const positive = (name: string, v: number): void => {
  if (!Number.isInteger(v) || v < 1) throw new OmaiError('value', `${name} must be a positive integer, got ${v}`)
}

const unknown = (who: string, id: SequenceId): OmaiError => new OmaiError('value', `${who}: no sequence ${String(id)}`)

/** A position of an int array kept in order: insert `b` before the first larger entry. */
function insertSorted(list: number[], b: number): void {
  let lo = 0
  let hi = list.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if ((list[mid] as number) < b) lo = mid + 1
    else hi = mid
  }
  list.splice(lo, 0, b)
}

/** The counts of a map of block to count as a float tensor `[n]`, zero where the map has no entry. */
function countsOf(n: number, counts: ReadonlyMap<number, number>): Value {
  if (counts.size === 0) return zeros([n])
  return scatter(zeros([n]), expandDims([...counts.keys()], 1), [...counts.values()])
}

/**
 * A paged KV-cache allocator (vLLM's PagedAttention): the pool is `blocks` blocks of `blockSize` token slots; a
 * sequence holds a block table, and a block is taken only when the last one is full, so memory is wasted only in the
 * unused tail of each sequence's last block (under `blockSize` slots) instead of a reserve for the longest output.
 * Blocks carry reference counts: sequences with the same prompt prefix share its full blocks
 * ({@link AdmitOptions.prefix}), {@link PagedKvCache.fork} shares every block, and appending to a shared block copies it
 * first (copy-on-write). Admission and appends are all or nothing, and {@link KvAllocator.preempt} frees a whole
 * sequence, never part of one. Blocks are taken lowest address first.
 *
 * @param options - `blocks` in the pool and `blockSize` token slots per block.
 * @returns The allocator.
 * @throws OmaiError with code `value` unless both are positive integers. The methods throw it for an unknown or a
 *   repeated sequence id and for a prefix longer than the sequence.
 * @concept paged-attention
 * @index function Paged KV-cache block allocator with block tables, sharing and copy-on-write.
 * @reference Kwon et al. (2023), Efficient memory management for large language model serving with PagedAttention.
 * @example
 * ```ts
 * import { pagedKvCache } from 'omai-engine/nn'
 * const cache = pagedKvCache({ blocks: 8, blockSize: 4 })
 * cache.admit('a', 10) // => true
 * cache.table('a') // => [0, 1, 2]
 * cache.append('a') // => { ok: true }
 * cache.append('a') // => { ok: true }
 * cache.append('a') // => { ok: true, newBlock: 3 }
 * cache.stats() // => { allocated: 16, stored: 13, free: 16 }
 * ```
 */
export function pagedKvCache(options: { readonly blocks: number; readonly blockSize: number }): PagedKvCache {
  const { blocks, blockSize } = options
  positive('pagedKvCache: blocks', blocks)
  positive('pagedKvCache: blockSize', blockSize)
  const free = toFlat(arange(blocks))
  /** Reference count and stored tokens of each block in use. */
  const refs = new Map<number, number>()
  const filled = new Map<number, number>()
  /** The content key of each registered prefix block, and the block of each key. */
  const keyOf = new Map<number, string>()
  const byKey = new Map<string, number>()
  const sequences = new Map<SequenceId, { table: number[]; length: number }>()

  const get = (who: string, id: SequenceId): { table: number[]; length: number } => {
    const s = sequences.get(id)
    if (s === undefined) throw unknown(who, id)
    return s
  }
  const take = (): number => {
    const b = free.shift() as number
    refs.set(b, 1)
    return b
  }
  const release = (b: number): void => {
    const left = (refs.get(b) ?? 1) - 1
    if (left > 0) {
      refs.set(b, left)
      return
    }
    refs.delete(b)
    filled.delete(b)
    const key = keyOf.get(b)
    if (key !== undefined) {
      byKey.delete(key)
      keyOf.delete(b)
    }
    insertSorted(free, b)
  }

  return {
    blocks,
    blockSize,
    admit: (id, tokens, opts = {}) => {
      if (sequences.has(id)) throw new OmaiError('value', `pagedKvCache.admit: sequence ${String(id)} is already held`)
      if (!Number.isInteger(tokens) || tokens < 0)
        throw new OmaiError('value', `pagedKvCache.admit: tokens must be a non-negative integer, got ${tokens}`)
      const prefix = opts.prefix ?? []
      if (prefix.length > tokens)
        throw new OmaiError('value', `pagedKvCache.admit: the prefix has ${prefix.length} tokens, more than ${tokens}`)
      const count = Math.ceil(tokens / blockSize)
      const shareable = Math.floor(prefix.length / blockSize)
      // The content key of full prefix block i names the tokens of blocks 0..i, so a match means the whole prefix matches.
      const keys: string[] = []
      let chain = ''
      for (let i = 0; i < shareable; i++) {
        chain = `${chain}|${prefix.slice(i * blockSize, (i + 1) * blockSize).join(',')}`
        keys.push(chain)
      }
      let reused = 0
      while (reused < shareable && byKey.has(keys[reused] as string)) reused++
      if (count - reused > free.length) return false
      const table: number[] = []
      for (let i = 0; i < count; i++) {
        if (i < reused) {
          const b = byKey.get(keys[i] as string) as number
          refs.set(b, (refs.get(b) as number) + 1)
          table.push(b)
          continue
        }
        const b = take()
        filled.set(b, Math.min(blockSize, tokens - i * blockSize))
        if (i < shareable) {
          keyOf.set(b, keys[i] as string)
          byKey.set(keys[i] as string, b)
        }
        table.push(b)
      }
      sequences.set(id, { table, length: tokens })
      return true
    },
    append: (id) => {
      const s = get('pagedKvCache.append', id)
      const last = s.table.at(-1)
      if (last === undefined || s.length - (s.table.length - 1) * blockSize === blockSize) {
        if (free.length === 0) return { ok: false }
        const b = take()
        filled.set(b, 1)
        s.table.push(b)
        s.length++
        return { ok: true, newBlock: b }
      }
      if ((refs.get(last) as number) > 1) {
        if (free.length === 0) return { ok: false }
        const b = take()
        filled.set(b, (filled.get(last) as number) + 1)
        release(last)
        s.table[s.table.length - 1] = b
        s.length++
        return { ok: true, newBlock: b, copiedFrom: last }
      }
      filled.set(last, (filled.get(last) as number) + 1)
      s.length++
      return { ok: true }
    },
    fork: (id, child) => {
      const s = get('pagedKvCache.fork', id)
      if (sequences.has(child))
        throw new OmaiError('value', `pagedKvCache.fork: sequence ${String(child)} is already held`)
      for (const b of s.table) refs.set(b, (refs.get(b) as number) + 1)
      sequences.set(child, { table: [...s.table], length: s.length })
    },
    free: (id) => {
      const s = get('pagedKvCache.free', id)
      sequences.delete(id)
      for (const b of s.table) release(b)
    },
    preempt: (id) => {
      const s = get('pagedKvCache.preempt', id)
      sequences.delete(id)
      for (const b of s.table) release(b)
      return s.length
    },
    length: (id) => get('pagedKvCache.length', id).length,
    table: (id) => [...get('pagedKvCache.table', id).table],
    ids: () => [...sequences.keys()],
    slots: () => {
      const r = expandDims(countsOf(blocks, refs), 1)
      const f = expandDims(countsOf(blocks, filled), 1)
      const offset = expandDims(arange(blockSize), 0)
      const state = where(
        equal(r, 0),
        KV_SLOT.free,
        where(greater(r, 1), KV_SLOT.shared, where(less(offset, f), KV_SLOT.token, KV_SLOT.reserved)),
      )
      return reshape(cast(state, 'int32'), [blocks * blockSize])
    },
    stats: () => {
      let stored = 0
      for (const n of filled.values()) stored += n
      return { allocated: refs.size * blockSize, stored, free: free.length * blockSize }
    },
  }
}

/**
 * The contiguous KV-cache allocator that paging replaced: a sequence reserves `tokens + maxOutput` adjacent slots when
 * it is admitted (room for the longest answer it might give), found first fit, and holds them until it is freed. The
 * reserve is mostly empty for most of a sequence's life, and free slots between regions that are each too small for a
 * new sequence are lost (external fragmentation). It has the interface of {@link pagedKvCache} for comparisons; there
 * is no sharing, so `prefix` is ignored, and an append past the reserve fails.
 *
 * @param options - `slots` in the pool and the `maxOutput` reserved beyond each prompt.
 * @returns The allocator.
 * @throws OmaiError with code `value` unless `slots` is a positive integer and `maxOutput` a non-negative one.
 * @concept paged-attention
 * @index function Contiguous KV-cache allocator, the baseline that reserves prompt plus maximum output.
 * @example
 * ```ts
 * import { contiguousKvCache } from 'omai-engine/nn'
 * const cache = contiguousKvCache({ slots: 32, maxOutput: 8 })
 * cache.admit('a', 10) // => true
 * cache.region('a') // => { start: 0, size: 18 }
 * cache.stats() // => { allocated: 18, stored: 10, free: 14 }
 * cache.admit('b', 10) // => false
 * ```
 */
export function contiguousKvCache(options: { readonly slots: number; readonly maxOutput: number }): ContiguousKvCache {
  const { slots: slotCount, maxOutput } = options
  positive('contiguousKvCache: slots', slotCount)
  if (!Number.isInteger(maxOutput) || maxOutput < 0)
    throw new OmaiError('value', `contiguousKvCache: maxOutput must be a non-negative integer, got ${maxOutput}`)
  const regions = new Map<SequenceId, { start: number; size: number; length: number }>()
  const get = (who: string, id: SequenceId): { start: number; size: number; length: number } => {
    const r = regions.get(id)
    if (r === undefined) throw unknown(who, id)
    return r
  }
  return {
    slotCount,
    admit: (id, tokens) => {
      if (regions.has(id))
        throw new OmaiError('value', `contiguousKvCache.admit: sequence ${String(id)} is already held`)
      if (!Number.isInteger(tokens) || tokens < 0)
        throw new OmaiError('value', `contiguousKvCache.admit: tokens must be a non-negative integer, got ${tokens}`)
      const size = tokens + maxOutput
      let start = 0
      for (const r of [...regions.values()].sort((a, b) => a.start - b.start)) {
        if (r.start - start >= size) break
        start = r.start + r.size
      }
      if (start + size > slotCount) return false
      regions.set(id, { start, size, length: tokens })
      return true
    },
    append: (id) => {
      const r = get('contiguousKvCache.append', id)
      if (r.length >= r.size) return { ok: false }
      r.length++
      return { ok: true }
    },
    free: (id) => {
      get('contiguousKvCache.free', id)
      regions.delete(id)
    },
    preempt: (id) => {
      const r = get('contiguousKvCache.preempt', id)
      regions.delete(id)
      return r.length
    },
    length: (id) => get('contiguousKvCache.length', id).length,
    region: (id) => {
      const r = get('contiguousKvCache.region', id)
      return { start: r.start, size: r.size }
    },
    ids: () => [...regions.keys()],
    slots: () => {
      if (regions.size === 0) return cast(zeros([slotCount]), 'int32')
      const all = [...regions.values()]
      const address = expandDims(arange(slotCount), 0)
      const start = expandDims(
        all.map((r) => r.start),
        1,
      )
      const inside = (extent: readonly number[]): Value =>
        any(logicalAnd(greaterEqual(address, start), less(address, expandDims(extent, 1))), 0)
      const reserved = inside(all.map((r) => r.start + r.size))
      const stored = inside(all.map((r) => r.start + r.length))
      return cast(where(stored, KV_SLOT.token, where(reserved, KV_SLOT.reserved, KV_SLOT.free)), 'int32')
    },
    stats: () => {
      let allocated = 0
      let stored = 0
      for (const r of regions.values()) {
        allocated += r.size
        stored += r.length
      }
      return { allocated, stored, free: slotCount - allocated }
    },
  }
}
