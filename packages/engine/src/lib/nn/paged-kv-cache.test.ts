import { describe, expect, it } from 'vitest'
import { key, randint } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { contiguousKvCache, KV_SLOT, type KvAllocator, pagedKvCache, type SequenceId } from './paged-kv-cache.ts'

const codes = (a: KvAllocator): number[] => toFlat(a.slots())
const count = (a: KvAllocator, code: number): number => codes(a).filter((c) => c === code).length

describe('pagedKvCache blocks and tables', () => {
  it('hands out blocks lowest first and counts stored, reserved and free slots', () => {
    const cache = pagedKvCache({ blocks: 8, blockSize: 4 })
    expect(cache.admit('a', 10)).toBe(true)
    expect(cache.table('a')).toEqual([0, 1, 2])
    expect(cache.length('a')).toBe(10)
    expect(cache.stats()).toEqual({ allocated: 12, stored: 10, free: 20 })
    // Blocks 0 and 1 are full, block 2 holds two tokens, the other five are free.
    expect(codes(cache)).toEqual([
      ...[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1],
      ...[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ])
  })

  it('takes a new block exactly when the last one is full', () => {
    const cache = pagedKvCache({ blocks: 8, blockSize: 4 })
    cache.admit('a', 10)
    // Two tokens fill block 2; the third takes block 3 and the next three fill it, and the one after takes block 4.
    const results = [1, 2, 3, 4, 5, 6, 7].map(() => cache.append('a'))
    expect(results).toEqual([
      { ok: true },
      { ok: true },
      { ok: true, newBlock: 3 },
      { ok: true },
      { ok: true },
      { ok: true },
      { ok: true, newBlock: 4 },
    ])
    expect(cache.table('a')).toEqual([0, 1, 2, 3, 4])
    expect(cache.length('a')).toBe(17)
  })

  it('reuses freed blocks, lowest address first', () => {
    const cache = pagedKvCache({ blocks: 6, blockSize: 4 })
    cache.admit('a', 8)
    cache.admit('b', 8)
    cache.admit('c', 4)
    cache.free('a')
    cache.free('c')
    expect(cache.admit('d', 12)).toBe(true)
    expect(cache.table('d')).toEqual([0, 1, 4])
    expect(cache.ids()).toEqual(['b', 'd'])
  })

  it('refuses a sequence that does not fit and changes nothing, then admits it once room is made', () => {
    const cache = pagedKvCache({ blocks: 4, blockSize: 4 })
    cache.admit('a', 10)
    const before = { stats: cache.stats(), slots: codes(cache), ids: cache.ids() }
    expect(cache.admit('b', 6)).toBe(false)
    expect({ stats: cache.stats(), slots: codes(cache), ids: cache.ids() }).toEqual(before)
    expect(() => cache.table('b')).toThrow(/no sequence b/)
    expect(cache.admit('b', 4)).toBe(true)
    cache.free('a')
    expect(cache.admit('c', 12)).toBe(true)
  })

  it('refuses an append when no block is free and changes nothing', () => {
    const cache = pagedKvCache({ blocks: 2, blockSize: 2 })
    cache.admit('a', 4)
    const before = codes(cache)
    expect(cache.append('a')).toEqual({ ok: false })
    expect(cache.length('a')).toBe(4)
    expect(codes(cache)).toEqual(before)
    cache.preempt('a')
    expect(cache.admit('a', 4)).toBe(true)
  })

  it('preempts a whole sequence and reports how many tokens to recompute', () => {
    const cache = pagedKvCache({ blocks: 4, blockSize: 4 })
    cache.admit('a', 6)
    for (let i = 0; i < 5; i++) cache.append('a')
    cache.admit('b', 4)
    expect(cache.stats().free).toBe(0)
    expect(cache.preempt('a')).toBe(11)
    expect(cache.stats()).toEqual({ allocated: 4, stored: 4, free: 12 })
    expect(cache.ids()).toEqual(['b'])
    expect(cache.admit('a', 11)).toBe(true)
  })

  it('rejects bad pools and misuse', () => {
    expect(() => pagedKvCache({ blocks: 0, blockSize: 4 })).toThrow(/blocks/)
    expect(() => pagedKvCache({ blocks: 4, blockSize: 1.5 })).toThrow(/blockSize/)
    const cache = pagedKvCache({ blocks: 4, blockSize: 4 })
    cache.admit('a', 4)
    expect(() => cache.admit('a', 4)).toThrow(/already held/)
    expect(() => cache.admit('b', 4, { prefix: [1, 2, 3, 4, 5] })).toThrow(/prefix/)
    expect(() => cache.append('z')).toThrow(/no sequence z/)
    expect(() => cache.free('z')).toThrow(/no sequence z/)
    expect(() => cache.fork('a', 'a')).toThrow(/already held/)
    expect(() => cache.fork('z', 'y')).toThrow(/no sequence z/)
  })
})

describe('pagedKvCache sharing and copy-on-write', () => {
  const prompt = (n: number): number[] => toFlat(randint(key(3), [n], 0, 50))

  it('stores the full blocks of a common prefix once, up to where two prompts first differ', () => {
    const cache = pagedKvCache({ blocks: 16, blockSize: 16 })
    const system = prompt(40)
    cache.admit('a', 50, { prefix: system })
    cache.admit('b', 45, { prefix: system })
    // Two full blocks of the 40-token prefix are shared; the third (8 prefix tokens plus the rest) is not.
    expect(cache.table('a').slice(0, 2)).toEqual(cache.table('b').slice(0, 2))
    expect(cache.table('a')).toEqual([0, 1, 2, 3])
    expect(cache.table('b')).toEqual([0, 1, 4])
    expect(cache.stats().allocated).toBe(5 * 16)
    expect(count(cache, KV_SLOT.shared)).toBe(2 * 16)
    // A prompt that differs in token 20 shares the first block only.
    const other = [...system.slice(0, 20), (system[20] as number) + 1, ...system.slice(21)]
    cache.admit('c', 45, { prefix: other })
    expect(cache.table('c').slice(0, 2)).toEqual([0, 5])
    // Block 0 is held by three sequences and block 1 by two; c's second block is its own.
    expect(count(cache, KV_SLOT.shared)).toBe(2 * 16)
  })

  it('keeps shared blocks until the last sequence holding them is freed', () => {
    const cache = pagedKvCache({ blocks: 8, blockSize: 4 })
    const system = [1, 2, 3, 4, 5, 6, 7, 8]
    cache.admit('a', 10, { prefix: system })
    cache.admit('b', 10, { prefix: system })
    expect(cache.stats().allocated).toBe(4 * 4)
    cache.free('a')
    expect(cache.stats().allocated).toBe(3 * 4)
    expect(count(cache, KV_SLOT.shared)).toBe(0)
    // A third sequence still finds the prefix while b holds it.
    cache.admit('c', 9, { prefix: system })
    expect(cache.table('c').slice(0, 2)).toEqual(cache.table('b').slice(0, 2))
    cache.free('b')
    cache.free('c')
    expect(cache.stats()).toEqual({ allocated: 0, stored: 0, free: 32 })
    // With every holder gone the prefix is forgotten: the next sequence stores its own.
    cache.admit('d', 9, { prefix: system })
    expect(cache.table('d')).toEqual([0, 1, 2])
  })

  it('does not match a prefix that fits no whole block, and admits nothing when the unshared part does not fit', () => {
    const cache = pagedKvCache({ blocks: 3, blockSize: 4 })
    cache.admit('a', 8, { prefix: [1, 2, 3] })
    cache.admit('b', 4, { prefix: [1, 2, 3] })
    expect(cache.table('b')).toEqual([2])
    cache.free('b')
    cache.admit('c', 4, { prefix: [1, 2, 3, 4] })
    expect(cache.admit('d', 8, { prefix: [1, 2, 3, 4] })).toBe(false)
  })

  it('forks a sequence by sharing every block, then copies the shared tail on the first write', () => {
    const cache = pagedKvCache({ blocks: 8, blockSize: 4 })
    cache.admit('a', 6)
    cache.fork('a', 'b')
    expect(cache.table('b')).toEqual([0, 1])
    expect(cache.stats().allocated).toBe(2 * 4)
    expect(count(cache, KV_SLOT.shared)).toBe(2 * 4)
    // The tail block [4, 5] is shared and has room, so the first append copies it.
    expect(cache.append('a')).toEqual({ ok: true, newBlock: 2, copiedFrom: 1 })
    expect(cache.table('a')).toEqual([0, 2])
    expect(cache.table('b')).toEqual([0, 1])
    // b now owns block 1 alone and writes in place; the full block 0 stays shared.
    expect(cache.append('b')).toEqual({ ok: true })
    expect(cache.table('b')).toEqual([0, 1])
    expect(count(cache, KV_SLOT.shared)).toBe(4)
    expect(cache.stats()).toEqual({ allocated: 12, stored: 4 + 3 + 3 + 0 + 0, free: 20 })
  })

  it('a fork whose last block is full takes a new block without copying', () => {
    const cache = pagedKvCache({ blocks: 8, blockSize: 4 })
    cache.admit('a', 8)
    cache.fork('a', 'b')
    expect(cache.append('a')).toEqual({ ok: true, newBlock: 2 })
    expect(cache.append('b')).toEqual({ ok: true, newBlock: 3 })
    expect(cache.table('a')).toEqual([0, 1, 2])
    expect(cache.table('b')).toEqual([0, 1, 3])
  })

  it('needs a free block to copy, and refuses without changing anything', () => {
    const cache = pagedKvCache({ blocks: 2, blockSize: 4 })
    cache.admit('a', 6)
    cache.fork('a', 'b')
    expect(cache.append('a')).toEqual({ ok: false })
    expect(cache.table('a')).toEqual([0, 1])
    cache.free('b')
    expect(cache.append('a')).toEqual({ ok: true })
  })
})

describe('pagedKvCache under a random sequence of operations', () => {
  it('keeps its books balanced and never lets two sequences write the same slot', () => {
    const blocks = 12
    const blockSize = 3
    const cache = pagedKvCache({ blocks, blockSize })
    // The model: what each sequence should read back, and what each block holds.
    const expected = new Map<string, number[]>()
    const store = new Map<number, number[]>()
    const draws = toFlat(randint(key(11), [600], 0, 1000))
    // Prompt tokens come from three letters, so that prompts often share a prefix.
    const letters = toFlat(randint(key(12), [1400], 0, 3))
    let next = 0
    let fresh = 0
    const seen = { copies: 0, refusedAppends: 0, refusedAdmits: 0, sharedSteps: 0 }
    const pick = (n: number): number => (draws[next++] as number) % n
    const write = (id: string, token: number): boolean => {
      const r = cache.append(id)
      if (!r.ok) {
        seen.refusedAppends++
        return false
      }
      if (r.copiedFrom !== undefined) seen.copies++
      const table = cache.table(id)
      const block = table[table.length - 1] as number
      if (r.copiedFrom !== undefined) store.set(block, [...(store.get(r.copiedFrom) ?? [])])
      else if (r.newBlock !== undefined) store.set(block, [])
      store.get(block)?.push(token)
      ;(expected.get(id) as number[]).push(token)
      return true
    }
    const read = (id: SequenceId): number[] =>
      cache
        .table(id)
        .flatMap((b) => store.get(b) ?? [])
        .slice(0, cache.length(id))
    let done = 0
    for (let step = 0; step < 200; step++) {
      const ids = [...expected.keys()]
      const op = pick(5)
      const id = ids[pick(Math.max(1, ids.length))] as string | undefined
      if (op === 0 || id === undefined) {
        const name = `s${fresh++}`
        const tokens = 1 + pick(7)
        const prompt = letters.slice(step * 7, step * 7 + tokens)
        const held = new Set(cache.ids().flatMap((s) => cache.table(s)))
        if (cache.admit(name, tokens, { prefix: prompt.slice(0, 6) })) {
          expected.set(name, prompt)
          // The tokens of a prompt are written into the blocks it was given; a block another sequence held already has them.
          cache.table(name).forEach((b, i) => {
            if (!held.has(b)) store.set(b, prompt.slice(i * blockSize, (i + 1) * blockSize))
          })
        } else seen.refusedAdmits++
      } else if (op === 1 || op === 2) write(id, pick(100))
      else if (op === 3 && cache.stats().free > 0) {
        const child = `s${fresh++}`
        cache.fork(id, child)
        expected.set(child, [...(expected.get(id) as number[])])
      } else if (op === 4 && ids.length > 1) {
        cache.free(id)
        expected.delete(id)
      }
      // The books: blocks in some table are exactly the blocks not free, and free plus allocated is the pool.
      const used = new Set(cache.ids().flatMap((s) => cache.table(s)))
      const state = codes(cache)
      for (let b = 0; b < blocks; b++) expect(state[b * blockSize] === KV_SLOT.free).toBe(!used.has(b))
      if (state.includes(KV_SLOT.shared)) seen.sharedSteps++
      const stats = cache.stats()
      expect(stats.allocated).toBe(used.size * blockSize)
      expect(stats.allocated + stats.free).toBe(blocks * blockSize)
      expect(stats.stored).toBeLessThanOrEqual(stats.allocated)
      // Every sequence reads back exactly what it wrote, whoever shares its blocks.
      for (const s of cache.ids()) expect(read(s)).toEqual(expected.get(String(s)))
      done++
    }
    expect(done).toBe(200)
    expect(fresh).toBeGreaterThan(30)
    // The run reached the hard cases: copies of shared tails, a full pool, and sharing at all.
    expect(seen.copies).toBeGreaterThan(3)
    expect(seen.refusedAppends).toBeGreaterThan(3)
    expect(seen.refusedAdmits).toBeGreaterThan(3)
    expect(seen.sharedSteps).toBeGreaterThan(20)
  })
})

describe('contiguousKvCache and the comparison with paging', () => {
  it('reserves prompt plus maximum output first fit and fails an append past the reserve', () => {
    const cache = contiguousKvCache({ slots: 32, maxOutput: 8 })
    expect(cache.admit('a', 10)).toBe(true)
    expect(cache.region('a')).toEqual({ start: 0, size: 18 })
    expect(cache.stats()).toEqual({ allocated: 18, stored: 10, free: 14 })
    expect(cache.admit('b', 10)).toBe(false)
    expect(cache.admit('b', 6)).toBe(true)
    expect(cache.region('b')).toEqual({ start: 18, size: 14 })
    for (let i = 0; i < 8; i++) expect(cache.append('a')).toEqual({ ok: true })
    expect(cache.append('a')).toEqual({ ok: false })
    expect(count(cache, KV_SLOT.token)).toBe(18 + 6)
    expect(count(cache, KV_SLOT.reserved)).toBe(8)
    expect(count(cache, KV_SLOT.free)).toBe(0)
    expect(cache.preempt('a')).toBe(18)
    expect(cache.admit('c', 4)).toBe(true)
    expect(cache.region('c').start).toBe(0)
  })

  it('loses free slots to external fragmentation that paging does not', () => {
    const contiguous = contiguousKvCache({ slots: 16, maxOutput: 0 })
    const paged = pagedKvCache({ blocks: 4, blockSize: 4 })
    for (const pool of [contiguous, paged]) for (const id of ['a', 'b', 'c', 'd']) pool.admit(id, 4)
    for (const pool of [contiguous, paged]) {
      pool.free('a')
      pool.free('c')
      expect(pool.stats().free).toBe(8)
    }
    expect(contiguous.admit('e', 8)).toBe(false)
    expect(paged.admit('e', 8)).toBe(true)
  })

  it('wastes less than a block per sequence when paged and a reserve per sequence when contiguous', () => {
    const prompts = [37, 5, 120, 64, 91, 18]
    const maxOutput = 128
    const contiguous = contiguousKvCache({ slots: 2000, maxOutput })
    const paged = pagedKvCache({ blocks: 125, blockSize: 16 })
    for (const [i, n] of prompts.entries()) {
      expect(contiguous.admit(i, n)).toBe(true)
      expect(paged.admit(i, n)).toBe(true)
    }
    const used = prompts.reduce((a, b) => a + b, 0)
    expect(contiguous.stats()).toEqual({
      allocated: used + prompts.length * maxOutput,
      stored: used,
      free: 2000 - used - 768,
    })
    const stats = paged.stats()
    expect(stats.stored).toBe(used)
    expect(stats.allocated - stats.stored).toBeLessThan(prompts.length * 16)
    // 3 + 1 + 8 + 4 + 6 + 2 blocks of 16 slots.
    expect(stats).toEqual({ allocated: 384, stored: 335, free: 2000 - 384 })
  })

  it('shows the slots as an int tensor in address order', () => {
    const cache = contiguousKvCache({ slots: 8, maxOutput: 1 })
    cache.admit('a', 2)
    cache.admit('b', 1)
    expect(toArray(cache.slots())).toEqual([2, 2, 1, 2, 1, 0, 0, 0])
    expect(() => contiguousKvCache({ slots: 0, maxOutput: 0 })).toThrow(/slots/)
    expect(() => contiguousKvCache({ slots: 4, maxOutput: -1 })).toThrow(/maxOutput/)
    expect(() => cache.admit('a', 1)).toThrow(/already held/)
    expect(() => cache.region('z')).toThrow(/no sequence z/)
  })
})
