import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CAP_CHUNKS, CHUNK_BYTES, closeScope, openScope, scopeIsOpen, servingChunks } from './_arena.ts'
import { configureArena, inArena, retain } from './arena.ts'
import { ones, zeros } from './create.ts'
import { allocate } from './dtype.ts'
import { mul, reshape } from './ops/index.ts'
import { fromStorage, type Tensor } from './tensor.ts'

let before: ReturnType<typeof configureArena>
beforeEach(() => {
  before = configureArena({ enabled: true, poison: false })
})
afterEach(() => {
  configureArena(before)
})

const exact = (x: { readonly data: { readonly buffer: ArrayBufferLike; readonly byteLength: number } }): boolean =>
  x.data.buffer.byteLength === x.data.byteLength
const inChunk = (x: { readonly data: { readonly buffer: ArrayBufferLike } }): boolean =>
  x.data.buffer.byteLength === CHUNK_BYTES

describe('the arena serves small arrays inside a call', () => {
  it('serves 65 to 1,024 bytes of every dtype as aligned, zeroed views on a chunk, and the rest from the heap', () => {
    inArena(() => {
      expect(CHUNK_BYTES).toBe(4096)
      const cases: [string, ArrayBufferView, boolean][] = [
        ['float64 64 bytes', allocate('float64', 8), false],
        ['float64 72 bytes', allocate('float64', 9), true],
        ['float64 1,024 bytes', allocate('float64', 128), true],
        ['float64 1,032 bytes', allocate('float64', 129), false],
        ['float32 64 bytes', allocate('float32', 16), false],
        ['float32 68 bytes', allocate('float32', 17), true],
        ['int32 68 bytes', allocate('int32', 17), true],
        ['int32 1,028 bytes', allocate('int32', 257), false],
        ['bool 64 bytes', allocate('bool', 64), false],
        ['bool 65 bytes', allocate('bool', 65), true],
        ['bool 1,024 bytes', allocate('bool', 1024), true],
        ['bool 1,025 bytes', allocate('bool', 1025), false],
      ]
      for (const [name, array, served] of cases) {
        expect(array.buffer.byteLength === CHUNK_BYTES, name).toBe(served)
        if (served) expect(array.byteOffset % 8, name).toBe(0)
        else expect(array.byteOffset, name).toBe(0)
      }
      const view = allocate('float64', 100)
      expect(view).toBeInstanceOf(Float64Array)
      expect(view.length).toBe(100)
      expect(view.every((v) => v === 0)).toBe(true)
    })
  })

  it('serves nothing outside a call, with the setting off, or with arena: false', () => {
    expect(exact({ data: allocate('float64', 100) })).toBe(true)
    configureArena({ enabled: false })
    inArena(() => {
      expect(allocate('float64', 100).buffer.byteLength).toBe(800)
    })
    configureArena({ enabled: true })
    inArena(
      () => {
        expect(allocate('float64', 100).buffer.byteLength).toBe(800)
        // A call inside a call that asked for no arena does not open one either.
        inArena(() => {
          expect(allocate('float64', 100).buffer.byteLength).toBe(800)
        })
      },
      { arena: false },
    )
    inArena(() => {
      expect(allocate('float64', 100).buffer.byteLength).toBe(CHUNK_BYTES)
    })
  })

  it('hands out disjoint views, takes a new chunk when one is full, and never reuses a chunk', () => {
    const first = inArena(() => {
      const arrays = Array.from({ length: 12 }, () => allocate('float64', 100))
      arrays.forEach((a, i) => {
        a.fill(i + 1)
      })
      arrays.forEach((a, i) => {
        expect(a.every((v) => v === i + 1)).toBe(true)
      })
      // 800 bytes each: five fit in 4,096 bytes, so twelve take three chunks.
      expect(new Set(arrays.map((a) => a.buffer)).size).toBe(3)
      expect(servingChunks()?.length).toBe(3)
      return arrays[0]
    })
    // The result was copied out; a second call gets fresh zeroed storage.
    expect(first?.buffer.byteLength).toBe(800)
    inArena(() => {
      const again = allocate('float64', 100)
      expect(again.every((v) => v === 0)).toBe(true)
    })
  })

  it('takes at most 4 MB in a call: past the cap the heap serves, and what is held stays bounded', () => {
    expect(CAP_CHUNKS * CHUNK_BYTES).toBe(4 * 1024 * 1024)
    const held = inArena(() => {
      const arrays: Float64Array[] = []
      for (let i = 0; i < 8000; i++) arrays.push(allocate('float64', 100))
      expect(servingChunks()?.length).toBe(CAP_CHUNKS)
      return arrays
    })
    // The copy-out made every array exact, so nothing here pins a chunk.
    expect(held.every((a) => a.buffer.byteLength === 800)).toBe(true)
    // Kept by a closure instead, the arrays pin at most the cap and the rest are ordinary arrays.
    const pinned: Float64Array[] = []
    inArena(() => {
      for (let i = 0; i < 8000; i++) pinned.push(allocate('float64', 100))
    })
    const chunks = new Set(pinned.map((a) => a.buffer).filter((b) => b.byteLength === CHUNK_BYTES))
    expect(chunks.size).toBe(CAP_CHUNKS)
    expect(pinned.filter((a) => a.buffer.byteLength === 800).length).toBe(8000 - 5 * CAP_CHUNKS)
  })

  it('closes when the call throws, and a call inside a call joins it', () => {
    expect(() =>
      inArena(() => {
        expect(scopeIsOpen()).toBe(true)
        throw new Error('boom')
      }),
    ).toThrow('boom')
    expect(scopeIsOpen()).toBe(false)
    expect(allocate('float64', 100).buffer.byteLength).toBe(800)
    inArena(() => {
      const outer = allocate('float64', 100)
      const inner = inArena(() => allocate('float64', 100))
      // The inner call shares the arena and does not copy out: only the outermost call does.
      expect(inner.buffer).toBe(outer.buffer)
      expect(scopeIsOpen()).toBe(true)
    })
    expect(scopeIsOpen()).toBe(false)
  })

  it('opens and closes scopes by hand, balanced', () => {
    const scope = openScope(true)
    expect(scopeIsOpen()).toBe(true)
    expect(scope?.chunks.length).toBe(0)
    allocate('int32', 100)
    expect(scope?.chunks.length).toBe(1)
    closeScope(scope)
    expect(scopeIsOpen()).toBe(false)
    expect(servingChunks()).toBeNull()
  })
})

describe('the copy-out of a call', () => {
  it('copies arena-backed tensors, typed arrays and what is inside arrays and plain objects into exact storage', () => {
    const result = inArena(() => {
      const a = ones([100])
      return {
        tensor: a,
        view: reshape(mul(a, 2), [10, 10]) as Tensor,
        typed: allocate('float32', 40).fill(2),
        list: [mul(a, 3), [mul(a, 4)]] as Tensor[] | [Tensor, Tensor[]],
        nested: { deep: { t: mul(a, 5) as Tensor } },
        count: 7,
        name: 'x',
      }
    })
    expect(exact(result.tensor)).toBe(true)
    expect(exact(result.view)).toBe(true)
    expect(result.view.shape).toEqual([10, 10])
    expect(result.view.data.every((v) => v === 2)).toBe(true)
    expect(result.typed.buffer.byteLength).toBe(160)
    expect(result.typed.every((v) => v === 2)).toBe(true)
    const [t3, inner] = result.list as [Tensor, Tensor[]]
    expect(exact(t3)).toBe(true)
    expect(exact((inner as Tensor[])[0] as Tensor)).toBe(true)
    expect(exact(result.nested.deep.t)).toBe(true)
    expect(result.count).toBe(7)
    expect(result.name).toBe('x')
  })

  it('returns what it did not copy as it is: the same objects when nothing is arena-backed', () => {
    const outside = ones([100])
    const record = { a: outside, b: [outside, 1], c: 'text' }
    expect(inArena(() => outside)).toBe(outside)
    expect(inArena(() => record)).toBe(record)
    const small = inArena(() => zeros([3]))
    expect(small.data.buffer.byteLength).toBe(24)
    // A record is rebuilt only where something below it was copied.
    const mixed = inArena(() => ({ keep: outside, fresh: ones([100]), list: [outside] }))
    expect(mixed.keep).toBe(outside)
    expect(exact(mixed.fresh)).toBe(true)
  })

  it('does not enter class instances or functions: a tensor held by one keeps its chunk (retention, not corruption)', () => {
    class Holder {
      constructor(readonly held: Tensor) {}
    }
    const holder = inArena(() => new Holder(ones([100])))
    expect(inChunk(holder.held)).toBe(true)
    expect(holder.held.data.every((v) => v === 1)).toBe(true)
  })

  it('leaves a typed array that was not made in the arena, and a DataView, alone', () => {
    const array = new Float64Array(100)
    const view = new DataView(new ArrayBuffer(16))
    expect(inArena(() => [array, view])).toEqual([array, view])
  })
})

describe('retain', () => {
  it('copies what is arena-backed inside a call and is the identity outside one', () => {
    const outside = ones([100])
    expect(retain(outside)).toBe(outside)
    inArena(() => {
      const temporary = mul(ones([100]), 2) as Tensor
      const kept = retain(temporary)
      expect(inChunk(temporary)).toBe(true)
      expect(exact(kept)).toBe(true)
      expect(kept.data.every((v) => v === 2)).toBe(true)
      expect(retain(outside)).toBe(outside)
      const list = retain([temporary, { t: temporary }, 'x'])
      expect(exact(list[0] as Tensor)).toBe(true)
      expect(exact((list[1] as { t: Tensor }).t)).toBe(true)
    })
  })
})

describe('the poison setting', () => {
  it('turns an array that escaped its call into NaN (float), -1 (int32) and 255 (bool), and leaves the copy-out alone', () => {
    configureArena({ poison: true })
    const escaped: { f64?: Float64Array; f32?: Float32Array; i32?: Int32Array; b?: Uint8Array } = {}
    const returned = inArena(() => {
      escaped.f64 = allocate('float64', 100).fill(1)
      escaped.f32 = allocate('float32', 100).fill(1)
      escaped.i32 = allocate('int32', 100).fill(1)
      escaped.b = allocate('bool', 100).fill(1)
      return ones([100])
    })
    expect(escaped.f64?.every(Number.isNaN)).toBe(true)
    expect(escaped.f32?.every(Number.isNaN)).toBe(true)
    expect(escaped.i32?.every((v) => v === -1)).toBe(true)
    expect(escaped.b?.every((v) => v === 255)).toBe(true)
    expect(returned.data.every((v) => v === 1)).toBe(true)
  })

  it('leaves an escaped array correct when the setting is off', () => {
    let escaped: Float64Array | undefined
    inArena(() => {
      escaped = allocate('float64', 100).fill(1)
    })
    expect(escaped?.every((v) => v === 1)).toBe(true)
  })

  it('poisons when the call throws, and a retained copy survives', () => {
    configureArena({ poison: true })
    let escaped: Float64Array | undefined
    let kept: Tensor | undefined
    expect(() =>
      inArena(() => {
        escaped = allocate('float64', 100).fill(1)
        kept = retain(fromStorage(escaped, [100], 'float64'))
        throw new Error('boom')
      }),
    ).toThrow('boom')
    expect(escaped?.every(Number.isNaN)).toBe(true)
    expect(kept?.data.every((v) => v === 1)).toBe(true)
  })
})

describe('the settings', () => {
  it('returns the settings from before, so a caller can put them back', () => {
    const was = configureArena({ enabled: false, poison: true })
    expect(was).toEqual({ enabled: true, poison: false })
    expect(configureArena(was)).toEqual({ enabled: false, poison: true })
    expect(configureArena({})).toEqual({ enabled: true, poison: false })
  })

  it('reads OMAI_ARENA=off and OMAI_ARENA_POISON=1 from the environment when the module loads', async () => {
    vi.stubEnv('OMAI_ARENA', 'off')
    vi.stubEnv('OMAI_ARENA_POISON', '1')
    vi.resetModules()
    const off = await import('./_arena.ts')
    expect(off.arenaIsEnabled()).toBe(false)
    expect(off.setArenaSettings({})).toEqual({ enabled: false, poison: true })
    vi.stubEnv('OMAI_ARENA', 'on')
    vi.stubEnv('OMAI_ARENA_POISON', '0')
    vi.resetModules()
    const on = await import('./_arena.ts')
    expect(on.setArenaSettings({})).toEqual({ enabled: true, poison: false })
    vi.unstubAllEnvs()
    vi.resetModules()
  })
})
