import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { heap } from './heap.ts'

describe('heap', () => {
  it('pops in sorted order for any input', () => {
    fc.assert(
      fc.property(fc.array(fc.double({ noNaN: true })), (xs) => {
        const h = heap((a: number, b: number) => a - b, xs.slice(0, xs.length >> 1))
        for (const x of xs.slice(xs.length >> 1)) h.push(x)
        const out: number[] = []
        while (h.size > 0) out.push(h.pop() as number)
        // -0 and +0 compare equal, so either may come first; toEqual tells them apart.
        const plain = (v: number): number => (v === 0 ? 0 : v)
        expect(out.map(plain)).toEqual([...xs].sort((a, b) => a - b).map(plain))
      }),
    )
  })

  it('works as a max-heap with a reversed comparator', () => {
    const h = heap((a: number, b: number) => b - a, [2, 9, 4])
    expect(h.peek()).toBe(9)
    expect(h.pop()).toBe(9)
    expect(h.pop()).toBe(4)
    expect(h.size).toBe(1)
    expect(heap((a: number, b: number) => a - b).pop()).toBeUndefined()
  })

  it('rebuilds from the elements of another heap without sifting them (ordered), whatever follows', () => {
    const byPriority = (a: { p: number; id: number }, b: { p: number; id: number }): number => a.p - b.p
    fc.assert(
      fc.property(
        fc.array(fc.integer({ min: -5, max: 5 }), { maxLength: 60 }),
        fc.array(fc.integer({ min: -5, max: 5 }), { maxLength: 30 }),
        fc.nat(20),
        (first, later, pops) => {
          // Equal priorities, told apart by their id: the pop order among them is the heap's layout at work.
          const source = heap(
            byPriority,
            first.map((p, id) => ({ p, id })),
          )
          for (let i = 0; i < pops; i++) source.pop()
          const stored = source.toArray()
          const sifted = heap(byPriority, stored)
          const trusted = heap(byPriority, stored, { ordered: true })
          // A heap in heap order is its own heapified form, so nothing moves, and the stored list is not written to.
          expect(trusted.toArray()).toEqual(stored)
          expect(sifted.toArray()).toEqual(stored)
          const copy = stored.map((e) => ({ ...e }))
          for (const [i, p] of later.entries()) {
            sifted.push({ p, id: 1000 + i })
            trusted.push({ p, id: 1000 + i })
          }
          const out: { p: number; id: number }[] = []
          const wanted: { p: number; id: number }[] = []
          while (trusted.size > 0) out.push(trusted.pop() as { p: number; id: number })
          while (sifted.size > 0) wanted.push(sifted.pop() as { p: number; id: number })
          expect(out).toEqual(wanted)
          expect(stored).toEqual(copy)
        },
      ),
    )
  })

  it('leaves a list as given when told it is in heap order (the caller promises the order)', () => {
    const h = heap((a: number, b: number) => a - b, [3, 2, 1], { ordered: true })
    expect(h.toArray()).toEqual([3, 2, 1])
    expect(heap((a: number, b: number) => a - b, [3, 2, 1]).toArray()).toEqual([1, 2, 3])
  })
})
