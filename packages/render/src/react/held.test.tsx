import { afterEach, describe, expect, it } from 'vitest'
import type { Range } from '../figure/aspect.ts'
import { mountHook, resetGlobals } from './_harness.tsx'
import { heldRange, useHeldRange } from './held.ts'

afterEach(resetGlobals)

describe('heldRange', () => {
  it('grows or keeps, and ignores a fit that is not finite', () => {
    const held: Range = [0, 1]
    expect(heldRange(held, [0.2, 0.8])).toBe(held)
    expect(heldRange(held, [0, 3])).toEqual([0, 3])
    expect(heldRange(held, [Number.NaN, 3])).toBe(held)
    expect(heldRange(held, [-5, 5], 'initial')).toBe(held)
    expect(heldRange(undefined, [2, 3])).toEqual([2, 3])
  })
})

describe('useHeldRange', () => {
  it('grows across renders and restarts when the key changes', async () => {
    const at: { fit: Range; key: string } = { fit: [0, 1], key: 'a' }
    const m = await mountHook(() => useHeldRange(at.fit, at.key))
    const render = async (fit: Range, key: string): Promise<Range> => {
      Object.assign(at, { fit, key })
      await m.rerender()
      return m.current
    }
    expect(await render([0, 2], 'a')).toEqual([0, 2])
    expect(await render([0.5, 0.6], 'a')).toEqual([0, 2])
    expect(await render([5, 6], 'b')).toEqual([5, 6])
  })
})
