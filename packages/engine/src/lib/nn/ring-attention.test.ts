import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { arange, full, tensor, toArray, toFlat, zeros } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { attention } from './functional/attention.ts'
import { type RingLayout, type RingState, ringAttention, ringAttentionAlgorithm, ringOwners } from './ring-attention.ts'

const n = 16
const q = normal(key(1), [n, 3])
const k = normal(key(2), [n, 3])
const v = normal(key(3), [n, 2])

/** The owner of token t, written out from the definition of each layout. */
const ownerOf = (layout: RingLayout, tokens: number, devices: number, t: number): number => {
  if (layout === 'striped') return t % devices
  if (layout === 'contiguous') return Math.floor(t / (tokens / devices))
  const chunk = Math.floor(t / (tokens / (2 * devices)))
  return chunk < devices ? chunk : 2 * devices - 1 - chunk
}

/** Pairs per step and device, and the step each pair is folded in, by looping over every pair at every step. */
function bruteForce(layout: RingLayout, devices: number, causal: boolean): { work: number[][]; folded: number[][] } {
  const work: number[][] = []
  const folded: number[][] = []
  for (let i = 0; i < n; i++) folded.push(toFlat(full([n], Number.NaN)))
  for (let s = 0; s < devices; s++) {
    const row = toFlat(zeros([devices]))
    for (let i = 0; i < n; i++) {
      const device = ownerOf(layout, n, devices, i)
      // At step s a device holds the keys and values of device (device - s) mod P.
      const held = (((device - s) % devices) + devices) % devices
      for (let j = 0; j < n; j++) {
        if (ownerOf(layout, n, devices, j) !== held || (causal && j > i)) continue
        row[device] = (row[device] as number) + 1
        ;(folded[i] as number[])[j] = s + 1
      }
    }
    work.push(row)
  }
  return { work, folded }
}

describe('ringOwners', () => {
  it('assigns tokens to devices in blocks, stripes or the zigzag of chunks i and 2P - 1 - i', () => {
    expect(ringOwners(8, 2, 'contiguous')).toEqual([0, 0, 0, 0, 1, 1, 1, 1])
    expect(ringOwners(8, 2, 'striped')).toEqual([0, 1, 0, 1, 0, 1, 0, 1])
    expect(ringOwners(8, 2, 'zigzag')).toEqual([0, 0, 1, 1, 1, 1, 0, 0])
    expect(ringOwners(16, 4, 'zigzag')).toEqual([0, 0, 1, 1, 2, 2, 3, 3, 3, 3, 2, 2, 1, 1, 0, 0])
    for (const layout of ['contiguous', 'striped', 'zigzag'] as const)
      expect(ringOwners(16, 4, layout)).toEqual(toFlat(arange(16)).map((t) => ownerOf(layout, 16, 4, t)))
  })

  it('refuses devices that do not divide the tokens into equal chunks', () => {
    expect(() => ringOwners(10, 4, 'striped')).toThrow(/10 tokens do not split into 4/)
    expect(() => ringOwners(12, 4, 'zigzag')).toThrow(/12 tokens do not split into 8/)
    expect(() => ringOwners(8, 0)).toThrow(/devices/)
  })
})

describe('ringAttention', () => {
  const layouts = ['contiguous', 'striped', 'zigzag'] as const

  it('ends with exact attention for every layout, device count and mask', () => {
    for (const causal of [false, true]) {
      const want = attention(q, k, v, causal ? { causal: true } : {}).output
      const wantFlat = toFlat(want)
      for (const layout of layouts) {
        for (const devices of [1, 2, 4]) {
          const got = toFlat(ringAttention(q, k, v, { devices, causal, layout }).output)
          expect(got.length).toBe(wantFlat.length)
          for (let i = 0; i < got.length; i++)
            expect(Math.abs((got[i] as number) - (wantFlat[i] as number))).toBeLessThan(1e-12)
        }
      }
    }
  })

  it('records the pairs each device computes at each step and the step of each pair, as the definition says', () => {
    for (const causal of [false, true]) {
      for (const layout of layouts) {
        for (const devices of [2, 4]) {
          const state = ringAttention(q, k, v, { devices, causal, layout })
          const expected = bruteForce(layout, devices, causal)
          expect(state.work).toEqual(expected.work)
          expect(toArray(state.folded)).toEqual(expected.folded)
          expect(state.owner).toEqual(ringOwners(n, devices, layout))
          // Every pair is computed once: the total is n^2, or n(n + 1)/2 under a causal mask.
          const total = state.work.flat().reduce((a, b) => a + b, 0)
          expect(total).toBe(causal ? (n * (n + 1)) / 2 : n * n)
          expect(toFlat(state.folded).filter(Number.isNaN).length).toBe(n * n - total)
        }
      }
    }
  })

  it('moves the keys one device round the ring per step', () => {
    const alg = ringAttentionAlgorithm(q, k, v, { devices: 4 })
    expect(alg.init(key(0)).holds).toEqual([-1, -1, -1, -1])
    const after = (steps: number): RingState => runAlgorithm(alg, { maxSteps: steps, seed: 0 }).state
    expect(after(1).holds).toEqual([0, 1, 2, 3])
    expect(after(2).holds).toEqual([3, 0, 1, 2])
    expect(after(4).holds).toEqual([1, 2, 3, 0])
    expect(after(4).t).toBe(4)
    // The output improves as keys arrive: after one step each query has seen only its own device's keys.
    expect(after(1).folded.shape).toEqual([n, n])
    const partial = toFlat(after(1).output)
    const whole = toFlat(after(4).output)
    expect(partial.some((x, i) => Math.abs(x - (whole[i] as number)) > 1e-3)).toBe(true)
  })

  it('shows why layout matters under a causal mask: the busiest device sets the time of each step', () => {
    const time = (layout: RingLayout): number =>
      ringAttention(q, k, v, { devices: 4, causal: true, layout }).work.reduce(
        (sum, step) => sum + Math.max(...step),
        0,
      )
    // Contiguous: one 4 x 4 triangle (10 pairs), then full blocks of 16 for every later step. Striped: 10 every step.
    expect(time('contiguous')).toBe(10 + 16 + 16 + 16)
    expect(time('striped')).toBe(4 * 10)
    // Zigzag: the diagonal step (10 pairs) and then 8 pairs on every device at every step, 136 / 4 = 34 per device.
    expect(time('zigzag')).toBe(10 + 8 + 8 + 8)
    // The same total work, so the balanced layouts waste less of it idling.
    const idle = (layout: RingLayout): number =>
      ringAttention(q, k, v, { devices: 4, causal: true, layout }).work.reduce(
        (sum, step) => sum + step.reduce((idleSteps, w) => idleSteps + (Math.max(...step) - w), 0),
        0,
      )
    expect(idle('contiguous')).toBe(16 + 32 + 48)
    expect(idle('striped')).toBe(4 + 8 + 12)
    expect(idle('zigzag')).toBe(0)
  })

  it('has one device do everything in one step', () => {
    const state = ringAttention(q, k, v, { devices: 1, causal: true })
    expect(state.work).toEqual([[(n * (n + 1)) / 2]])
    expect(state.t).toBe(1)
  })

  it('takes a score scale, checks its shapes and survives a checkpoint', () => {
    const scaled = toFlat(ringAttention(q, k, v, { devices: 2, scale: 0.1 }).output)
    const want = toFlat(attention(q, k, v, { scale: 0.1 }).output)
    for (let i = 0; i < scaled.length; i++)
      expect(Math.abs((scaled[i] as number) - (want[i] as number))).toBeLessThan(1e-12)
    expect(() => ringAttentionAlgorithm(q, normal(key(4), [n, 2]), v, { devices: 2 })).toThrow(/same n/)
    expect(() => ringAttentionAlgorithm(q, k, v, { devices: 3 })).toThrow(/do not split/)
    const alg = ringAttentionAlgorithm(q, k, v, { devices: 2, causal: true })
    const mid = runAlgorithm(alg, { maxSteps: 1, seed: 0 }).state
    const back = (alg.deserialise as (j: unknown) => RingState)(alg.serialise?.(mid))
    expect(back.t).toBe(1)
    expect(back.work).toEqual(mid.work)
    expect(toFlat(back.folded)).toEqual(toFlat(mid.folded).map((x) => x))
    expect(toFlat(back.max)).toEqual(toFlat(mid.max))
  })
})

describe('a key that a score of -Infinity forbids', () => {
  const queries = tensor([
    [1, 1],
    [1, 1],
  ])
  const values = tensor([[1], [3]])

  it('is left out of the softmax, and the run completes', () => {
    const keys = tensor([
      [Number.NEGATIVE_INFINITY, 0],
      [0, 1],
    ])
    const r = runAlgorithm(ringAttentionAlgorithm(queries, keys, values, { devices: 2 }), { maxSteps: 10 })
    expect(r.status).toBe('completed')
    expect(toFlat(r.state.output)).toEqual([3, 3])
  })

  it('still ends diverged on a score that is not a number', () => {
    const keys = tensor([
      [Number.NaN, 0],
      [0, 1],
    ])
    const r = runAlgorithm(ringAttentionAlgorithm(queries, keys, values, { devices: 2 }), { maxSteps: 10 })
    expect(r.status).toBe('diverged')
  })
})
