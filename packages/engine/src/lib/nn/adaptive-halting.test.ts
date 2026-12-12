import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { sum, tensor, toFlat, type Value } from '../tensor/index.ts'
import { adaptiveHalting } from './adaptive-halting.ts'

/** Graves's definition written out for one row of probabilities. */
function reference(row: readonly number[], epsilon: number, maxSteps: number) {
  let total = 0
  let n = 1
  for (; n <= maxSteps; n++) {
    const next = total + (row[n - 1] ?? 0)
    if (next >= 1 - epsilon || n === maxSteps) break
    total = next
  }
  const remainder = 1 - total
  const weights = Array.from({ length: maxSteps }, (_, k) => (k + 1 < n ? (row[k] ?? 0) : k + 1 === n ? remainder : 0))
  return { steps: n, remainder, weights, ponder: n + remainder }
}

describe('adaptiveHalting', () => {
  it('halts where the probabilities reach 1 - epsilon and gives the last step the remainder', () => {
    const h = adaptiveHalting([[0.1, 0.2, 0.9]])
    expect(toFlat(h.weights)).toEqual([0.1, 0.2, 0.7].map((v) => expect.closeTo(v, 12)))
    expect(toFlat(h.steps)).toEqual([3])
    expect(toFlat(h.remainders)[0]).toBeCloseTo(0.7, 12)
    expect(toFlat(h.ponder)[0]).toBeCloseTo(3.7, 12)
  })

  it('stops at the first step when one probability is already above 1 - epsilon', () => {
    const h = adaptiveHalting([[0.995, 0.5, 0.5]])
    expect(toFlat(h.weights)).toEqual([1, 0, 0])
    expect(toFlat(h.steps)).toEqual([1])
    expect(toFlat(h.ponder)).toEqual([2])
    // With a tighter tolerance the same row needs a second step.
    expect(toFlat(adaptiveHalting([[0.995, 0.5, 0.5]], { epsilon: 0.001 }).steps)).toEqual([2])
  })

  it('takes every step when the probabilities never reach the threshold and puts the rest on the last', () => {
    const h = adaptiveHalting([[0.1, 0.1, 0.1]])
    expect(toFlat(h.steps)).toEqual([3])
    expect(toFlat(h.remainders)[0]).toBeCloseTo(0.8, 12)
    const cut = adaptiveHalting([[0.1, 0.1, 0.9]], { maxSteps: 2 })
    expect(toFlat(cut.weights)).toEqual([0.1, 0.9].map((v) => expect.closeTo(v, 12)))
    expect(toFlat(cut.steps)).toEqual([2])
  })

  it('agrees with the definition on a table, and every row of weights sums to one', () => {
    const table = [
      [0.3, 0.3, 0.3, 0.3, 0.3],
      [0.05, 0.9, 0.2, 0.2, 0.2],
      [0.6, 0.6, 0.6, 0.6, 0.6],
      [0, 0, 0.5, 0.5, 0.1],
      [0.2, 0.1, 0.05, 0.01, 0.02],
      [1, 0, 0, 0, 0],
    ]
    for (const epsilon of [0.01, 0.2]) {
      const h = adaptiveHalting(table, { epsilon })
      const weights = toFlat(h.weights)
      const steps = toFlat(h.steps)
      const remainders = toFlat(h.remainders)
      const ponder = toFlat(h.ponder)
      table.forEach((row, i) => {
        const want = reference(row, epsilon, 5)
        expect(steps[i]).toBe(want.steps)
        expect(remainders[i]).toBeCloseTo(want.remainder, 12)
        expect(ponder[i]).toBeCloseTo(want.ponder, 12)
        let total = 0
        want.weights.forEach((w, k) => {
          expect(weights[i * 5 + k]).toBeCloseTo(w, 12)
          total += weights[i * 5 + k] ?? 0
        })
        expect(total).toBeCloseTo(1, 12)
      })
    }
  })

  it('works over any leading axes', () => {
    const h = adaptiveHalting(
      tensor([
        [
          [0.5, 0.6, 0.1],
          [0.1, 0.1, 0.1],
        ],
        [
          [0.995, 0, 0],
          [0.4, 0.4, 0.4],
        ],
      ]),
    )
    expect(h.steps.shape).toEqual([2, 2])
    expect(h.weights.shape).toEqual([2, 2, 3])
    expect(toFlat(h.steps)).toEqual([2, 3, 1, 3])
  })

  it('is differentiable: the ponder cost falls as the early probabilities rise', () => {
    // N = 3 and R = 1 - h0 - h1, so d(ponder)/dh = [-1, -1, 0] while the step count holds.
    const g = grad((h: Value) => sum(adaptiveHalting(h).ponder))(tensor([[0.1, 0.2, 0.9]]))
    expect(toFlat(g)).toEqual([-1, -1, 0].map((v) => expect.closeTo(v, 12)))
    // The weights of the first two steps are the probabilities themselves.
    const w = grad((h: Value) => sum(adaptiveHalting(h).weights))(tensor([[0.1, 0.2, 0.9]]))
    expect(toFlat(w)).toEqual([0, 0, 0].map((v) => expect.closeTo(v, 12)))
  })

  it('refuses an epsilon outside [0, 1) and a maxSteps beyond the table', () => {
    expect(() => adaptiveHalting([[0.5, 0.5]], { epsilon: 1 })).toThrow(/epsilon/)
    expect(() => adaptiveHalting([[0.5, 0.5]], { maxSteps: 3 })).toThrow(/maxSteps/)
    expect(() => adaptiveHalting([[0.5, 0.5]], { maxSteps: 0 })).toThrow(/maxSteps/)
  })
})
