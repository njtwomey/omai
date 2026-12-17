import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { labellingFunctions, labellingVotes } from './weak-labels.ts'

const extra = (truth: { extra?: Readonly<Record<string, unknown>> | undefined }, name: string): number[] =>
  toFlat(truth.extra?.[name] as Tensor) as number[]

describe('labellingVotes', () => {
  it('votes at the chosen coverage and accuracy', () => {
    const d = labellingVotes({ n: 20000, classes: 3, accuracies: [0.9, 0.5], coverages: [0.8, 0.3], key: key(1) })
    for (const [name, want] of [
      ['realisedAccuracy', [0.9, 0.5]],
      ['realisedCoverage', [0.8, 0.3]],
    ] as const)
      for (const [j, v] of extra(d.truth, name).entries()) expect(Math.abs(v - (want[j] ?? 0))).toBeLessThan(0.02)
  })

  it('copies votes with the given probability', () => {
    const d = labellingVotes({
      n: 4000,
      accuracies: [0.9, 0.55, 0.55],
      coverages: [0.7, 0.7, 0.7],
      copies: [
        { from: 0, to: 1, probability: 1 },
        { from: 0, to: 2, probability: 0.5 },
      ],
      key: key(2),
    })
    const votes = toArray(d.data.x) as number[][]
    expect(votes.every((r) => r[1] === r[0])).toBe(true)
    const agree = votes.filter((r) => r[2] === r[0]).length / votes.length
    expect(agree).toBeGreaterThan(0.65)
    expect(agree).toBeLessThan(0.8)
    expect(Math.abs((extra(d.truth, 'realisedAccuracy')[2] ?? 0) - 0.725)).toBeLessThan(0.03)
    expect(d.truth.extra?.['dependencies']).toHaveLength(2)
    expect(() =>
      labellingVotes({
        n: 1,
        accuracies: [1],
        coverages: [1],
        copies: [{ from: 0, to: 0, probability: 1 }],
        key: key(0),
      }),
    ).toThrow(/copy/)
  })

  it("records what the generator's own functions did", () => {
    const d = generate(labellingFunctions, { knobs: { n: 5000, functions: 3, duplicates: 1 } })
    const nominal = d.truth.extra?.['accuracy'] as number[]
    const realised = extra(d.truth, 'realisedAccuracy')
    expect(realised).toHaveLength(4)
    for (const [j, a] of nominal.entries()) expect(Math.abs((realised[j] ?? 0) - a)).toBeLessThan(0.04)
    expect(realised[3]).toBe(realised[0])
  })
})
