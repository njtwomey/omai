import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { majorityTask, parityTask, permutationComposition } from './sequence-tasks.ts'

/** The rows of a padded sequence tensor, trimmed by its mask. */
const rowsOf = (data: ArrayLike<number>, mask: ArrayLike<number>, n: number, width: number): number[][] =>
  Array.from({ length: n }, (_, i) =>
    Array.from({ length: width }, (_, j) => j)
      .filter((j) => mask[i * width + j] === 1)
      .map((j) => data[i * width + j] as number),
  )

describe('majorityTask', () => {
  it('targets the most frequent symbol, the smallest on a tie', () => {
    const { data, truth } = generate(majorityTask, { key: key(0), knobs: { n: 60, symbols: 3, maxLength: 9 } })
    const solve = truth.extra?.['solve'] as (s: readonly number[]) => number[]
    const [n = 0, t = 0] = data.inputs.shape
    const inputs = rowsOf(data.inputs.data, data.inputMask.data, n, t)
    const targets = rowsOf(data.targets.data, data.targetMask.data, n, 1)
    inputs.forEach((row, i) => {
      const counts = [2, 3, 4].map((s) => row.filter((v) => v === s).length)
      const want = 2 + counts.indexOf(Math.max(...counts))
      expect(targets[i]).toEqual([want])
      expect(solve(row)).toEqual([want])
    })
    expect(solve([3, 2, 3, 3, 2])).toEqual([3])
    expect(solve([2, 3])).toEqual([2])
  })

  it('has no ties with two symbols and odd lengths, and both classes occur', () => {
    const { data } = generate(majorityTask, { key: key(1), knobs: { n: 200, minLength: 5, maxLength: 5 } })
    const seen = new Set(Array.from(data.targets.data))
    expect(seen.has(2) && seen.has(3)).toBe(true)
  })
})

describe('permutationComposition', () => {
  it('composes the permutations left to right, and the table of the truth is a group', () => {
    const { data, truth } = generate(permutationComposition, { key: key(2), knobs: { n: 40, degree: 4, maxLength: 8 } })
    const group = truth.extra?.['group'] as number[][]
    const table = truth.extra?.['table'] as number[][]
    const solve = truth.extra?.['solve'] as (s: readonly number[]) => number[]
    expect(group).toHaveLength(24)
    expect(group[0]).toEqual([0, 1, 2, 3])
    const [n = 0, t = 0] = data.inputs.shape
    const inputs = rowsOf(data.inputs.data, data.inputMask.data, n, t)
    const targets = rowsOf(data.targets.data, data.targetMask.data, n, 1)
    // The definition: apply each permutation in turn to the positions.
    inputs.forEach((row, i) => {
      let at = [0, 1, 2, 3]
      for (const token of row) {
        const g = group[token - 2] as number[]
        at = at.map((x) => g[x] as number)
      }
      expect(group[(targets[i]?.[0] ?? 0) - 2]).toEqual(at)
      expect(solve(row)).toEqual(targets[i])
    })
    // Identity on both sides, and associativity over every triple of a degree-3 group.
    for (const row of table) expect(row.length).toBe(24)
    for (let a = 0; a < 24; a++) {
      expect(table[0]?.[a]).toBe(2 + a)
      expect(table[a]?.[0]).toBe(2 + a)
    }
  })

  it('is associative and has inverses for degree 3, and S3 is not commutative', () => {
    const { truth } = generate(permutationComposition, { knobs: { n: 1, degree: 3 } })
    const table = truth.extra?.['table'] as number[][]
    const at = (a: number, b: number): number => ((table[a]?.[b] ?? 2) - 2) as number
    for (let a = 0; a < 6; a++) {
      expect(Array.from({ length: 6 }, (_, b) => at(a, b)).sort()).toEqual([0, 1, 2, 3, 4, 5])
      for (let b = 0; b < 6; b++) for (let c = 0; c < 6; c++) expect(at(at(a, b), c)).toBe(at(a, at(b, c)))
    }
    expect(at(1, 2)).not.toBe(at(2, 1))
    // Hand value: [0, 2, 1] then [1, 0, 2] puts x at [1,0,2][[0,2,1][x]] = [1, 2, 0]: rank 3 of the six.
    expect(at(1, 2)).toBe(3)
  })

  it('labels every prefix with running', () => {
    const { truth } = generate(permutationComposition, { knobs: { n: 3, degree: 3, running: true } })
    const solve = truth.extra?.['solve'] as (s: readonly number[]) => number[]
    const table = truth.extra?.['table'] as number[][]
    const word = [3, 4, 2, 7, 5]
    const products = solve(word)
    expect(products).toHaveLength(5)
    expect(products[0]).toBe(word[0])
    expect(products[4]).toBe(solve(word.slice(0, 5)).at(-1))
    expect(products[1]).toBe(table[(products[0] as number) - 2]?.[(word[1] as number) - 2])
  })
})

describe('parityTask with a scratchpad', () => {
  it('writes the running parity after every bit and supervises it at the bits', () => {
    const { data, truth } = generate(parityTask, {
      key: key(3),
      knobs: { n: 30, minLength: 1, maxLength: 7, scratchpad: true },
    })
    const [n = 0, t = 0] = data.inputs.shape
    const inputs = rowsOf(data.inputs.data, data.inputMask.data, n, t)
    const answerIndex = truth.extra?.['answerIndex'] as number[]
    const solve = truth.extra?.['solve'] as (s: readonly number[]) => number[]
    inputs.forEach((row, i) => {
      expect(row.length % 2).toBe(0)
      let parity = 0
      for (let j = 0; j < row.length; j += 2) {
        parity ^= (row[j] as number) - 2
        // The token written after the bit is the running parity (tokens 4 and 5).
        expect(row[j + 1]).toBe(4 + parity)
        expect(data.targets.data[i * t + j]).toBe(4 + parity)
        expect(data.targetMask.data[i * t + j]).toBe(1)
        expect(data.targetMask.data[i * t + j + 1]).toBe(0)
      }
      expect(answerIndex[i]).toBe(row.length - 2)
      expect(data.targets.data[i * t + (answerIndex[i] as number)]).toBe(4 + parity)
      expect(solve(row)).toEqual(Array.from(data.targets.data.slice(i * t, i * t + row.length)))
    })
    expect(data.vocabulary).toEqual(['<pad>', '<sep>', '0', '1', 'p0', 'p1'])
  })

  it('leaves the plain and running forms as they were', () => {
    const plain = generate(parityTask, { key: key(4), knobs: { n: 5 } })
    expect(plain.data.vocabulary).toEqual(['<pad>', '<sep>', '0', '1'])
    expect(plain.data.targets.shape[1]).toBe(1)
  })
})
