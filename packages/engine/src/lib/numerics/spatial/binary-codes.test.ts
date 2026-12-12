import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import {
  arange,
  argsort,
  full,
  matmul,
  mul,
  oneHot,
  ones,
  sub,
  sum,
  toArray,
  toFlat,
  transpose,
  type Value,
} from '../../tensor/index.ts'
import { binaryCodes, hammingSimilarities, rescore, unpackCodes } from './binary-codes.ts'

const flat = (t: Value): number[] => Array.from(toFlat(t))

describe('binaryCodes', () => {
  it('sets bit j of word floor(j / 32) for a positive coordinate and pads with zeros', () => {
    expect(toArray(binaryCodes([[1, -1, 0.5, 2]]).words)).toEqual([[13]])
    // Zero and negative give 0; 40 coordinates take two words, the second holding bits 32 to 39.
    const x = sub(mul(sum(oneHot([0, 31, 32, 39], 40), 0), 2), 1)
    const codes = binaryCodes(x)
    expect(codes.bits).toBe(40)
    expect(codes.words.shape).toEqual([1, 2])
    expect(flat(codes.words)).toEqual([1 | (1 << 31), 1 | (1 << 7)])
    expect(binaryCodes(x).words.shape).toEqual([1, 2])
    // A zero is not positive.
    expect(toArray(binaryCodes([[0, 1]]).words)).toEqual([[2]])
    expect(() => binaryCodes(normal(key(0), [2, 2, 2]))).toThrow(/expected/)
  })

  it('unpacks to the signs of the coordinates, +1 for positive and -1 otherwise', () => {
    const x = normal(key(1), [5, 70])
    const signs = flat(unpackCodes(binaryCodes(x)))
    flat(x).forEach((v, i) => {
      expect(signs[i]).toBe(v > 0 ? 1 : -1)
    })
  })
})

describe('hammingSimilarities', () => {
  it('counts the agreeing bits: (bits + dot product of the signs) / 2, for float or packed queries', () => {
    const queries = normal(key(2), [6, 70])
    const stored = binaryCodes(normal(key(3), [9, 70]))
    const byFloat = hammingSimilarities(queries, stored)
    const byCode = hammingSimilarities(binaryCodes(queries), stored)
    expect(byFloat.shape).toEqual([6, 9])
    expect(flat(byCode)).toEqual(flat(byFloat))
    const dots = flat(matmul(unpackCodes(binaryCodes(queries)), transpose(unpackCodes(stored))))
    flat(byFloat).forEach((v, i) => {
      expect(v).toBe((70 + (dots[i] as number)) / 2)
    })
  })

  it('is the number of bits for a code against itself and 0 against its complement, with the sign bit of a word counted', () => {
    const x = normal(key(4), [3, 64])
    const own = hammingSimilarities(binaryCodes(x), binaryCodes(x))
    for (let i = 0; i < 3; i++) expect((toArray(own) as number[][])[i]?.[i]).toBe(64)
    const opposite = hammingSimilarities(binaryCodes(x), binaryCodes(mul(x, -1)))
    for (let i = 0; i < 3; i++) expect((toArray(opposite) as number[][])[i]?.[i]).toBe(0)
    const negated = hammingSimilarities(binaryCodes(ones([1, 32])), binaryCodes(full([1, 32], -1)))
    expect(toArray(negated)).toEqual([[0]])
    expect(toArray(hammingSimilarities(binaryCodes(ones([1, 32])), binaryCodes(ones([1, 32]))))).toEqual([[32]])
  })

  it('refuses codes of different lengths', () => {
    expect(() => hammingSimilarities(binaryCodes([[1, 2]]), binaryCodes([[1, 2, 3]]))).toThrow(/bits/)
  })
})

describe('rescore', () => {
  it('keeps the best k candidates by the accurate score, best first, with their ids', () => {
    const out = rescore([[7, 3, 5, 9]], [[0.1, 0.9, 0.5, 0.7]], 3)
    expect(toArray(out.indices)).toEqual([[3, 9, 5]])
    expect(toArray(out.scores)).toEqual([[0.9, 0.7, 0.5]])
    expect(() => rescore([[1, 2]], [[1, 2, 3]], 1)).toThrow(/differ/)
  })

  it('never finds a worse best document than the binary stage alone, and the true best when every document is a candidate', () => {
    const docs = normal(key(5), [120, 48])
    const queries = normal(key(6), [8, 48])
    const exact = flat(matmul(queries, transpose(docs)))
    const coarse = hammingSimilarities(queries, binaryCodes(docs))
    const order = toArray(argsort(coarse, 1, true)) as number[][]
    for (let q = 0; q < 8; q++) {
      const score = (doc: number): number => exact[q * 120 + doc] as number
      const candidates = (order[q] as number[]).slice(0, 15)
      const best = rescore([candidates], [candidates.map(score)], 1)
      expect(score((toArray(best.indices) as number[][])[0]?.[0] as number)).toBeGreaterThanOrEqual(
        score(candidates[0] as number),
      )
      const all = Array.from(toFlat(arange(120)))
      const everything = rescore([all], [all.map(score)], 1)
      expect((toArray(everything.scores) as number[][])[0]?.[0]).toBe(Math.max(...all.map(score)))
    }
  })
})
