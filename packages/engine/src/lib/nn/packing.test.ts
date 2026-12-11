import { describe, expect, it } from 'vitest'
import { key, randint } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { attentionMask } from './functional/attention-masks.ts'
import { documentAttentionMask, type PackedCell, packingCosts, packSequences } from './packing.ts'

const docs = (rows: readonly (readonly PackedCell[])[]): number[][] => rows.map((row) => row.map((cell) => cell.doc))
const real = (rows: readonly (readonly PackedCell[])[]): PackedCell[] => rows.flat().filter((cell) => cell.doc >= 0)

describe('packSequences', () => {
  it('concatenates documents and cuts the stream: only the last sequence is padded', () => {
    expect(docs(packSequences([4, 3, 2, 5], 6, 'concatenate'))).toEqual([
      [0, 0, 0, 0, 1, 1],
      [1, 2, 2, 3, 3, 3],
      [3, 3, -1, -1, -1, -1],
    ])
    const rows = packSequences([4, 3, 2, 5], 6, 'concatenate')
    // Positions continue across the cut.
    expect(rows[1]?.[0]).toEqual({ doc: 1, pos: 2 })
    expect(rows[2]?.[2]).toEqual(PADDING)
    expect(packSequences([], 6, 'concatenate')).toEqual([])
    expect(packSequences([0, 0], 6, 'best-fit')).toEqual([])
  })

  it('packs best-fit decreasing: the longest first, each into the fullest sequence it fits', () => {
    expect(docs(packSequences([4, 3, 2, 5], 6, 'best-fit'))).toEqual([
      [3, 3, 3, 3, 3, -1],
      [0, 0, 0, 0, 2, 2],
      [1, 1, 1, -1, -1, -1],
    ])
    // The classical bin-packing instance 7 6 5 4 3 2 into bins of 10 fills three bins exactly.
    const rows = docs(packSequences([7, 6, 5, 4, 3, 2], 10, 'best-fit'))
    expect(rows).toEqual([
      [0, 0, 0, 0, 0, 0, 0, 4, 4, 4],
      [1, 1, 1, 1, 1, 1, 3, 3, 3, 3],
      [2, 2, 2, 2, 2, 5, 5, -1, -1, -1],
    ])
  })

  it('pads each piece into a sequence of its own, cutting a long document into sequence-length pieces', () => {
    const rows = packSequences([3, 15], 6, 'pad')
    expect(docs(rows)).toEqual([
      [0, 0, 0, -1, -1, -1],
      [1, 1, 1, 1, 1, 1],
      [1, 1, 1, 1, 1, 1],
      [1, 1, 1, -1, -1, -1],
    ])
    expect(rows[2]?.[0]).toEqual({ doc: 1, pos: 6 })
    expect(rows[3]?.[2]).toEqual({ doc: 1, pos: 14 })
  })

  it('keeps every token exactly once, in order within its document, whatever the method', () => {
    const lengths = toFlat(randint(key(1), [14], 1, 13))
    const seqLen = 8
    for (const method of ['concatenate', 'best-fit', 'pad'] as const) {
      const rows = packSequences(lengths, seqLen, method)
      for (const row of rows) expect(row.length).toBe(seqLen)
      const seen = new Map<number, number[]>()
      for (const { doc, pos } of real(rows)) seen.set(doc, [...(seen.get(doc) ?? []), pos])
      lengths.forEach((n, doc) => {
        const positions = [...(seen.get(doc) ?? [])].sort((a, b) => a - b)
        expect(positions, `${method}, document ${doc}`).toEqual(Array.from({ length: n }, (_, i) => i))
      })
      expect(real(rows).length).toBe(lengths.reduce((a, b) => a + b, 0))
    }
  })

  it('wastes least with best-fit, never cuts a document that fits a sequence, and costs what the counts say', () => {
    const lengths = toFlat(randint(key(2), [30], 1, 8))
    const seqLen = 8
    const total = lengths.reduce((a, b) => a + b, 0)
    const cost = (method: 'concatenate' | 'best-fit' | 'pad') => packingCosts(packSequences(lengths, seqLen, method))
    expect(cost('concatenate').tokens).toBe(total)
    expect(cost('concatenate').padding).toBeLessThan(seqLen)
    expect(cost('best-fit').cutOff).toBe(0)
    expect(cost('pad').cutOff).toBe(0)
    expect(cost('pad').padding).toBe(lengths.length * seqLen - total)
    expect(cost('best-fit').padding).toBeLessThan(cost('pad').padding)
    expect(cost('concatenate').cutOff).toBeGreaterThan(0)
    // Best-fit decreasing never needs more than 11/9 of the least possible number of sequences, plus one.
    const rows = packSequences(lengths, seqLen, 'best-fit').length
    expect(rows).toBeLessThanOrEqual(Math.ceil(total / seqLen) * (11 / 9) + 1)
    expect(rows).toBeGreaterThanOrEqual(Math.ceil(total / seqLen))
    // A document that fits a sequence sits whole in one.
    for (const row of packSequences(lengths, seqLen, 'best-fit')) {
      const first = new Map<number, number>()
      for (const cell of row) if (cell.doc >= 0 && !first.has(cell.doc)) first.set(cell.doc, cell.pos)
      for (const [, start] of first) expect(start).toBe(0)
    }
  })

  it('counts the padding and the cut-off tokens of a packing', () => {
    expect(packingCosts(packSequences([4, 3, 2, 5], 6, 'concatenate'))).toEqual({ padding: 4, tokens: 14, cutOff: 3 })
    expect(packingCosts(packSequences([4, 3, 2, 5], 6, 'best-fit'))).toEqual({ padding: 4, tokens: 14, cutOff: 0 })
    expect(packingCosts([])).toEqual({ padding: 0, tokens: 0, cutOff: 0 })
  })

  it('refuses a sequence length or a document length it cannot use', () => {
    expect(() => packSequences([3], 0, 'pad')).toThrow(/positive integer/)
    expect(() => packSequences([3], 2.5, 'pad')).toThrow(/positive integer/)
    expect(() => packSequences([3, -1], 4, 'pad')).toThrow(/non-negative integers/)
    expect(() => packSequences([3, 1.5], 4, 'best-fit')).toThrow(/non-negative integers/)
  })
})

describe('documentAttentionMask', () => {
  const [row] = packSequences([3, 2], 7, 'concatenate') as [PackedCell[]]
  const lines = (m: ReturnType<typeof documentAttentionMask>): string[] => {
    const flat = toFlat(m)
    const n = m.shape[0] ?? 0
    return Array.from({ length: n }, (_, i) => flat.slice(i * n, (i + 1) * n).join(''))
  }

  it('is causal within each document, closed to the other documents and to padding', () => {
    expect(lines(documentAttentionMask(row))).toEqual([
      '1000000',
      '1100000',
      '1110000',
      '0001000',
      '0001100',
      '0000000',
      '0000000',
    ])
    const same = toFlat(documentAttentionMask(row))
    const direct = toFlat(attentionMask(7, { sameDocument: [0, 0, 0, 1, 1, -1, -1] }))
    expect(same).toEqual(direct)
  })

  it('lets real tokens read across documents when told not to separate them, still never padding', () => {
    expect(lines(documentAttentionMask(row, { sameDocument: false }))).toEqual([
      '1000000',
      '1100000',
      '1110000',
      '1111000',
      '1111100',
      '0000000',
      '0000000',
    ])
    expect(lines(documentAttentionMask(row, { causal: false })).slice(0, 3)).toEqual(['1110000', '1110000', '1110000'])
  })
})

const PADDING: PackedCell = { doc: -1, pos: -1 }
