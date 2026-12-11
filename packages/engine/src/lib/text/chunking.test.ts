import { describe, expect, it } from 'vitest'
import { chunkSpans, chunkTokens } from './chunking.ts'

describe('chunkSpans', () => {
  it('cuts windows of size tokens every size - overlap tokens and pulls the last one back to the end', () => {
    expect(chunkSpans(10, { size: 4, overlap: 1 })).toEqual([
      [0, 4],
      [3, 7],
      [6, 10],
    ])
    expect(chunkSpans(11, { size: 4, overlap: 1 })).toEqual([
      [0, 4],
      [3, 7],
      [6, 10],
      [7, 11],
    ])
    expect(chunkSpans(8, { size: 4 })).toEqual([
      [0, 4],
      [4, 8],
    ])
    expect(chunkSpans(4, { size: 4, overlap: 2 })).toEqual([[0, 4]])
  })

  it('gives one window for a document no longer than size, including an empty one', () => {
    expect(chunkSpans(3, { size: 4 })).toEqual([[0, 3]])
    expect(chunkSpans(0, { size: 4 })).toEqual([[0, 0]])
    expect(chunkSpans(1, { size: 1 })).toEqual([[0, 1]])
  })

  it('covers the document, keeps every window at size and puts every short span inside a window', () => {
    for (const [length, size, overlap] of [
      [10, 4, 1],
      [11, 4, 3],
      [37, 8, 2],
      [100, 16, 0],
      [20, 5, 4],
      [9, 3, 1],
    ] as const) {
      const spans = chunkSpans(length, { size, overlap })
      expect(spans[0]?.[0]).toBe(0)
      expect(spans[spans.length - 1]?.[1]).toBe(length)
      const stride = size - overlap
      expect(spans.length).toBe(Math.ceil((length - size) / stride) + 1)
      spans.forEach(([start, end], i) => {
        expect(end - start).toBe(size)
        if (i > 0) {
          const [prevStart, prevEnd] = spans[i - 1] as [number, number]
          // Neighbours overlap by at least the overlap and leave no gap.
          expect(prevEnd - start).toBeGreaterThanOrEqual(overlap)
          expect(start).toBeGreaterThan(prevStart)
        }
      })
      // Every span of at most overlap + 1 tokens lies inside one window.
      for (let a = 0; a < length; a++) {
        for (let b = a + 1; b <= Math.min(length, a + overlap + 1); b++) {
          expect(spans.some(([start, end]) => start <= a && b <= end)).toBe(true)
        }
      }
    }
  })

  it('refuses a size, overlap or length out of range', () => {
    expect(() => chunkSpans(10, { size: 0 })).toThrow(/size/)
    expect(() => chunkSpans(10, { size: 2.5 })).toThrow(/size/)
    expect(() => chunkSpans(10, { size: 4, overlap: 4 })).toThrow(/overlap/)
    expect(() => chunkSpans(10, { size: 4, overlap: -1 })).toThrow(/overlap/)
    expect(() => chunkSpans(-1, { size: 4 })).toThrow(/length/)
  })
})

describe('chunkTokens', () => {
  it('returns the tokens of each window, whatever the tokens are', () => {
    expect(chunkTokens(['a', 'b', 'c', 'd', 'e'], { size: 3, overlap: 1 })).toEqual([
      ['a', 'b', 'c'],
      ['c', 'd', 'e'],
    ])
    const ids = [5, 6, 7, 8, 9, 10]
    const chunks = chunkTokens(ids, { size: 4, overlap: 2 })
    expect(chunks).toEqual([
      [5, 6, 7, 8],
      [7, 8, 9, 10],
    ])
    expect(chunkTokens([], { size: 2 })).toEqual([[]])
  })
})
