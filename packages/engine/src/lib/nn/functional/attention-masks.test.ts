import { describe, expect, it } from 'vitest'
import { key, normal, randint } from '../../random/index.ts'
import { concat, sliceAxis, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { attention } from './attention.ts'
import { attentionMask } from './attention-masks.ts'

const entries = (mask: Value): boolean[][] => {
  const flat = toFlat(mask)
  const [n = 0] = mask.shape
  const rows: boolean[][] = []
  for (let i = 0; i < n; i++) rows.push(flat.slice(i * n, (i + 1) * n).map((v) => v === 1))
  return rows
}

describe('attentionMask', () => {
  it('is the lower triangle when causal, all true when not, and empty for no positions', () => {
    const causal = entries(attentionMask(5))
    for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) expect(causal[i]?.[j]).toBe(j <= i)
    expect(entries(attentionMask(4, { causal: false })).every((row) => row.every(Boolean))).toBe(true)
    expect(attentionMask(0).shape).toEqual([0, 0])
    expect(attentionMask(3).dtype).toBe('bool')
  })

  it('equals the written-out rule for documents, padding and spans in every combination', () => {
    const documents = toFlat(randint(key(3), [14], -1, 3))
    const spans: [number, number][] = [
      [2, 6],
      [9, 12],
    ]
    for (const causal of [true, false]) {
      for (const withSpans of [false, true]) {
        for (const withDocuments of [false, true]) {
          const got = entries(
            attentionMask(14, {
              causal,
              ...(withSpans ? { bidirectional: spans } : {}),
              ...(withDocuments ? { sameDocument: tensor(documents, { dtype: 'int32' }) } : {}),
            }),
          )
          for (let i = 0; i < 14; i++) {
            for (let j = 0; j < 14; j++) {
              const inSpan = spans.some(([s, e]) => i >= s && i < e && j >= s && j < e)
              let want = (causal ? j <= i : true) || (withSpans && inSpan)
              if (withDocuments) want = want && documents[i] === documents[j] && (documents[i] as number) >= 0
              expect(
                got[i]?.[j],
                `causal ${causal}, spans ${withSpans}, documents ${withDocuments}, [${i}, ${j}]`,
              ).toBe(want)
            }
          }
        }
      }
    }
  })

  it('keeps packed documents apart: attention over the packed row equals attention over each document alone', () => {
    const [q, k, v] = [normal(key(1), [6, 4]), normal(key(2), [6, 4]), normal(key(3), [6, 4])]
    const mask = attentionMask(6, { sameDocument: [0, 0, 0, 1, 1, 1] })
    const packed = attention(q, k, v, { mask }).output
    const part = (x: Value, from: number, to: number): Value => sliceAxis(x, 0, from, to)
    const first = attention(part(q, 0, 3), part(k, 0, 3), part(v, 0, 3), { causal: true }).output
    const second = attention(part(q, 3, 6), part(k, 3, 6), part(v, 3, 6), { causal: true }).output
    const alone = toFlat(concat([first, second], 0))
    const got = toFlat(packed)
    for (let i = 0; i < got.length; i++) expect(Math.abs((got[i] as number) - (alone[i] as number))).toBeLessThan(1e-14)
    // Plain causal attention over the packed row lets the second document read the first.
    const leaky = toFlat(attention(q, k, v, { causal: true }).output)
    expect(Math.max(...leaky.slice(12).map((x, i) => Math.abs(x - (alone[12 + i] as number))))).toBeGreaterThan(1e-3)
  })

  it('lets the positions of a span read each other, and only them: a later value changes an earlier output only inside a span', () => {
    const [q, k, v] = [normal(key(4), [5, 3]), normal(key(5), [5, 3]), normal(key(6), [5, 3])]
    const bumped = concat([sliceAxis(v, 0, 0, 2), normal(key(7), [1, 3]), sliceAxis(v, 0, 3, 5)], 0)
    const outputs = (mask: Value): [number[], number[]] => [
      toFlat(attention(q, k, v, { mask }).output),
      toFlat(attention(q, k, bumped, { mask }).output),
    ]
    const changed = (a: number[], b: number[], row: number): boolean =>
      Math.max(...a.slice(row * 3, row * 3 + 3).map((x, i) => Math.abs(x - (b[row * 3 + i] as number)))) > 1e-9
    const [causalA, causalB] = outputs(attentionMask(5))
    const [spanA, spanB] = outputs(attentionMask(5, { bidirectional: [[1, 3]] }))
    // Position 2's value is replaced. Under causal attention rows 0 and 1 cannot see it; with the span [1, 3) row 1 can.
    expect(changed(causalA, causalB, 1)).toBe(false)
    expect(changed(spanA, spanB, 1)).toBe(true)
    expect(changed(spanA, spanB, 0)).toBe(false)
    expect(changed(spanA, spanB, 2)).toBe(true)
    expect(changed(spanA, spanB, 4)).toBe(true)
  })

  it('refuses lengths, spans and document ids it cannot use', () => {
    expect(() => attentionMask(-1)).toThrow(/non-negative integer/)
    expect(() => attentionMask(4, { bidirectional: [[2, 2]] })).toThrow(/needs 0 <= start < end <= 4/)
    expect(() => attentionMask(4, { bidirectional: [[1, 5]] })).toThrow(/needs 0 <= start < end <= 4/)
    expect(() => attentionMask(4, { sameDocument: [0, 0, 1] })).toThrow(/needs 4 ids/)
  })
})
