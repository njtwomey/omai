import { describe, expect, it } from 'vitest'
import { bleuScore, chrfScore, rougeL, rougeN } from '../metrics/index.ts'
import { recorder } from '../trace/index.ts'
import { sellers } from './approximate-search.ts'
import { editCounts, editOperations, longestCommonSubsequence } from './similarity.ts'

const tally = (ops: readonly { readonly op: string }[]) => ({
  hits: ops.filter((o) => o.op === 'hit').length,
  substitutions: ops.filter((o) => o.op === 'sub').length,
  deletions: ops.filter((o) => o.op === 'del').length,
  insertions: ops.filter((o) => o.op === 'ins').length,
})

describe('the one-call forms that read a table', () => {
  it.each([
    ['editCounts', (o: object) => editCounts('kitten', 'sitting', o)],
    ['editOperations', (o: object) => editOperations('kitten', 'sitting', o)],
    ['longestCommonSubsequence', (o: object) => longestCommonSubsequence('kitten', 'sitting', o)],
    ['sellers', (o: object) => sellers('survey', 'surgery', 2, o)],
  ])('%s leaves a tape when asked and answers the same', (_name, call) => {
    const rec = recorder()
    expect(call({ tracer: rec })).toEqual(call({}))
    expect(rec.events.map((e) => e.type).filter((t) => t === 'run' || t === 'end')).toEqual(['run', 'end'])
  })
})

describe('editOperations', () => {
  const pairs: readonly (readonly [string, string])[] = [
    ['kitten', 'sitting'],
    ['', 'abc'],
    ['abc', ''],
    ['abcabc', 'abc'],
    ['the quick brown fox', 'quick the brown dog fox'],
    ['aaaa', 'aa'],
    ['same', 'same'],
  ]

  it('tallies to editCounts and rebuilds both sequences', () => {
    for (const [a, b] of pairs) {
      const ops = editOperations(a, b)
      expect(tally(ops)).toEqual(editCounts(a, b))
      expect(ops.flatMap((o) => (o.ref === undefined ? [] : [o.ref])).join('')).toBe(a)
      expect(ops.flatMap((o) => (o.hyp === undefined ? [] : [o.hyp])).join('')).toBe(b)
      for (const o of ops) if (o.op === 'hit') expect(o.ref).toBe(o.hyp)
      for (const o of ops) if (o.op === 'sub') expect(o.ref).not.toBe(o.hyp)
    }
  })
})

describe('per-order detail of the text metrics', () => {
  const ref = 'the cat sat on the mat'
  const hyp = 'the cat is on a mat today'

  it('gives BLEU the matches and counts behind each precision', () => {
    const b = bleuScore([ref], [hyp], { smooth: 'none' }).breakdown ?? {}
    for (let n = 1; n <= 4; n++)
      expect(b[`precision${n}`]).toBeCloseTo((100 * (b[`matched${n}`] ?? 0)) / (b[`total${n}`] ?? 1), 12)
    expect([b['matched1'], b['total1']]).toEqual([4, 7])
  })

  it('gives chrF the precision and recall of each order', () => {
    const b = chrfScore(['abcd'], ['abce'], { charOrder: 2, wordOrder: 1 }).breakdown ?? {}
    expect(b).toEqual({
      charPrecision1: 0.75,
      charRecall1: 0.75,
      charPrecision2: 2 / 3,
      charRecall2: 2 / 3,
      wordPrecision1: 0,
      wordRecall1: 0,
    })
  })

  it('gives ROUGE its matches and longest common subsequence', () => {
    const n = rougeN([ref], [hyp]).breakdown ?? {}
    expect([n['matches'], n['hypothesisTotal'], n['referenceTotal']]).toEqual([4, 7, 6])
    expect(rougeL([ref], [hyp]).breakdown?.['lcs']).toBe(4)
  })
})
