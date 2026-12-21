import { describe, expect, it } from 'vitest'
import { loadFixture } from '../../../testing/golden.ts'
import { arange } from '../../tensor/index.ts'
import { wordAligner } from './word-aligner.ts'

// The fixture of text/word-alignment (nltk's IBMModel1 and IBMModel2): nltk's Model 2 runs Model 1 for twice its own
// iterations first, so the estimator's warm-up is twice its iterations.
describe('the word aligner against nltk', () => {
  for (const c of loadFixture('text/word_alignment').cases.filter((x) => x.fn !== 'aer')) {
    it(c.name, () => {
      const sentences = c.inputs[0] as [string[], string[]][]
      const source = sentences.map(([s]) => s)
      const target = sentences.map(([, t]) => t)
      const iterations = c.params['iterations'] as number
      const model = c.fn as 'ibm1' | 'ibm2'
      const fitted = wordAligner({ model, iterations, warmup: 2 * iterations }).fit({
        x: arange(sentences.length),
        source,
        target,
      })
      const want = c.output as {
        table: [string, string, number][]
        alignments: (number | null)[][]
        positions?: Record<string, number[][]>
      }
      const p = fitted.params
      expect(p.pairSource).toHaveLength(want.table.length)
      for (const [s, t, probability] of want.table) {
        const i = p.source.indexOf(s)
        const j = p.target.indexOf(t)
        const k = p.pairSource.findIndex((v, m) => v === i && p.pairTarget[m] === j)
        const got = p.translation[k] as number
        expect(Math.abs(got - probability), `t(${t} | ${s})`).toBeLessThanOrEqual(
          c.atol + c.rtol * Math.abs(probability),
        )
      }
      expect(fitted.predict({ source, target })).toEqual(want.alignments)
      for (const [lengths, rows] of Object.entries(want.positions ?? {}))
        for (const [j, row] of rows.entries())
          for (const [i, probability] of row.entries()) {
            const got = p.positions[lengths]?.[j]?.[i] as number
            expect(Math.abs(got - probability), `d(${i} | ${j}, ${lengths})`).toBeLessThanOrEqual(
              c.atol + c.rtol * Math.abs(probability),
            )
          }
    })
  }
})
