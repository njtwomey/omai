import { describe, expect, it } from 'vitest'
import { loadFixture } from '../../testing/golden.ts'
import { key } from '../random/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import {
  alignmentLayout,
  alignWords,
  bestLinks,
  type TokenPairs,
  wordAlignmentAlgorithm,
  wordAlignmentModel,
} from './word-alignment.ts'

/** A number is close to nltk's within the case's tolerances. */
function close(actual: number, expected: number, rtol: number, atol: number, label: string): void {
  expect(Math.abs(actual - expected), `${label}: ${actual} against ${expected}`).toBeLessThanOrEqual(
    atol + rtol * Math.abs(expected),
  )
}

describe('IBM word alignment against nltk', () => {
  for (const c of loadFixture('text/word_alignment').cases.filter((x) => x.fn !== 'aer')) {
    it(c.name, () => {
      const sentences = c.inputs[0] as [string[], string[]][]
      const pairs: TokenPairs = { source: sentences.map(([s]) => s), target: sentences.map(([, t]) => t) }
      const options = { model: c.fn as 'ibm1' | 'ibm2', iterations: c.params['iterations'] as number }
      const steps = options.iterations * (c.fn === 'ibm2' ? 3 : 1)
      const { state } = runAlgorithm(wordAlignmentAlgorithm(pairs, options), { key: key(0), maxSteps: steps })
      const model = wordAlignmentModel(pairs, state, options)
      const want = c.output as {
        table: [string, string, number][]
        alignments: (number | null)[][]
        positions?: Record<string, number[][]>
      }
      expect(model.pairSource).toHaveLength(want.table.length)
      for (const [source, target, probability] of want.table) {
        const s = model.source.indexOf(source)
        const t = model.target.indexOf(target)
        const k = model.pairSource.findIndex((v, i) => v === s && model.pairTarget[i] === t)
        close(model.translation[k] as number, probability, c.rtol, c.atol, `t(${target} | ${source})`)
      }
      expect(alignWords(model, pairs).alignments).toEqual(want.alignments)
      const fromState = bestLinks(alignmentLayout(pairs), state.posterior)
      expect(fromState).toEqual(want.alignments.flat().map((i) => i ?? -1))
      for (const [lengths, rows] of Object.entries(want.positions ?? {}))
        for (const [j, row] of rows.entries())
          for (const [i, probability] of row.entries())
            close(
              model.positions[lengths]?.[j]?.[i] as number,
              probability,
              c.rtol,
              c.atol,
              `d(${i} | ${j}, ${lengths})`,
            )
    })
  }
})
