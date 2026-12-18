import { describe, expect, it } from 'vitest'
import { loadFixture } from '../../testing/golden.ts'
import { alignmentErrorRate } from './text.ts'

describe('the alignment error rate against nltk', () => {
  for (const c of loadFixture('metrics/alignment_error').cases) {
    it(c.name, () => {
      const [predicted, sure, possible] = c.inputs as [number, number][][]
      const [against, withPossible] = c.output as [number, number]
      expect(alignmentErrorRate([predicted ?? []], [sure ?? []]).estimate.value).toBeCloseTo(against, 12)
      expect(alignmentErrorRate([predicted ?? []], [sure ?? []], [possible ?? []]).estimate.value).toBeCloseTo(
        withPossible,
        12,
      )
    })
  }
})
