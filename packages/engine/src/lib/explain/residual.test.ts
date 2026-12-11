import { describe, expect, it } from 'vitest'
import { blocks } from '../nn/index.ts'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { residualModel } from './residual.ts'

describe('residualModel follows every option of the language model', () => {
  const tokens = [[1, 4, 2, 7, 3]]
  const options: Record<string, Record<string, unknown>> = {
    rope: {},
    learned: { positions: 'learned', maxLength: 8 },
    sinusoidal: { positions: 'sinusoidal' },
    alibi: { positions: 'alibi' },
    none: { positions: 'none' },
    yarn: { ropeScaling: { kind: 'yarn', factor: 4, originalLength: 32 } },
    sink: { sink: 'learned' },
    window: { window: 2, softCap: 3 },
  }
  for (const [name, extra] of Object.entries(options)) {
    it(`rebuilds the logits with ${name}`, () => {
      // A nonzero learned sink and position table make those options visible to the pass.
      const lm = new blocks.TransformerLM(11, 8, 2, 2, { key: key(0), ...extra })
      const got = toFlat(residualModel(lm).run(tokens).logits)
      const want = toFlat(lm.forward(tokens).output)
      expect(got.length).toBe(want.length)
      for (let i = 0; i < got.length; i++)
        expect(Math.abs((got[i] as number) - (want[i] as number))).toBeLessThan(1e-10)
    })
  }
})
