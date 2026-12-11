import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { blocks } from '../nn/index.ts'
import { key, normal } from '../random/index.ts'
import { item, logsumexp, softmax, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { zLoss } from './large-output.ts'

describe('zLoss', () => {
  it('is the square of the log-partition: log(2)^2 for two equal logits, 0 when the partition is 1', () => {
    expect(item(zLoss([[0, 0]]))).toBeCloseTo(Math.log(2) ** 2, 14)
    expect(item(zLoss([[-Math.log(2), -Math.log(2)]]))).toBeCloseTo(0, 14)
  })

  it('shifting every logit by c moves the log-partition by c: (c + log V)^2', () => {
    for (const c of [-3, 0.5, 4]) expect(item(zLoss([[c, c, c, c]]))).toBeCloseTo((c + Math.log(4)) ** 2, 12)
  })

  it('is the coefficient times the mean over every leading position', () => {
    const logits = normal(key(2), [2, 3, 4])
    const lse = toFlat(logsumexp(logits, -1))
    const mean = Array.from(lse).reduce((acc, v) => acc + v * v, 0) / 6
    expect(item(zLoss(logits))).toBeCloseTo(mean, 12)
    expect(item(zLoss(logits, 1e-4))).toBeCloseTo(1e-4 * mean, 16)
  })

  it('has the gradient 2 coefficient lse softmax / N on the logits', () => {
    const logits = tensor([
      [0.3, -1, 2],
      [1, 1, -0.5],
    ])
    const g = toArray(grad((x: Value) => zLoss(x, 0.5))(logits)) as number[][]
    const lse = Array.from(toFlat(logsumexp(logits, -1)))
    const p = toArray(softmax(logits, -1)) as number[][]
    for (const [i, row] of g.entries())
      for (const [j, v] of row.entries())
        expect(v).toBeCloseTo((2 * 0.5 * (lse[i] as number) * ((p[i] as number[])[j] as number)) / 2, 12)
  })

  it('is the router z-loss of the mixture-of-experts layers on router logits', () => {
    const logits = normal(key(3), [5, 4])
    expect(item(zLoss(logits))).toBe(item(blocks.routerZLoss(logits)))
  })
})
