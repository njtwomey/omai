import { describe, expect, it } from 'vitest'
import { accuracyScore } from '../metrics/index.ts'
import { key, normal } from '../random/index.ts'
import { add, arange, equal, mod, mul, stack, toFlat, where, zeros } from '../tensor/index.ts'
import { entropyMinimisation, entropyMinimisationPath } from './semi-supervised.ts'

// Two clumps six units apart along the first feature, each spread out along the second.
const n = 200
const group = mod(arange(n), 2)
const x = add(
  mul(normal(key(2), [n, 2]), stack([add(zeros([n]), 0.6), add(zeros([n]), 2)], 1)),
  stack([mul(group, 6), mul(group, 0)], 1),
)
// Two labelled rows of each clump.
const partly = where(equal(mod(arange(n), 49), 0), group, -1)
const accuracy = (predicted: unknown): number => accuracyScore(toFlat(group), toFlat(predicted as never)).estimate.value

describe('entropy minimisation', () => {
  it('puts the boundary in the gap that the unlabelled rows show', () => {
    const supervised = entropyMinimisation({ lambda: 0 }).fit({ x, y: partly })
    const fitted = entropyMinimisation({ lambda: 1 }).fit({ x, y: partly })
    expect(accuracy(fitted.predict(x))).toBeGreaterThanOrEqual(accuracy(supervised.predict(x)))
    expect(accuracy(fitted.predict(x))).toBeGreaterThan(0.98)
    expect(fitted.params.entropy).toBeLessThan(supervised.params.entropy)
    expect(fitted.params.crossEntropy).toBeGreaterThanOrEqual(0)
  })

  it('records both terms and the weights at every step', () => {
    const fitted = entropyMinimisation()
      .withObservables({ fit: { 'solver/entropy': true, 'solver/crossEntropy': true, 'solver/weights': true } })
      .fit({ x, y: partly })
    const entropy = toFlat(fitted.observed['solver/entropy'].values)
    expect(entropy.length).toBeGreaterThan(3)
    expect(entropy.at(-1)).toBeLessThan(entropy[0] as number)
    expect(fitted.observed['solver/weights'].values.at(-1)?.shape).toEqual([3, 2])
  })

  it('walks a path of rising lambda, each fit starting from the last', () => {
    const path = entropyMinimisationPath({ x, y: partly }, { lambdas: [0, 0.1, 1, 4] })
    expect(path.map((s) => s.converged)).toEqual([true, true, true, true])
    const entropies = path.map((s) => s.entropy)
    for (const [i, h] of entropies.entries())
      if (i > 0) expect(h).toBeLessThanOrEqual((entropies[i - 1] as number) + 1e-6)
  })

  it('needs labelled rows of two classes', () => {
    expect(() => entropyMinimisation().fit({ x, y: where(equal(arange(n), 0), 0, Number.NaN) })).toThrow(/two classes/)
  })
})
