import { describe, expect, it } from 'vitest'
import { discriminantAnalysis } from '../learn/index.ts'
import { key, normal } from '../random/index.ts'
import { add, arange, mod, mul, stack, sum, toArray, toFlat } from '../tensor/index.ts'
import { mixtureDiscriminant } from './discriminant.ts'

const N = 160
// Four clumps along a line whose classes alternate: no single plane separates them.
const clump = mod(arange(N), 4)
const y = mod(clump, 2)
const x = add(stack([mul(add(clump, -1.5), 3), mul(clump, 0)], 1), mul(normal(key(4), [N, 2]), 0.6))
const errors = (predicted: Parameters<typeof toFlat>[0]) => {
  const want = toFlat(y)
  return toFlat(predicted).filter((c, i) => c !== want[i]).length / N
}

describe('mixtureDiscriminant', () => {
  it('with one subclass per class is linear discriminant analysis', () => {
    const one = mixtureDiscriminant.with({ subclasses: 1, regCovar: 0 }).fit({ x, y })
    const lda = discriminantAnalysis().fit({ x, y })
    const a = toFlat(one.predictProba(x))
    const b = toFlat(lda.predictProba(x))
    for (const [i, v] of a.entries()) expect(v).toBeCloseTo(b[i] as number, 8)
  })

  it.each(['pooled', 'class', 'subclass'] as const)('%s bends the boundary that LDA cannot', (covariance) => {
    const f = mixtureDiscriminant.with({ subclasses: 2, covariance, nInit: 3 }).fit({ x, y }, { key: key(1) })
    expect(errors(f.predict(x))).toBeLessThan(0.05)
    expect(errors(discriminantAnalysis().fit({ x, y }).predict(x))).toBeGreaterThan(0.2)
  })

  it('never lowers the likelihood, and keeps each row in its own class', () => {
    const f = mixtureDiscriminant
      .with({ subclasses: 3, init: 'random', tol: 0, maxIter: 15 })
      .withObservables({ fit: { 'solver/logLikelihood': true, 'solver/responsibilities': true } })
      .fit({ x, y }, { key: key(2) })
    const ll = toFlat(f.observed['solver/logLikelihood'].values)
    expect(ll).toHaveLength(16)
    for (let i = 1; i < ll.length; i++) expect(ll[i] as number).toBeGreaterThanOrEqual((ll[i - 1] as number) - 1e-10)
    const last = toArray(f.observed['solver/responsibilities'].values.at(-1) as never) as number[][]
    const labels = toFlat(y)
    for (const [i, row] of last.entries()) {
      const own = row.slice((labels[i] as number) * 3, (labels[i] as number) * 3 + 3)
      expect(own.reduce((a, v) => a + v, 0)).toBeCloseTo(1, 10)
      expect(row.reduce((a, v) => a + v, 0)).toBeCloseTo(1, 10)
    }
  })

  it('reports the joint, the class scores and the subclass posteriors of a query', () => {
    const f = mixtureDiscriminant.with({ subclasses: 2 }).fit({ x, y }, { key: key(1) })
    const q = f.withObservables({ predict: 'all' }).query([
      [0, 0],
      [1, 1],
    ])
    expect(q.observed['query/logJoint']?.shape).toEqual([2, 4])
    expect(q.observed['query/score']?.shape).toEqual([2, 2])
    expect(toFlat(sum(q.observed['query/subclassProba'], 1))).toEqual([expect.closeTo(1, 10), expect.closeTo(1, 10)])
    const proba = toArray(f.subclassProba([[0, 0]])) as number[][]
    const classes = toArray(f.predictProba([[0, 0]])) as number[][]
    expect((proba[0]?.[0] ?? 0) + (proba[0]?.[1] ?? 0)).toBeCloseTo(classes[0]?.[0] as number, 10)
  })

  it('refuses a class with fewer rows than subclasses', () => {
    expect(() => mixtureDiscriminant.with({ subclasses: 3 }).fit({ x: [[0], [1], [2], [3]], y: [0, 0, 1, 1] })).toThrow(
      /rows for 3 subclasses/,
    )
  })
})
