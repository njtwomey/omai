import { describe, expect, it } from 'vitest'
import { subspaceAngles } from '../numerics/linalg/index.ts'
import { key, normal } from '../random/index.ts'
import {
  abs,
  add,
  eye,
  item,
  matmul,
  max,
  mul,
  sub,
  swapaxes,
  type Tensor,
  tensor,
  toArray,
  toFlat,
} from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { ojaPca, ojaPcaAlgorithm } from './oja.ts'
import { pca } from './pca.ts'

// 600 rows with standard deviations 3, 2, 1, 1, 1, 1 along the axes and a mean away from the origin: the principal
// subspace is span(e1, e2) with variances about 9 and 4, and a method that forgets to centre finds the mean instead.
const x = add(mul(normal(key(3), [600, 6]), tensor([3, 2, 1, 1, 1, 1])), tensor([5, -3, 0, 0, 2, 1])) as Tensor
const exact = pca.with({ nComponents: 2 }).fit({ x })
const columns = (rows: Tensor | number[][]): Tensor => swapaxes(tensor(rows as number[][]), 0, 1) as Tensor
const angle = (components: Tensor): number =>
  Math.max(...toFlat(subspaceAngles(swapaxes(components, 0, 1), columns(exact.params.components))))
const stream = (options: Partial<Parameters<typeof ojaPcaAlgorithm>[1]> = {}, steps = 100000) =>
  runAlgorithm(ojaPcaAlgorithm(x, { nComponents: 2, ...options }), { maxSteps: steps, key: key(0) })

describe('ojaPcaAlgorithm', () => {
  it('with the whole data in every step is a power iteration and reaches the exact principal subspace', () => {
    const run = stream({ batchSize: 600, epochs: 300 })
    expect(run.steps).toBe(300)
    expect(run.status).toBe('completed')
    expect(angle(run.state.components)).toBeLessThan(1e-3)
  })

  it('on a stream of batches of 20 gets within a few hundredths of a radian, and closer with more passes', () => {
    const once = angle(stream({ batchSize: 20, epochs: 1 }).state.components)
    const many = angle(stream({ batchSize: 20, epochs: 20 }).state.components)
    expect(many).toBeLessThan(0.08)
    expect(many).toBeLessThan(once)
  })

  it('one row at a time with a decaying rate still finds the subspace', () => {
    expect(angle(stream({ batchSize: 1, epochs: 3, rate: 0.05, decay: 0.002 }).state.components)).toBeLessThan(0.1)
  })

  it('the subspace and Sanger rules span the same subspace', () => {
    const a = stream({ batchSize: 600, epochs: 300, rule: 'subspace' }).state.components
    const b = stream({ batchSize: 600, epochs: 300, rule: 'sanger' }).state.components
    expect(Math.max(...toFlat(subspaceAngles(swapaxes(a, 0, 1), swapaxes(b, 0, 1))))).toBeLessThan(1e-6)
  })

  it('keeps the axes orthonormal with qr, and nearly so on its own', () => {
    const gram = (c: Tensor): number => item(max(abs(sub(matmul(c, swapaxes(c, 0, 1)), eye(2))))) as number
    expect(gram(stream({ batchSize: 20, epochs: 3 }).state.components)).toBeLessThan(1e-12)
    expect(gram(stream({ batchSize: 20, epochs: 3, orthonormalise: 'none', rate: 0.1 }).state.components)).toBeLessThan(
      0.3,
    )
  })

  it('does not depend on the units of the data', () => {
    const scaled = runAlgorithm(ojaPcaAlgorithm(mul(x, 1000), { nComponents: 2, batchSize: 20, epochs: 2 }), {
      maxSteps: 1000,
      key: key(0),
    })
    const unit = stream({ batchSize: 20, epochs: 2 })
    expect(
      Math.max(
        ...toFlat(subspaceAngles(swapaxes(scaled.state.components, 0, 1), swapaxes(unit.state.components, 0, 1))),
      ),
    ).toBeLessThan(1e-8)
  })

  it('is reproducible under a key, and the first steps read the batches in order', () => {
    const a = stream({ batchSize: 20, epochs: 1 }, 5)
    const b = stream({ batchSize: 20, epochs: 1 }, 5)
    expect(toArray(a.state.components)).toEqual(toArray(b.state.components))
    expect(a.state.seen).toBe(100)
    const rows = toArray(x) as number[][]
    const first = rows.slice(0, 100)
    for (const [j, v] of (toArray(a.state.mean) as number[]).entries())
      expect(v).toBeCloseTo(first.reduce((acc, r) => acc + (r[j] as number), 0) / 100, 10)
  })

  it('refuses options that make no sense', () => {
    expect(() => ojaPcaAlgorithm(x, { nComponents: 7 })).toThrow(/nComponents/)
    expect(() => ojaPcaAlgorithm(x, { nComponents: 2, rate: 0 })).toThrow(/rate/)
    expect(() => ojaPcaAlgorithm(x, { nComponents: 2, batchSize: 0 })).toThrow(/batchSize/)
    expect(() => ojaPcaAlgorithm(x, { nComponents: 2, epochs: 0 })).toThrow(/epochs/)
  })
})

describe('ojaPca', () => {
  const fitted = ojaPca.with({ nComponents: 2, batchSize: 20, epochs: 20, rule: 'sanger' }).fit({ x }, { key: key(0) })

  it('rotates the learned subspace to the principal axes, ordered by variance, as PCA reports them', () => {
    const [v1, v2] = fitted.params.explainedVariance as [number, number]
    expect(v1).toBeGreaterThan(v2)
    expect(v1 / (exact.params.explainedVariance[0] as number)).toBeGreaterThan(0.98)
    expect(v2 / (exact.params.explainedVariance[1] as number)).toBeGreaterThan(0.95)
    for (const c of [0, 1]) {
      const cosine = (fitted.params.components[c] as number[]).reduce(
        (acc, v, j) => acc + v * ((exact.params.components[c] as number[])[j] as number),
        0,
      )
      expect(Math.abs(cosine)).toBeGreaterThan(0.99)
    }
    expect(fitted.params.mean[0]).toBeCloseTo(exact.params.mean[0] as number, 8)
    expect(fitted.params.explainedVarianceRatio[0] as number).toBeLessThan(1)
  })

  it('has the verbs of a PCA and a session that shows the subspace turning', () => {
    expect(fitted.transform(x).shape).toEqual([600, 2])
    expect(fitted.inverseTransform(fitted.transform(x)).shape).toEqual([600, 6])
    const session = ojaPca
      .with({ nComponents: 2, batchSize: 20, epochs: 2 })
      .session({ x }, { key: key(0), logs: 'all' })
    session.advance({ steps: 3 })
    const early = angle(tensor(session.fittedAt(3).params.components as number[][]))
    session.advance({ steps: 57 })
    expect(angle(tensor(session.fittedAt(60).params.components as number[][]))).toBeLessThan(early)
    const revived = ojaPca.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(revived.transform(x))).toEqual(toFlat(fitted.transform(x)))
  })
})

describe('the textbook rule', () => {
  const x = [
    [2, 1.6],
    [-1, -0.7],
    [0.5, 0.6],
    [-2, -1.9],
    [1.2, 0.8],
    [-0.7, -0.4],
  ]
  const textbook = { nComponents: 1, normalise: false, centre: false, orthonormalise: 'none', batchSize: 1 } as const

  it('takes w + rate y (x - y w) for each row from the given start', () => {
    const rate = 0.05
    let [a, b] = [1, 0]
    for (const [u = 0, v = 0] of x) {
      const y = a * u + b * v
      ;[a, b] = [a + rate * y * (u - y * a), b + rate * y * (v - y * b)]
    }
    const run = runAlgorithm(ojaPcaAlgorithm(x, { ...textbook, rate, start: [[1, 0]] }), { maxSteps: x.length })
    const w = toFlat(run.state.components)
    expect(w[0]).toBeCloseTo(a, 12)
    expect(w[1]).toBeCloseTo(b, 12)
    // One step per row inside a batch of all the rows is the same walk.
    const whole = ojaPcaAlgorithm(x, { ...textbook, rate, start: [[1, 0]], batchSize: x.length, update: 'row' })
    expect(toFlat(runAlgorithm(whole, { maxSteps: 1 }).state.components)).toEqual(w)
  })

  it('diverges when the step is too large, which the scaled step does not', () => {
    const big = ojaPcaAlgorithm(x, { ...textbook, rate: 2, start: [[1, 0]], epochs: 20 })
    expect(runAlgorithm(big, { maxSteps: 200 }).status).toBe('diverged')
    const scaled = ojaPcaAlgorithm(x, { nComponents: 1, rate: 2, batchSize: 1, epochs: 20 })
    expect(runAlgorithm(scaled, { maxSteps: 200, key: key(0) }).status).toBe('completed')
    expect(() => ojaPcaAlgorithm(x, { nComponents: 1, start: [[1, 0, 0]] })).toThrow(/start/)
  })
})
