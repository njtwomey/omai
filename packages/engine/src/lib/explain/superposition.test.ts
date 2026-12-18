import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { tensor, toFlat } from '../tensor/index.ts'
import { decodeState, encodeState, runAlgorithm } from '../trace/index.ts'
import { featureDimensionality, superpositionAlgorithm, superpositionToy } from './superposition.ts'

const close = (a: ArrayLike<number>, b: readonly number[], tol: number): void => {
  expect(a.length).toBe(b.length)
  for (let i = 0; i < b.length; i++) expect(Math.abs((a[i] as number) - (b[i] as number))).toBeLessThan(tol)
}

describe('featureDimensionality', () => {
  it('is one for orthogonal features, shared for identical ones and zero for a missing one', () => {
    close(
      toFlat(
        featureDimensionality([
          [1, 0, 0],
          [0, 2, 0],
        ]),
      ),
      [1, 1, 0],
      1e-12,
    )
    close(
      toFlat(
        featureDimensionality([
          [1, 1, 0],
          [0, 0, 0],
        ]),
      ),
      [0.5, 0.5, 0],
      1e-12,
    )
    close(
      toFlat(
        featureDimensionality([
          [3, 3, 3],
          [0, 0, 0],
        ]),
      ),
      [1 / 3, 1 / 3, 1 / 3],
      1e-12,
    )
  })
  it('is 2/5 for the five directions of a pentagon in the plane', () => {
    const angles = [0, 1, 2, 3, 4].map((k) => (2 * Math.PI * k) / 5)
    const w = tensor([angles.map(Math.cos), angles.map(Math.sin)])
    close(toFlat(featureDimensionality(w)), [0.4, 0.4, 0.4, 0.4, 0.4], 1e-12)
    // Scaling the directions changes nothing.
    close(
      toFlat(featureDimensionality(tensor([angles.map((a) => 3 * Math.cos(a)), angles.map((a) => 3 * Math.sin(a))]))),
      [0.4, 0.4, 0.4, 0.4, 0.4],
      1e-12,
    )
  })
})

describe('superpositionAlgorithm', () => {
  const x = [[0], [0.5], [1], [0.25], [0.75]]
  it('lowers the loss and logs it, and its state serialises', () => {
    const alg = superpositionAlgorithm(x, { hidden: 1, steps: 200 })
    const first = runAlgorithm(alg, { maxSteps: 1, seed: 3 }).state
    const later = runAlgorithm(alg, { maxSteps: 200, seed: 3 }).state
    expect(later.loss).toBeLessThan(first.loss)
    expect(later.loss).toBeLessThan(0.01)
    const back = decodeState(alg, encodeState(alg, later) as never)
    expect(back?.step).toBe(200)
  })
  it('refuses no hidden dimension and a wrong importance length', () => {
    expect(() => superpositionAlgorithm(x, { hidden: 0 })).toThrow(/hidden/)
    expect(() => superpositionAlgorithm(x, { hidden: 1, importance: [1, 2] })).toThrow(/importance/)
  })
})

describe('superpositionToy', () => {
  it('keeps the most important features when they are dense (no superposition)', () => {
    const r = superpositionToy({ features: 4, hidden: 2, sparsity: 0, importance: 0.5, steps: 400, learningRate: 0.03 })
    const norms = toFlat(r.norms)
    const dim = toFlat(r.dimensionality)
    // Two features get a dimension each, the two least important are dropped.
    expect(norms[0]).toBeGreaterThan(0.8)
    expect(norms[1]).toBeGreaterThan(0.8)
    expect(norms[2]).toBeLessThan(0.3)
    expect(norms[3]).toBeLessThan(0.3)
    expect(dim[0]).toBeGreaterThan(0.9)
    expect(dim[1]).toBeGreaterThan(0.9)
    expect(r.loss).toBeLessThan(r.zeroLoss / 5)
  })
  it('packs five sparse features into two dimensions, 0.4 of a dimension each', () => {
    const r = superpositionToy({ features: 5, hidden: 2, sparsity: 0.95, steps: 400, learningRate: 0.03, key: key(1) })
    const norms = toFlat(r.norms)
    const dim = toFlat(r.dimensionality)
    for (let i = 0; i < 5; i++) {
      expect(norms[i]).toBeGreaterThan(0.7)
      expect(dim[i]).toBeGreaterThan(0.3)
      expect(dim[i]).toBeLessThan(0.55)
    }
    expect(r.weights.shape).toEqual([2, 5])
    expect(r.gram.shape).toEqual([5, 5])
    expect(r.restartLosses.length).toBe(3)
    expect(r.loss).toBe(Math.min(...r.restartLosses))
    // The dimensions in use add up to the hidden width.
    expect(dim.reduce((a, b) => a + b, 0)).toBeGreaterThan(1.6)
    expect(dim.reduce((a, b) => a + b, 0)).toBeLessThan(2.4)
  })
  it('is reproducible from its key', () => {
    const o = { features: 3, hidden: 2, steps: 30, restarts: 1, key: key(7) }
    expect(toFlat(superpositionToy(o).weights)).toEqual(toFlat(superpositionToy(o).weights))
    expect(() => superpositionToy({ features: 0, hidden: 1 })).toThrow(/features/)
  })
})
