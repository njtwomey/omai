import { describe, expect, it } from 'vitest'
import { pca } from '../decomposition/index.ts'
import { cholesky, choSolve } from '../numerics/linalg/index.ts'
import { key, normal } from '../random/index.ts'
import { add, asTensor, matmul, mul, sub, sum, swapaxes, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { hotellingLimit, jacksonMudholkarLimit, pcaDetector } from './index.ts'

const d = 6
const variances = [9, 4, 1, 0.5, 0.3, 0.2]
const gaussian = (seed: number, rows: number): Tensor =>
  mul(normal(key(seed), [rows, d]), asTensor(variances.map(Math.sqrt))) as Tensor
const train = gaussian(1, 800)
const fresh = gaussian(2, 20000)
const maxAbs = (a: ArrayLike<number>): number => Array.from(a).reduce((m, v) => Math.max(m, Math.abs(v)), 0)

describe('pcaDetector statistics', () => {
  const detector = pcaDetector({ nComponents: 2, statistic: 'q' }).fit({ x: train })
  const reference = pca.with({ nComponents: 2 }).fit({ x: train })
  const whitened = pca.with({ nComponents: 2, whiten: true }).fit({ x: train })

  it('has Q equal to the squared norm of the pca reconstruction residual, and its terms the squared residuals', () => {
    const rebuilt = reference.inverseTransform(reference.transform(fresh))
    const expected = sum(mul(sub(fresh, rebuilt), sub(fresh, rebuilt)), 1)
    const { q } = detector.statistics(fresh)
    expect(maxAbs(toFlat(sub(q, expected)))).toBeLessThan(1e-10)
    expect(maxAbs(toFlat(sub(sum(detector.contributions(fresh), 1), q)))).toBeLessThan(1e-10)
    expect(maxAbs(toFlat(sub(detector.reconstruct(fresh), rebuilt)))).toBeLessThan(1e-10)
  })

  it('has T-squared equal to the squared norm of the whitened scores', () => {
    const scores = whitened.transform(fresh)
    const expected = sum(mul(scores, scores), 1)
    expect(maxAbs(toFlat(sub(detector.statistics(fresh).t2, expected)))).toBeLessThan(1e-9)
  })

  it('has T-squared equal to the Mahalanobis distance when every component is kept', () => {
    const all = pcaDetector({ nComponents: d, statistic: 't2' }).fit({ x: train })
    const centred = sub(train, asTensor(all.params.mean))
    const covariance = mul(matmul(swapaxes(centred, 0, 1), centred), 1 / (800 - 1))
    const solved = choSolve(cholesky(covariance), swapaxes(sub(fresh, asTensor(all.params.mean)), 0, 1))
    const mahalanobis = sum(mul(swapaxes(sub(fresh, asTensor(all.params.mean)), 0, 1), solved), 0)
    expect(maxAbs(toFlat(sub(all.statistics(fresh).t2, mahalanobis)))).toBeLessThan(1e-8)
    expect(maxAbs(toFlat(all.statistics(fresh).q))).toBeLessThan(1e-9)
  })

  it('keeps the components that explain a variance fraction', () => {
    // The eigenvalues are 9, 4, 1, 0.5, 0.3, 0.2 (sum 15): two components explain 87 percent, three 93, four 97.
    expect(pcaDetector({ nComponents: 0.8 }).fit({ x: train }).params.components).toHaveLength(2)
    expect(pcaDetector({ nComponents: 0.95 }).fit({ x: train }).params.components).toHaveLength(4)
  })
})

describe('control limits', () => {
  it('has Jackson and Mudholkar limit 3.75 for one discarded direction (chi-square 3.84) and refuses a bad confidence', () => {
    expect(jacksonMudholkarLimit([1], 0.95)).toBeCloseTo(3.7468, 3)
    expect(jacksonMudholkarLimit([])).toBe(0)
    expect(() => jacksonMudholkarLimit([1], 1)).toThrow(/confidence/)
  })

  it('has the Hotelling limit k (n^2 - 1) / (n (n - k)) F(k, n - k) and refuses k outside [1, n)', () => {
    expect(hotellingLimit(2, 100, 0.95)).toBeCloseTo(6.3039, 3)
    expect(() => hotellingLimit(0, 100)).toThrow(/components/)
    expect(() => hotellingLimit(100, 100)).toThrow(/components/)
  })

  it('flags about one percent of fresh Gaussian rows at the 99 percent limits, and about two percent for either signal', () => {
    const fractions = (['q', 't2', 'both'] as const).map((statistic) => {
      const f = pcaDetector({ nComponents: 2, statistic, threshold: 'control-limit', confidence: 0.99 }).fit({
        x: train,
      })
      const scores = toFlat(f.scoreSamples(fresh))
      return Array.from(scores).filter((v) => v > f.params.threshold).length / scores.length
    })
    expect(fractions[0]).toBeGreaterThan(0.005)
    expect(fractions[0]).toBeLessThan(0.016)
    expect(fractions[1]).toBeGreaterThan(0.005)
    expect(fractions[1]).toBeLessThan(0.016)
    expect(fractions[2]).toBeGreaterThan(0.012)
    expect(fractions[2]).toBeLessThan(0.03)
  })
})

describe('pcaDetector as a detector', () => {
  // Rows on a plane of R^3 with a little noise, and two planted anomalies: one off the plane, one far along it.
  const axes = asTensor([
    [1, 0, 0.5],
    [0, 1, -0.5],
  ])
  const x = add(matmul(normal(key(5), [300, 2]), axes), mul(normal(key(105), [300, 3]), 0.05)) as Tensor
  const offPlane = [[0.2, 0.1, 3]]
  const alongPlane = [[9, 9, 0]]

  it('has Q flag the row off the plane and not the one far along it, T-squared the reverse, and both flag both', () => {
    const verdict = (statistic: 'q' | 't2' | 'both'): number[][] => {
      const f = pcaDetector({ nComponents: 2, statistic, threshold: 'control-limit' }).fit({ x })
      return [toFlat(f.predict(offPlane)), toFlat(f.predict(alongPlane))].map((v) => Array.from(v))
    }
    expect(verdict('q')).toEqual([[-1], [1]])
    expect(verdict('t2')).toEqual([[1], [-1]])
    expect(verdict('both')).toEqual([[-1], [-1]])
  })

  it('flags the contamination fraction of the training rows, and says which feature broke the pattern', () => {
    const f = pcaDetector({ nComponents: 2, contamination: 0.1 }).fit({ x })
    const flagged = Array.from(toFlat(f.predict(x))).filter((v) => v === -1).length
    expect(flagged).toBeGreaterThanOrEqual(30)
    expect(flagged).toBeLessThanOrEqual(31)
    const terms = toArray(f.contributions(offPlane)) as number[][]
    const row = terms[0] as number[]
    expect(row.indexOf(Math.max(...row))).toBe(2)
  })

  it('revives from its JSON parameters and gives the same scores', () => {
    const f = pcaDetector({ nComponents: 2 }).fit({ x })
    const revived = pcaDetector({ nComponents: 2 }).revive(JSON.parse(JSON.stringify(f.params)))
    expect(toFlat(revived.scoreSamples(x))).toEqual(toFlat(f.scoreSamples(x)))
  })

  it('refuses a statistic that does not exist, a contamination out of range and components beyond the data', () => {
    expect(() => pcaDetector({ statistic: 'spe' as never })).toThrow(/statistic/)
    expect(() => pcaDetector({ contamination: 1.5 })).toThrow(/contamination/)
    expect(() => pcaDetector({ nComponents: 9 }).fit({ x })).toThrow(/nComponents/)
    expect(() => pcaDetector({ nComponents: 3, threshold: 'control-limit' }).fit({ x })).toThrow(/nothing is discarded/)
  })
})

describe('the signs of the axes', () => {
  it('are those of pca: the largest loading of each axis is positive', () => {
    const detector = pcaDetector({ nComponents: 3 }).fit({ x: train }).params.components
    const exact = pca.with({ nComponents: 3 }).fit({ x: train }).params.components
    detector.forEach((axis, c) => {
      axis.forEach((v, j) => {
        expect(v).toBeCloseTo(exact[c]?.[j] ?? Number.NaN, 8)
      })
    })
  })
})
