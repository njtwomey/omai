// The tensor sweep of the variational files: functions that took plain number arrays take tensors, results that were typed arrays are
// tensors, and the numbers are those of the loops they replaced (checked against the loops, written out here as the reference).
import { describe, expect, it } from 'vitest'
import { normal } from '../../dists/index.ts'
import { key } from '../../random/index.ts'
import { linspace, tensor, toFlat } from '../../tensor/index.ts'
import { potentialEnergy } from '../density.ts'
import { observe, sample } from '../primitives.ts'
import { laplaceFit } from './engines/laplace.ts'
import { naturalStepDiagonal, naturalStepFullRank } from './engines/svi-natural.ts'
import { renyiBound, traceElbo } from './estimators/elbo.ts'
import { gradientMoments } from './estimators/elbo-diagnostics.ts'
import { autoNormal } from './guides/guides.ts'
import { structuredInitialParams } from './guides/guides-structured.ts'

/** The diagonal natural step as it was written before: one loop over the coordinates, accumulating the length. */
function diagonalReference(
  loc: readonly number[],
  scale: readonly number[],
  gradLoc: readonly number[],
  gradScale: readonly number[],
  rate: number,
  floor: number,
): { loc: number[]; scale: number[]; norm: number } {
  const newLoc: number[] = []
  const newScale: number[] = []
  let norm2 = 0
  for (let i = 0; i < loc.length; i++) {
    const mu = loc[i] as number
    const sigma = scale[i] as number
    const P = 1 / (sigma * sigma)
    const g2 = (gradScale[i] as number) / (2 * sigma)
    const g1 = (gradLoc[i] as number) - 2 * mu * g2
    norm2 += g1 * g1 + g2 * g2
    const rho = g2 > 0 ? Math.min(rate, ((1 - floor) * P) / (2 * g2)) : rate
    const P2 = P - 2 * rho * g2
    newLoc.push((mu * P + rho * g1) / P2)
    newScale.push(1 / Math.sqrt(P2))
  }
  return { loc: newLoc, scale: newScale, norm: Math.sqrt(norm2) }
}

describe('naturalStepDiagonal', () => {
  const loc = [0.3, -1.2, 2.5, 0.0, 0.7, -0.4]
  const scale = [0.8, 1.5, 0.3, 2.2, 0.9, 0.5]
  const gradLoc = [-1.1, 0.4, 3.0, -0.2, 0.9, 1.7]
  // Positive and negative gradients in the scale: the rate is cut where the precision would fall below its floor.
  const gradScale = [0.9, -0.4, 2.2, -1.7, 4.0, 0.01]

  it('takes tensors or arrays and gives the numbers of the loop, bit for bit, as tensors', () => {
    for (const rate of [1, 0.3]) {
      const want = diagonalReference(loc, scale, gradLoc, gradScale, rate, 0.05)
      const got = naturalStepDiagonal(tensor(loc), tensor(scale), tensor(gradLoc), tensor(gradScale), rate)
      expect(toFlat(got.loc)).toEqual(want.loc)
      expect(toFlat(got.scale)).toEqual(want.scale)
      expect(got.naturalGradNorm).toBe(want.norm)
      const fromArrays = naturalStepDiagonal(loc, scale, gradLoc, gradScale, rate)
      expect(toFlat(fromArrays.loc)).toEqual(want.loc)
    }
  })

  it('returns the step of a full-rank guide as tensors of the mean and the covariance', () => {
    const r = naturalStepFullRank(
      tensor([0, 0]),
      tensor([
        [1, 0],
        [0, 1],
      ]),
      tensor([0.4, -0.2]),
      tensor([
        [-0.3, 0.05],
        [0.05, -0.1],
      ]),
      0.5,
    )
    expect(r.loc.shape).toEqual([2])
    expect(r.scale.shape).toEqual([2, 2])
    expect(Number.isFinite(r.naturalGradNorm)).toBe(true)
  })
})

describe('the estimators and their diagnostics', () => {
  it('give the moments of a gradient as tensors the size of each parameter', () => {
    const model = () => {
      const m = sample('m', normal(0, 1))
      observe('y', normal(m, 1), 1)
    }
    const r = gradientMoments({
      estimator: traceElbo(),
      model,
      guide: autoNormal(model),
      data: undefined,
      params: { m_auto_loc: 0, m_auto_scale: 1 },
      key: key(0),
      repeats: 8,
    })
    expect(r.mean['m_auto_loc']?.shape).toEqual([1])
    expect(r.variance['m_auto_scale']?.shape).toEqual([1])
    expect(toFlat(r.variance['m_auto_loc'] as never)[0]).toBeGreaterThan(0)
  })

  it('renyiBound takes the log weights as an array or a tensor, with the same number', () => {
    const w = [-1.2, -0.4, -2.5, 0.1]
    expect(renyiBound(tensor(w), 0.5)).toBe(renyiBound(w, 0.5))
    expect(renyiBound(w, 0)).toBeCloseTo(Math.log(w.reduce((a, x) => a + Math.exp(x), 0) / 4), 12)
  })
})

describe('the fits and the initial parameters', () => {
  const model = () => {
    const a = sample('a', normal(0, 1))
    const b = sample('b', normal(a, 1))
    observe('y', normal(b, 0.5), 0.7)
  }

  it('structuredInitialParams takes the mean as a tensor or an array', () => {
    const covariance = tensor([
      [1, 0.4],
      [0.4, 1.5],
    ])
    const fromArray = structuredInitialParams(model, undefined, { mean: [0.1, 0.2], covariance })
    const fromTensor = structuredInitialParams(model, undefined, { mean: tensor([0.1, 0.2]), covariance })
    for (const k of Object.keys(fromArray))
      expect(toFlat(fromTensor[k] as never)).toEqual(toFlat(fromArray[k] as never))
    // The dependency of b on a is learned: the regression coefficient of the covariance, 0.4 / 1.
    expect(toFlat(fromTensor['auto_dep'] as never)).toEqual([0, 0, 0.4, 0])
  })

  it('laplaceFit takes the start as a tensor or an array, and the mode is the same', () => {
    const um = potentialEnergy(model, undefined)
    const fromArray = laplaceFit(um, [0.3, -0.2])
    const fromTensor = laplaceFit(um, linspace(0.3, -0.2, 2))
    expect(toFlat(fromTensor.mode)).toEqual(toFlat(fromArray.mode))
    expect(toFlat(fromTensor.covariance)).toEqual(toFlat(fromArray.covariance))
  })
})
