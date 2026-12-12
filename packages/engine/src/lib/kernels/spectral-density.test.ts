import { describe, expect, it } from 'vitest'
import { cos, item, linspace, mul, sum, toFlat } from '../tensor/index.ts'
import {
  maternKernel,
  maternSpectralDensity,
  rbfKernel,
  rbfSpectralDensity,
  spectralMixtureDensity,
  spectralMixtureKernel,
} from './stationary.ts'

// The inverse Fourier transform of a density by the rectangle rule: the kernel at lag tau.
const s = linspace(-40, 40, 8001)
const lag = (density: ReturnType<typeof rbfSpectralDensity>, tau: number): number =>
  item(sum(mul(density, cos(mul(s, 2 * Math.PI * tau))))) * 0.01

describe('spectral densities', () => {
  it('transform back to their kernels', () => {
    const tau = 0.7
    expect(lag(rbfSpectralDensity(s, 0.5), tau)).toBeCloseTo(item(rbfKernel({ lengthScale: 0.5 }).k([0], [tau])), 8)
    for (const nu of [1.5, 2.5])
      expect(lag(maternSpectralDensity(s, { nu, lengthScale: 0.8 }), tau)).toBeCloseTo(
        item(maternKernel({ nu, lengthScale: 0.8 }).k([0], [tau])),
        4,
      )
    const options = { weights: [0.7, 0.3], means: [0.5, 2], scales: [0.2, 0.4] }
    const kernel = spectralMixtureKernel({ weights: options.weights, means: [[0.5], [2]], scales: [[0.2], [0.4]] })
    expect(lag(spectralMixtureDensity(s, options), tau)).toBeCloseTo(item(kernel.k([0], [tau])), 8)
    expect(toFlat(maternSpectralDensity([1], { nu: Infinity }))).toEqual(toFlat(rbfSpectralDensity([1])))
  })
})
