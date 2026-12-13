import { describe, expect, it } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { diffusionMap, spectralEmbedding } from './spectral.ts'

/** A spiral in the plane, its points in order along the curve: the turns are closer in the plane than the ends. */
const spiral = (n: number): number[][] => {
  const jitter = toFlat(uniform(key(1), [n], { low: -0.1, high: 0.1 }))
  return Array.from({ length: n }, (_, i) => {
    const t = 1.5 * Math.PI * (1 + (2 * i) / (n - 1))
    return [(t + (jitter[i] ?? 0)) * Math.cos(t), (t + (jitter[i] ?? 0)) * Math.sin(t)]
  })
}

/** The fraction of consecutive pairs the first coordinate keeps in one direction. */
const monotone = (embedding: readonly (readonly number[])[]): number => {
  const steps = embedding.slice(1).map((r, i) => Math.sign((r[0] ?? 0) - (embedding[i]?.[0] ?? 0)))
  return Math.abs(steps.reduce((a, b) => a + b, 0)) / steps.length
}

describe('spectral and diffusion options', () => {
  const x = spiral(120)

  it('unrolls a spiral with a neighbour-truncated kernel where a wide dense one cannot', () => {
    const near = diffusionMap({ nComponents: 1, nNeighbors: 6, epsilon: 4 }).fit({ x }).params
    const dense = diffusionMap({ nComponents: 1, epsilon: 200 }).fit({ x }).params
    expect(monotone(near.embedding)).toBe(1)
    expect(monotone(dense.embedding)).toBeLessThan(0.9)
  })

  it('returns the eigenvalues and psi behind a diffusion map', () => {
    const { params } = diffusionMap({ nComponents: 2, time: 3, nNeighbors: 8 }).fit({ x })
    params.embedding.forEach((row, i) => {
      row.forEach((v, c) => {
        expect(v).toBeCloseTo((params.eigenvalues?.[c] ?? 0) ** 3 * (params.psi?.[i]?.[c] ?? 0), 12)
      })
    })
  })

  it('weighs the neighbour edges by the heat kernel, tending to unit weights as t grows', () => {
    const heat = spectralEmbedding({ affinity: 'heat', heatWidth: 1, nNeighbors: 4 }).fit({ x }).params
    const flat = spectralEmbedding({ affinity: 'heat', heatWidth: 1e12, nNeighbors: 4 }).fit({ x }).params
    expect(heat.eigenvalues).toHaveLength(2)
    expect(flat.eigenvalues?.[0]).not.toBeCloseTo(heat.eigenvalues?.[0] ?? 0, 6)
    expect(monotone(heat.embedding)).toBe(1)
  })
})
