import { describe, expect, it } from 'vitest'
import { linspace, toArray, toFlat } from '../../tensor/index.ts'
import { runAlgorithm } from '../../trace/index.ts'
import { meshHeatAlgorithm, meshHeatRollout, messageWeights } from './mesh-heat.ts'

// A mesh with uneven edges on [0, 1] and the first two sine modes on it.
const irregular = [0, 0.05, 0.12, 0.3, 0.38, 0.5, 0.71, 0.78, 0.9, 1]
const refine = (x: readonly number[]): number[] => x.flatMap((v, i) => (i === 0 ? [v] : [(v + (x[i - 1] ?? 0)) / 2, v]))
const sine = (x: readonly number[]): number[] => x.map((v) => Math.sin(Math.PI * v))

describe('messageWeights', () => {
  it('are the second difference on the mesh: they annihilate a line and give 2 for a parabola', () => {
    const { left, right } = messageWeights(irregular, 'geometric')
    const l = toFlat(left)
    const r = toFlat(right)
    for (let i = 1; i < irregular.length - 1; i++) {
      const [xm, x, xp] = [irregular[i - 1] ?? 0, irregular[i] ?? 0, irregular[i + 1] ?? 0]
      expect((l[i] ?? 0) * (xm - x) + (r[i] ?? 0) * (xp - x)).toBeCloseTo(0, 10)
      expect((l[i] ?? 0) * (xm - x) ** 2 + (r[i] ?? 0) * (xp - x) ** 2).toBeCloseTo(2, 10)
    }
    expect([l[0], l[9], r[0], r[9]]).toEqual([0, 0, 0, 0])
  })

  it('reduce to 1 / h^2 on a uniform mesh, and are the same constant on every edge when uniform', () => {
    const x = toFlat(linspace(0, 1, 11))
    toFlat(messageWeights(x, 'geometric').left)
      .slice(1, 10)
      .forEach((v) => {
        expect(v).toBeCloseTo(100, 8)
      })
    const { left, right } = messageWeights(irregular, 'uniform')
    const mean = 1 / 9
    toFlat(left)
      .slice(1, 9)
      .forEach((v) => {
        expect(v).toBeCloseTo(1 / mean ** 2, 10)
      })
    expect(toFlat(right).slice(1, 9)).toEqual(toFlat(left).slice(1, 9))
  })

  it('refuse a mesh of two nodes, nodes that do not increase and an unknown rule', () => {
    expect(() => messageWeights([0, 1], 'geometric')).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => messageWeights([0, 0.5, 0.4, 1], 'geometric')).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => messageWeights(irregular, 'other' as never)).toThrow(expect.objectContaining({ code: 'value' }))
  })
})

describe('meshHeatRollout', () => {
  const [D, T] = [0.05, 0.4]
  const exact = (x: readonly number[]): number[] => sine(x).map((v) => v * Math.exp(-D * Math.PI ** 2 * T))
  const error = (x: readonly number[], weights: 'geometric' | 'uniform'): number => {
    const run = meshHeatRollout(x, sine(x), { diffusivity: D, time: T, frames: 2, weights })
    const final = toArray(run.states) as number[][]
    const truth = exact(x)
    return Math.max(...(final[1] ?? []).map((v, i) => Math.abs(v - (truth[i] ?? 0))))
  }

  it('converges to the solution of the equation as the mesh is refined with geometric weights, and does not with uniform ones', () => {
    const meshes = [irregular, refine(irregular), refine(refine(irregular))]
    const geometric = meshes.map((x) => error(x, 'geometric'))
    expect(geometric[1]).toBeLessThan((geometric[0] ?? 0) / 2)
    expect(geometric[2]).toBeLessThan((geometric[1] ?? 0) / 2)
    const uniform = meshes.map((x) => error(x, 'uniform'))
    expect(uniform[2]).toBeGreaterThan(5 * (geometric[2] ?? 0))
    expect(uniform[2]).toBeGreaterThan(0.05)
  })

  it('holds the ends at zero, never grows past the largest start value and divides the frames evenly', () => {
    const x = irregular
    const run = meshHeatRollout(x, [1, ...x.slice(1).map((v) => 1 + Math.sin(7 * v))], {
      diffusivity: 0.2,
      time: 0.5,
      frames: 6,
      weights: 'geometric',
    })
    const states = toArray(run.states) as number[][]
    expect(states).toHaveLength(6)
    expect(toFlat(run.times)).toEqual([0, 0.1, 0.2, 0.3, 0.4, 0.5].map((v) => expect.closeTo(v, 12)))
    const peaks = states.map((row) => Math.max(...row.map(Math.abs)))
    peaks.slice(1).forEach((p, i) => {
      expect(p).toBeLessThanOrEqual((peaks[i] ?? 0) + 1e-12)
    })
    for (const row of states) expect([row[0], row.at(-1)]).toEqual([0, 0])
    expect(run.steps % 5).toBe(0)
  })

  it('refuses frames below two, a non-positive diffusivity or time, and values that do not match the mesh', () => {
    const base = { diffusivity: 1, time: 1, frames: 3, weights: 'geometric' as const }
    expect(() => meshHeatRollout(irregular, sine(irregular), { ...base, frames: 1 })).toThrow(
      expect.objectContaining({ code: 'value' }),
    )
    expect(() => meshHeatRollout(irregular, sine(irregular), { ...base, diffusivity: 0 })).toThrow(
      expect.objectContaining({ code: 'value' }),
    )
    expect(() => meshHeatRollout(irregular, sine(irregular), { ...base, time: -1 })).toThrow(
      expect.objectContaining({ code: 'value' }),
    )
    expect(() => meshHeatRollout(irregular, [1, 2, 3], base)).toThrow(expect.objectContaining({ code: 'shape' }))
  })
})

describe('meshHeatAlgorithm', () => {
  it('takes the steps of the rollout from the first frame to the last, and logs the values, the time and the norm', () => {
    const options = { diffusivity: 0.05, time: 0.4 }
    const rollout = meshHeatRollout(irregular, sine(irregular), { ...options, frames: 2, weights: 'geometric' })
    const run = runAlgorithm(meshHeatAlgorithm(irregular, sine(irregular), options), { maxSteps: 10_000 })
    expect(run.status).toBe('completed')
    expect(run.state.step).toBe(rollout.steps)
    expect(run.state.time).toBeCloseTo(0.4, 12)
    const last = (toArray(rollout.states) as number[][])[1] ?? []
    toFlat(run.state.u).forEach((v, i) => {
      expect(v).toBeCloseTo(last[i] ?? Number.NaN, 12)
    })
  })

  it('blows up when the step is far beyond the stability limit, and ends diverged', () => {
    const heat = meshHeatAlgorithm(irregular, sine(irregular), { diffusivity: 0.05, time: 4000, dt: 4 })
    const run = runAlgorithm(heat, { maxSteps: 10_000 })
    expect(run.status).toBe('diverged')
  })

  it('refuses a mesh that does not increase and a step that is not positive', () => {
    expect(() => meshHeatAlgorithm([0, 2, 1], [0, 1, 0], { diffusivity: 1, time: 1 })).toThrow(
      expect.objectContaining({ code: 'value' }),
    )
    expect(() => meshHeatAlgorithm(irregular, sine(irregular), { diffusivity: 1, time: 1, dt: 0 })).toThrow(
      expect.objectContaining({ code: 'value' }),
    )
  })
})
