import { describe, expect, it } from 'vitest'
import {
  abs,
  add,
  arange,
  item,
  matmul,
  max,
  mul,
  sin,
  stack,
  sub,
  tensor,
  toArray,
  toFlat,
  transpose,
} from '../tensor/index.ts'
import { observedRun, recorder, runAlgorithm } from '../trace/index.ts'
import { obliqueRotation, obliqueRotationAlgorithm, obliqueRotationChannels } from './oblique-rotation.ts'
import { factorAnalysis, latentCovariance } from './probabilistic.ts'

const loadings = [
  [0.8, 0.1],
  [0.7, 0.2],
  [0.6, 0.6],
  [0.2, 0.8],
  [0.1, 0.7],
  [0.5, -0.4],
]
const gap = (a: unknown, b: unknown): number => item(max(abs(sub(tensor(a as number[][]), tensor(b as number[][])))))

describe('obliqueRotation', () => {
  it.each(['promax', 'oblimin', 'geomin'] as const)('%s keeps the common part of the covariance', (method) => {
    const r = obliqueRotation(loadings, method)
    expect(r.converged).toBe(true)
    const a = tensor(loadings)
    const rebuilt = matmul(matmul(tensor(r.pattern), tensor(r.factorCorrelation)), transpose(tensor(r.pattern)))
    expect(gap(toArray(rebuilt), toArray(matmul(a, transpose(a))))).toBeLessThan(1e-10)
    expect(gap(toArray(matmul(a, tensor(r.rotation))), r.pattern)).toBeLessThan(1e-12)
    expect(r.factorCorrelation[0]?.[0]).toBeCloseTo(1, 10)
    expect(r.factorCorrelation[1]?.[1]).toBeCloseTo(1, 10)
  })

  it('records its steps and the criterion only falls', () => {
    const tape = recorder()
    const run = observedRun(
      obliqueRotationAlgorithm(loadings, 'geomin'),
      obliqueRotationChannels,
      { criterion: true, pattern: true },
      { maxSteps: 500, tracer: tape },
    )
    const values = toFlat(run.observed.criterion.values)
    expect(values.length).toBeGreaterThan(2)
    for (let i = 1; i < values.length; i++)
      expect(values[i] as number).toBeLessThanOrEqual((values[i - 1] as number) + 1e-12)
    expect(run.observed.pattern.values.at(-1)?.shape).toEqual([6, 2])
  })

  it('promax sweeps to varimax and takes one step to its target', () => {
    const run = runAlgorithm(obliqueRotationAlgorithm(loadings, 'promax'), { maxSteps: 100 })
    expect(run.status).toBe('completed')
    expect(run.state.target?.shape).toEqual([6, 2])
  })

  it('refuses one factor', () => {
    expect(() => obliqueRotation([[1], [0.5]])).toThrow(/two factors/)
  })
})

describe('factorAnalysis with an oblique rotation', () => {
  const t = arange(60)
  const f = sin(mul(t, 2.3))
  const g = add(mul(f, 0.6), sin(mul(t, 0.7)))
  const noise = (k: number) => mul(sin(mul(t, k)), 0.2)
  const x = stack(
    [add(f, noise(3.1)), add(mul(f, 0.8), noise(4.3)), add(g, noise(5.9)), add(mul(g, 0.9), noise(7.7))],
    1,
  )

  it('keeps the model and turns the scores by the rotation', () => {
    const plain = factorAnalysis.fit({ x })
    const turned = factorAnalysis.with({ rotation: 'oblimin' }).fit({ x })
    expect(turned.params.factorCorrelation).toBeDefined()
    expect(gap(latentCovariance(turned.params), latentCovariance(plain.params))).toBeLessThan(1e-9)
    expect(turned.score({ x })).toBeCloseTo(plain.score({ x }), 9)
    // The reconstruction E[z | x] W does not depend on the basis of the factors.
    const rebuild = (m: typeof plain) => toArray(matmul(m.transform(x), tensor(m.params.components)))
    expect(gap(rebuild(turned), rebuild(plain))).toBeLessThan(1e-9)
  })
})
