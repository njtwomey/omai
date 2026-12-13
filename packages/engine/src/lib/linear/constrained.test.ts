import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { linearModel } from './model.ts'

const noise = toFlat(normal(key(1), [200]))
const x = Array.from({ length: 50 }, (_, i) => [noise[i] ?? 0, noise[50 + i] ?? 0, noise[100 + i] ?? 0])
const target = (beta: readonly number[]) =>
  x.map((r, i) => 1 + r.reduce((s, v, j) => s + v * (beta[j] ?? 0), 0) + 0.1 * (noise[150 + i] ?? 0))

const close = (a: readonly number[], b: readonly number[], digits = 8) => {
  a.forEach((v, j) => {
    expect(v).toBeCloseTo(b[j] ?? Number.NaN, digits)
  })
}

describe('linearModel with non-negative coefficients', () => {
  for (const alpha of [0, 0.3])
    it(`agrees with the unconstrained fit when that is non-negative (alpha ${alpha})`, () => {
      const data = { x, y: target([2, 1, 0.5]) }
      const free = linearModel({ alpha }).fit(data).params
      const positive = linearModel({ alpha, positive: true }).fit(data).params
      close(positive.coef, free.coef)
      expect(positive.intercept).toBeCloseTo(free.intercept, 8)
      expect(positive.objective).toBeCloseTo(free.objective, 8)
    })

  it('holds a coefficient at zero and refits the others without it', () => {
    const data = { x, y: target([2, -1, 0.5]) }
    const positive = linearModel({ positive: true }).fit(data).params
    expect(positive.coef[1]).toBe(0)
    const without = linearModel().fit({ x: x.map((r) => [r[0] ?? 0, r[2] ?? 0]), y: data.y }).params
    close([positive.coef[0] ?? 0, positive.coef[2] ?? 0], without.coef)
  })

  it('refuses other families', () => {
    expect(() => linearModel({ family: 'binomial', positive: true }).fit({ x, y: x.map((_, i) => i % 2) })).toThrow(
      /gaussian/,
    )
  })
})

describe('linearModel shrinking towards a centre', () => {
  const centre = [1, -1, 3]
  const y = target([2, 1, 0.5])

  it('is the zero-centred fit of the residual from the centre, plus the centre', () => {
    const towards = linearModel({ alpha: 0.5, centre }).fit({ x, y }).params
    const offset = x.map((r) => r.reduce((s, v, j) => s + v * (centre[j] ?? 0), 0))
    const residual = linearModel({ alpha: 0.5 }).fit({ x, y: y.map((v, i) => v - (offset[i] ?? 0)) }).params
    close(
      towards.coef,
      residual.coef.map((v, j) => v + (centre[j] ?? 0)),
    )
    expect(towards.intercept).toBeCloseTo(residual.intercept, 8)
  })

  it('tends to the centre as alpha grows, in a logistic model too', () => {
    close(linearModel({ alpha: 1e8, centre }).fit({ x, y }).params.coef, centre, 4)
    const labels = y.map((v) => (v > 1 ? 1 : 0))
    const model = linearModel({ family: 'binomial', alpha: 1e6, centre }).fit({ x, y: labels })
    close(model.params.coef, centre, 3)
    expect((toArray(model.predict(x.slice(0, 3))) as number[]).every((p) => p > 0 && p < 1)).toBe(true)
  })
})
