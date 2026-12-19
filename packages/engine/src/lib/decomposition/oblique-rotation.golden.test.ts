import { learnGolden, num } from '../../testing/learn.ts'
import { type Tensor, toArray } from '../tensor/index.ts'
import { type ObliqueMethod, type ObliqueOptions, obliqueRotation } from './oblique-rotation.ts'

/** A rotation leaves the order and signs of the factors free: the largest factor first, each column summing upwards. */
function canonical(method: ObliqueMethod, a: Tensor, options: ObliqueOptions) {
  const r = obliqueRotation(toArray(a) as number[][], method, { tol: 1e-9, maxIterations: 5000, ...options })
  const columns = r.pattern[0]?.map((_, j) => r.pattern.map((row) => row[j] as number)) ?? []
  const signs = columns.map((c) => (c.reduce((s, v) => s + v, 0) < 0 ? -1 : 1))
  const sizes = columns.map((c) => c.reduce((s, v) => s + v * v, 0))
  const order = sizes.map((_, j) => j).sort((i, j) => (sizes[j] as number) - (sizes[i] as number))
  const take = (m: number[][]): number[][] =>
    m.map((row) => order.map((j) => (signs[j] as number) * (row[j] as number)))
  return {
    pattern: take(r.pattern),
    structure: take(r.structure),
    factorCorrelation: order.map((i) =>
      order.map((j) => (signs[i] as number) * (signs[j] as number) * (r.factorCorrelation[i]?.[j] as number)),
    ),
  }
}

learnGolden('oblique rotations against statsmodels GPA and R promax', 'decomposition/oblique_rotation', {
  oblimin: (inputs, p) => canonical('oblimin', inputs[0] as Tensor, { gamma: num(p, 'gamma') }),
  geomin: (inputs, p) => canonical('geomin', inputs[0] as Tensor, { delta: num(p, 'delta') }),
  promax: (inputs, p) => canonical('promax', inputs[0] as Tensor, { power: num(p, 'power') }),
})
