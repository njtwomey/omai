import { describe, expect, it } from 'vitest'
import { jacfwd } from '../autodiff/index.ts'
import { tensor, toFlat, type Value } from '../tensor/index.ts'
import {
  bifurcationDiagram,
  circleMap,
  cliffordMap,
  cobweb,
  deJongMap,
  henonMap,
  type IteratedMap,
  ikedaMap,
  logisticMap,
  lyapunovExponents,
  orbit,
  sineMap,
  standardMap,
  tentMap,
} from './maps.ts'

/** The same map without its kernel. */
const bare =
  (map: IteratedMap): IteratedMap =>
  (x: Value) =>
    map(x)

const cases: readonly (readonly [string, IteratedMap, number[]])[] = [
  ['logistic', logisticMap(3.9), [0.21]],
  ['tent', tentMap(1.9), [0.21]],
  ['sine', sineMap(0.95), [0.21]],
  ['circle', circleMap(0.3, 0.9), [0.21]],
  ['henon', henonMap(), [0.1, 0.2]],
  ['de Jong', deJongMap(), [0.1, 0.2]],
  ['Clifford', cliffordMap(), [0.1, 0.2]],
  ['Ikeda', ikedaMap(), [0.1, 0.2]],
  ['standard', standardMap(0.97), [0.5, 0.2]],
]

describe('map kernels', () => {
  for (const [name, map, x0] of cases) {
    it(`give the same orbit and exponents as the operations of the ${name} map`, () => {
      const options = { n: 40, transient: 7 }
      expect(toFlat(orbit(map, x0, options))).toEqual(toFlat(orbit(bare(map), x0, options)))
      expect(toFlat(orbit(map, x0, { n: 5 }))).toEqual(toFlat(orbit(bare(map), x0, { n: 5 })))
      const exact = lyapunovExponents(bare(map), x0, { n: 60, transient: 10 })
      lyapunovExponents(map, x0, { n: 60, transient: 10 }).forEach((v, i) => {
        expect(v).toBeCloseTo(exact[i] ?? Number.NaN, 9)
      })
    })
  }

  it('matches the Jacobian by forward-mode differentiation', () => {
    // One step from the start with no transient: the exponent of a planar map is read off J itself.
    for (const [, map, x0] of cases) {
      const d = x0.length
      const j = toFlat(jacfwd(map)(tensor(x0)) as never)
      const first = Math.hypot(...Array.from({ length: d }, (_, r) => j[r * d] ?? 0))
      expect(lyapunovExponents(map, x0, { n: 1, transient: 0, count: 1 })[0]).toBeCloseTo(Math.log(first), 12)
    }
  })

  it('stops a diverging orbit where the operations do', () => {
    const options = { n: 30, transient: 2 }
    expect(toFlat(orbit(henonMap(3, 0.3), [2, 2], options))).toEqual(
      toFlat(orbit(bare(henonMap(3, 0.3)), [2, 2], options)),
    )
  })

  it('serves cobwebs and bifurcation diagrams', () => {
    expect(cobweb(logisticMap(3.9), 0.2, 9)).toEqual(cobweb(bare(logisticMap(3.9)), 0.2, 9))
    const rs = [2.8, 3.2, 3.7]
    expect(bifurcationDiagram(logisticMap, rs, [0.3], { keep: 6 })).toEqual(
      bifurcationDiagram((r) => bare(logisticMap(r)), rs, [0.3], { keep: 6 }),
    )
  })
})
