import { describe, expect, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { key, uniform } from '../random/index.ts'
import { log, neg, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import {
  expectedHypervolumeImprovement,
  expectedImprovementLogNormal,
  maxValueEntropySearch,
  maxValueSamples,
  multiPointExpectedImprovement,
} from './index.ts'

const fixture = loadFixture('tune/acquisitions')

const vector = (x: unknown): number[] => toFlat(decode(x) as Tensor)
const rows = (x: unknown): number[][] => toArray(decode(x) as Tensor) as number[][]

describe('acquisitions against scipy and pymoo', () => {
  for (const c of fixture.cases) {
    it(c.name, () => {
      switch (c.fn) {
        case 'mes': {
          const [m, s, minima] = c.inputs.map(vector)
          const got = maxValueEntropySearch(m as number[], s as number[], { samples: minima as number[] })
          expectMatches(got, c.output, c.rtol, c.atol, c.name)
          return
        }
        case 'gumbel': {
          const [m, s] = c.inputs.map(vector)
          const out = c.output as { location: number; scale: number }
          // The samples invert the Gumbel for minima fitted to the scipy quartiles at the same uniform draws.
          const k = key(3)
          const got = maxValueSamples(m as number[], s as number[], { count: 7, key: k })
          const u = toFlat(log(neg(log(uniform(k, [7])))))
          const want = u.map((v) => out.location + out.scale * v)
          for (const [i, w] of want.entries()) {
            const g = got[i] as number
            expect(Math.abs(g - w) <= c.atol + c.rtol * Math.abs(w), `${c.name}[${i}]: ${g} vs ${w}`).toBe(true)
          }
          return
        }
        case 'logNormalEi': {
          const [m, s] = c.inputs.map(vector)
          const got = expectedImprovementLogNormal(m as number[], s as number[], Number(c.params['best']))
          expectMatches(got, c.output, c.rtol, c.atol, c.name)
          return
        }
        case 'qeiDraws': {
          const [m, cov, z] = c.inputs.map((x) => decode(x) as Tensor)
          const got = multiPointExpectedImprovement(m as Tensor, cov as Tensor, Number(c.params['best']), {
            samples: z as Tensor,
          })
          const out = c.output as { value: number; se: number }
          expect(got.value).toBeCloseTo(out.value, 10)
          expect(got.se).toBeCloseTo(out.se, 10)
          return
        }
        case 'qeiExact': {
          const [m, cov] = c.inputs.map((x) => decode(x) as Tensor)
          const got = multiPointExpectedImprovement(m as Tensor, cov as Tensor, Number(c.params['best']), {
            samples: 20000,
            key: key(4),
          })
          // The Monte Carlo estimate covers the integral within four standard errors.
          expect(Math.abs(got.value - (c.output as number))).toBeLessThan(4 * got.se)
          return
        }
        case 'ehvi': {
          const [means, stds, front, reference] = c.inputs
          const got = expectedHypervolumeImprovement(
            decode(means) as Tensor,
            decode(stds) as Tensor,
            rows(front),
            vector(reference),
          )
          expectMatches(got, c.output, c.rtol, c.atol, c.name)
          return
        }
        default:
          throw new Error(`unknown case ${c.fn}`)
      }
    })
  }
})
