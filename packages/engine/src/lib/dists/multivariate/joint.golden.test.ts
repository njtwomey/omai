import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../../testing/golden.ts'
import { concat, reshape, type Tensor, toArray, type Value } from '../../tensor/index.ts'
import { multivariateHypergeometric, normalInverseGamma } from './joint.ts'
import { randomTable } from './random-matrices.ts'
import { matrixStudentT, multivariateStudentT } from './student-t.ts'

describe('dists/multivariate/joint against the oracle', () => {
  for (const c of loadFixture('dists/multivariate/joint').cases) {
    it(c.name, () => {
      const inputs = c.inputs.map((x) => decode(x) as Tensor)
      const [a, b, d, e, f] = inputs as [Tensor, Tensor, Tensor, Tensor, Tensor]
      const check = (got: Value): void => expectMatches(got, c.output, c.rtol, c.atol, c.name)
      switch (c.fn) {
        case 'tLogProb':
          return check(multivariateStudentT(a, b, { shape: d }).logProb(e))
        case 'tEntropy':
          return check(multivariateStudentT(a, b, { shape: d }).entropy())
        case 'matrixTLogProb': {
          const law = matrixStudentT(a, b, { row: d, column: e })
          const points = toArray(f) as number[][][]
          return check(concat(points.map((p) => reshape(law.logProb(p), [1]))))
        }
        case 'urnLogProb':
          return check(multivariateHypergeometric(a, b).logProb(d))
        case 'urnMean':
          return check(multivariateHypergeometric(a, b).mean())
        case 'urnVariance':
          return check(multivariateHypergeometric(a, b).variance())
        case 'nigLogProb':
          return check(normalInverseGamma(a, b, d, e).logProb(f))
        case 'nigMean':
          return check(normalInverseGamma(a, b, d, e).mean())
        case 'nigVariance':
          return check(normalInverseGamma(a, b, d, e).variance())
        case 'tableLogProb':
          return check(randomTable(a, b).logProb(d))
        case 'tableMean':
          return check(randomTable(a, b).mean())
        default:
          throw new Error(`no function ${c.fn}`)
      }
    })
  }
})
