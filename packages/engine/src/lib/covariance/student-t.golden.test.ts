import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { type Tensor, tensor, toArray } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { multivariateStudentTAlgorithm, multivariateStudentTEstimator } from './student-t.ts'

describe('covariance/student-t against a direct maximisation of the likelihood', () => {
  for (const c of loadFixture('covariance/student_t').cases) {
    it(c.name, () => {
      const [x, fixed] = c.inputs.map((v) => decode(v) as Tensor) as [Tensor, Tensor | undefined]
      const options = fixed === undefined ? {} : { df: toArray(fixed) as number }
      const fit = runAlgorithm(multivariateStudentTAlgorithm(x, options), { maxSteps: 2000 })
      const want = c.output as Record<string, unknown>
      const pairs: readonly (readonly [string, number | number[] | number[][]])[] = [
        ['location', fit.state.location],
        ['scatter', fit.state.scatter],
        ['df', fit.state.df],
        ['logLikelihood', fit.state.logLikelihood],
      ]
      for (const [name, got] of pairs) expectMatches(tensor(got), want[name], c.rtol, c.atol, `${c.name}.${name}`)
    })
  }
})

describe('the multivariate t estimator against a direct maximisation of the likelihood', () => {
  for (const c of loadFixture('covariance/student_t').cases) {
    it(c.name, () => {
      const [x, fixed] = c.inputs.map((v) => decode(v) as Tensor) as [Tensor, Tensor | undefined]
      const hyper =
        fixed === undefined ? { maxIterations: 2000 } : { df: toArray(fixed) as number, maxIterations: 2000 }
      const { params } = multivariateStudentTEstimator(hyper).fit({ x })
      const want = c.output as Record<string, unknown>
      const pairs: readonly (readonly [string, number | number[] | number[][]])[] = [
        ['location', params.location],
        ['scatter', params.covariance],
        ['df', params.df],
        ['logLikelihood', params.logLikelihood],
      ]
      for (const [name, got] of pairs) expectMatches(tensor(got), want[name], c.rtol, c.atol, `${c.name}.${name}`)
    })
  }
})
