import { describe, expect, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { type Tensor, tensor, toFlat } from '../tensor/index.ts'
import { dictionaryLearning } from './dictionary-learning.ts'
import type { SparseCodeAlgorithm } from './sparse-coding.ts'

// The batch cases of the dict_learning fixture, fitted through the estimator `dictionaryLearning`: the atoms, the codes of
// the last coding step and the objective after the last iteration.
describe('dictionaryLearning against scikit-learn dict_learning', () => {
  const kinds = ['batchDictionary', 'batchCode', 'batchObjective']
  for (const c of loadFixture('decomposition/dictionary_learning').cases.filter((k) => kinds.includes(k.fn))) {
    it(c.name, () => {
      const x = decode(c.inputs[0]) as Tensor
      const p = c.params as Record<string, unknown>
      const fit = dictionaryLearning
        .with({
          nComponents: 5,
          alpha: p['alpha'] as number,
          maxIter: p['maxIter'] as number,
          tol: 0,
          fitAlgorithm: p['fitAlgorithm'] as SparseCodeAlgorithm,
        })
        .fit({ x })
      if (c.fn === 'batchDictionary') expectMatches(tensor(fit.params.components), c.output, c.rtol, c.atol, c.name)
      else if (c.fn === 'batchCode') expectMatches(tensor(fit.params.codes), c.output, c.rtol, c.atol, c.name)
      else {
        const errors = toFlat(decode(c.output) as Tensor)
        const last = errors[errors.length - 1] ?? Number.NaN
        expect(Math.abs(fit.params.objective - last), c.name).toBeLessThanOrEqual(c.atol + c.rtol * Math.abs(last))
      }
    })
  }
})
