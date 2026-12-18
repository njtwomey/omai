import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { type Tensor, toArray } from '../tensor/index.ts'
import { type SparseCodeAlgorithm, sparseCoder } from './sparse-coding.ts'

// The cases of the SparseCoder fixture, fitted through the estimator `sparseCoder` (fit holds the dictionary, transform codes).
describe('sparseCoder against scikit-learn SparseCoder', () => {
  for (const c of loadFixture('decomposition/dictionary_learning').cases.filter(
    (k) => k.fn === 'sparseCode' || k.fn === 'splitCoder',
  )) {
    it(c.name, () => {
      const x = decode(c.inputs[0]) as Tensor
      const dictionary = toArray(decode(c.inputs[1]) as Tensor) as number[][]
      const p = c.params as Record<string, unknown>
      const split = c.fn === 'splitCoder'
      const coder = sparseCoder({
        dictionary,
        transformAlgorithm: split ? 'omp' : (p['algorithm'] as SparseCodeAlgorithm),
        transformNonzeroCoefs: (p['nNonzeroCoefs'] as number | undefined) ?? null,
        transformAlpha: (p['alpha'] as number | undefined) ?? null,
        positiveCode: p['positive'] === true,
        splitSign: split,
        transformMaxIter: 10000,
      })
      expectMatches(coder.fit({ x }).transform(x), c.output, c.rtol, c.atol, c.name)
    })
  }
})
