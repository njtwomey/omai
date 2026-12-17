// A fit that fails on its data says so, not the name of the inverse or eigendecomposition that noticed.

import { describe, expect, it } from 'vitest'
import { factorAnalysis, fastIca, probabilisticPca, sparsePca } from './index.ts'

const constant = Array.from({ length: 20 }, () => [1, 1, 1])
const huge = Array.from({ length: 20 }, (_, i) => [1e200 * (i + 1), -1e200 * (i % 3), 1e200 * ((i * 7) % 5)])

describe('a decomposition that cannot solve for its training data', () => {
  it.each([
    ['probabilisticPca, constant', probabilisticPca.with({ nComponents: 2 }), constant],
    ['probabilisticPca, too large', probabilisticPca.with({ nComponents: 2 }), huge],
    ['factorAnalysis, too large', factorAnalysis.with({ nComponents: 2 }), huge],
    ['sparsePca, too large', sparsePca.with({ nComponents: 2 }), huge],
    ['fastIca, constant', fastIca.with({ nComponents: 2 }), constant],
  ])('%s says so', (_name, estimator, x) => {
    expect(() => estimator.fit({ x })).toThrow(/the training data give no finite solution/)
  })
})
