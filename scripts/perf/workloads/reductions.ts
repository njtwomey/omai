/**
 * The reduction workloads: sums, means and variances along a contiguous axis (which add in numpy's blocked pairwise order in the
 * newer tree, so their last bits differ) and a sum down the columns of a matrix (which stays in order, a control whose result is the
 * same in both trees).
 */
import type { Workload } from './types.ts'
import { repeat } from './util.ts'

const g = 'reductions'

const pairwise = 'blocked pairwise summation along a contiguous axis (last bits)'

export const reductionWorkloads: readonly Workload[] = [
  {
    id: 'reductions/sum-1e6',
    group: g,
    title: 'sum of a vector of 1e6, x 5',
    setup: async (use) => {
      const { sum } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [1000000])
      return () => repeat(5, () => sum(x))
    },
    changes: pairwise,
  },
  {
    id: 'reductions/mean-1e6',
    group: g,
    title: 'mean of a vector of 1e6, x 5',
    setup: async (use) => {
      const { mean } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [1000000])
      return () => repeat(5, () => mean(x))
    },
    changes: pairwise,
  },
  {
    id: 'reductions/variance-1e6',
    group: g,
    title: 'variance of a vector of 1e6, x 5',
    setup: async (use) => {
      const { variance } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [1000000])
      return () => repeat(5, () => variance(x))
    },
    changes: pairwise,
  },
  {
    id: 'reductions/sum-rows-1000x1000',
    group: g,
    title: 'sum over the rows (the contiguous axis) of a 1000 x 1000 matrix, x 5',
    setup: async (use) => {
      const { sum } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [1000, 1000])
      return () => repeat(5, () => sum(x, 1))
    },
    changes: pairwise,
  },
  {
    id: 'reductions/sum-columns-1000x1000',
    group: g,
    title: 'sum down the columns (axis 0, which stays in order) of a 1000 x 1000 matrix, x 5',
    setup: async (use) => {
      const { sum } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [1000, 1000])
      return () => repeat(5, () => sum(x, 0))
    },
  },
]
