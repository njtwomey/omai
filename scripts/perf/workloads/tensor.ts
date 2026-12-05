/** The tensor workloads: products, elementwise operations, reductions, transposes, sorting and selection, and the cost of reading and building tensors. */
import type { Workload } from './types.ts'
import { repeat } from './util.ts'

const g = 'tensor'

export const tensorWorkloads: readonly Workload[] = [
  {
    id: 'tensor/matmul-64',
    group: g,
    title: 'matmul of two 64 x 64 matrices, x 100',
    setup: async (use) => {
      const { matmul } = await use('tensor')
      const { key, normal } = await use('random')
      const a = normal(key(1), [64, 64])
      const b = normal(key(2), [64, 64])
      return () => repeat(100, () => matmul(a, b))
    },
  },
  {
    id: 'tensor/matmul-256',
    group: g,
    title: 'matmul of two 256 x 256 matrices',
    setup: async (use) => {
      const { matmul } = await use('tensor')
      const { key, normal } = await use('random')
      const a = normal(key(1), [256, 256])
      const b = normal(key(2), [256, 256])
      return () => matmul(a, b)
    },
  },
  {
    id: 'tensor/matmul-batched-3x3',
    group: g,
    title: 'matmul of 1,000 batched 3 x 3 matrices with 3 x 1 vectors, x 20 (the small-batch path)',
    setup: async (use) => {
      const { matmul } = await use('tensor')
      const { key, normal } = await use('random')
      const a = normal(key(1), [1000, 3, 3])
      const b = normal(key(2), [1000, 3, 1])
      return () => repeat(20, () => matmul(a, b))
    },
  },
  {
    id: 'tensor/add-1e5',
    group: g,
    title: 'add of two vectors of 1e5, x 50',
    setup: async (use) => {
      const { add } = await use('tensor')
      const { key, normal } = await use('random')
      const a = normal(key(1), [100000])
      const b = normal(key(2), [100000])
      return () => repeat(50, () => add(a, b))
    },
  },
  {
    id: 'tensor/greater-1e5',
    group: g,
    title: 'comparison greater of two vectors of 1e5, x 50',
    setup: async (use) => {
      const { greater } = await use('tensor')
      const { key, normal } = await use('random')
      const a = normal(key(1), [100000])
      const b = normal(key(2), [100000])
      return () => repeat(50, () => greater(a, b))
    },
  },
  {
    id: 'tensor/sum-axes-0-2',
    group: g,
    title: 'sum over axes [0, 2] of a 50 x 50 x 50 tensor, x 100',
    setup: async (use) => {
      const { sum } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [50, 50, 50])
      return () => repeat(100, () => sum(x, [0, 2]))
    },
  },
  {
    id: 'tensor/transpose-500',
    group: g,
    title: 'transpose of a 500 x 500 matrix, x 20',
    setup: async (use) => {
      const { transpose } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [500, 500])
      return () => repeat(20, () => transpose(x))
    },
  },
  {
    id: 'tensor/transpose-2048',
    group: g,
    title: 'transpose of a 2048 x 2048 matrix',
    setup: async (use) => {
      const { transpose } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [2048, 2048])
      return () => transpose(x)
    },
  },
  {
    id: 'tensor/argsort-1e5',
    group: g,
    title: 'argsort of a vector of 1e5',
    setup: async (use) => {
      const { argsort } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [100000])
      return () => argsort(x)
    },
  },
  {
    id: 'tensor/topk-1e5',
    group: g,
    title: 'topk (k = 10) of a vector of 1e5, x 5',
    setup: async (use) => {
      const { topk } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [100000])
      return () => repeat(5, () => topk(x, 10))
    },
  },
  {
    id: 'tensor/cumsum-1e5',
    group: g,
    title: 'cumsum of a vector of 1e5, x 20',
    setup: async (use) => {
      const { cumsum } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [100000])
      return () => repeat(20, () => cumsum(x, 0))
    },
  },
  {
    id: 'tensor/softplus-1e5',
    group: g,
    title: 'softplus of a vector of 1e5, x 10',
    setup: async (use) => {
      const { softplus } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [100000], { scale: 5 })
      return () => repeat(10, () => softplus(x))
    },
  },
  {
    id: 'tensor/softmax-1e5',
    group: g,
    title: 'softmax over the rows of a 1000 x 100 matrix, x 10',
    changes: 'the row sums of 100 values add in the pairwise order of the tensor sums (last bits)',
    setup: async (use) => {
      const { softmax } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [1000, 100])
      return () => repeat(10, () => softmax(x, -1))
    },
  },
  {
    id: 'tensor/logsumexp',
    group: g,
    title: 'logsumexp over the rows of a 1000 x 100 matrix, x 10',
    changes: 'the row sums of 100 values add in the pairwise order of the tensor sums (last bits)',
    setup: async (use) => {
      const { logsumexp } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [1000, 100])
      return () => repeat(10, () => logsumexp(x, -1))
    },
  },
  {
    id: 'tensor/toRows',
    group: g,
    title: 'toRows of 4,000 numbers into 1,000 rows of 4, x 100',
    setup: async (use) => {
      const { toRows } = await use('base')
      const { toFlat } = await use('tensor')
      const { key, normal } = await use('random')
      const flat = toFlat(normal(key(1), [4000]))
      return () => repeat(100, () => toRows(flat, 1000, 4))
    },
  },
  {
    id: 'tensor/tensor-2000x2',
    group: g,
    title: 'tensor() of a nested array of 2,000 x 2, x 50',
    setup: async (use) => {
      const { tensor, toFlat } = await use('tensor')
      const { toRows } = await use('base')
      const { key, normal } = await use('random')
      const rows = toRows(toFlat(normal(key(1), [4000])), 2000, 2)
      return () => repeat(50, () => tensor(rows))
    },
  },
]
