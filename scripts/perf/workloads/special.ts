/** The special-function workloads: the error function and the normal distribution, a differentiated incomplete beta, and Gauss-Hermite quadrature. */
import type { Value } from '../../../packages/engine/src/lib/tensor/index.ts'
import type { Workload } from './types.ts'
import { repeat } from './util.ts'

const g = 'special'

export const specialWorkloads: readonly Workload[] = [
  {
    id: 'special/erf-1e5',
    group: g,
    title: 'erf of 1e5 values, x 2',
    setup: async (use) => {
      const { erf } = await use('numerics/special')
      const { key, normal } = await use('random')
      const x = normal(key(1), [100000], { scale: 2 })
      return () => repeat(2, () => erf(x))
    },
    changes: 'FDLIBM rational forms (last bits, within the 1e-10 tier)',
  },
  {
    id: 'special/ndtr-1e5',
    group: g,
    title: 'ndtr of 1e5 values, x 2',
    setup: async (use) => {
      const { ndtr } = await use('numerics/special')
      const { key, normal } = await use('random')
      const x = normal(key(1), [100000], { scale: 2 })
      return () => repeat(2, () => ndtr(x))
    },
    changes: 'FDLIBM rational forms (last bits, within the 1e-10 tier)',
  },
  {
    id: 'special/ndtri-2e4',
    group: g,
    title: 'ndtri of 2e4 probabilities, x 2',
    setup: async (use) => {
      const { ndtri } = await use('numerics/special')
      const { key, uniform } = await use('random')
      const p = uniform(key(1), [20000], { low: 0.001, high: 0.999 })
      return () => repeat(2, () => ndtri(p))
    },
    changes: 'FDLIBM rational forms (last bits, within the 1e-10 tier)',
  },
  {
    id: 'special/betainc-grad',
    group: g,
    title: 'gradient of the sum of betainc(2, 3, x) in x over 2,000 points, x 5',
    setup: async (use) => {
      const { grad } = await use('autodiff')
      const { betainc } = await use('numerics/special')
      const { sum } = await use('tensor')
      const { key, uniform } = await use('random')
      const x = uniform(key(1), [2000], { low: 0.05, high: 0.95 })
      const f = grad((v: Value): Value => sum(betainc(2, 3, v)))
      return () => repeat(5, () => f(x))
    },
  },
  {
    id: 'special/normal-expectation',
    group: g,
    title: 'normalExpectation of x^2 and sin x by 20-point rules at 1,000 means and scales, x 200',
    changes: 'the 20 weighted nodes add in the pairwise order of the tensor sums (last bits)',
    setup: async (use) => {
      const { normalExpectation } = await use('numerics/quadrature')
      const { mul, sin, add } = await use('tensor')
      const f = (x: Value): Value => add(mul(x, x), sin(x))
      return () => repeat(200, () => normalExpectation(f, 0.3, 1.2, 20))
    },
  },
  {
    id: 'special/gauss-hermite-64',
    group: g,
    title: 'gaussHermite(64) nodes and weights, x 100',
    setup: async (use) => {
      const { gaussHermite } = await use('numerics/quadrature')
      return () => {
        const r = repeat(100, () => gaussHermite(64))
        return { nodes: r.nodes, weights: r.weights }
      }
    },
  },
]
