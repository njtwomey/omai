/** The interpolation workloads: piecewise linear, cubic and B-spline interpolation in one dimension and on a regular grid. */
import type { Workload } from './types.ts'
import { repeat } from './util.ts'

const g = 'interpolation'

export const interpolationWorkloads: readonly Workload[] = [
  {
    id: 'interpolation/interp-1000',
    group: g,
    title: 'interp of 1,000 queries on 1,000 knots, x 5',
    setup: async (use) => {
      const { interp } = await use('numerics/interpolate')
      const { linspace, sin } = await use('tensor')
      const { key, uniform } = await use('random')
      const xp = linspace(0, 1, 1000)
      const fp = sin(xp)
      const x = uniform(key(1), [1000])
      return () => repeat(5, () => interp(x, xp, fp))
    },
  },
  {
    id: 'interpolation/interp1d-cubic',
    group: g,
    title: 'interp1d with kind cubic on 300 knots, built and evaluated at 300 points',
    setup: async (use) => {
      const { interp1d } = await use('numerics/interpolate')
      const { linspace, sin } = await use('tensor')
      const { key, uniform } = await use('random')
      const xs = linspace(0, 1, 300)
      const ys = sin(xs)
      const q = uniform(key(1), [300], { low: 0.01, high: 0.99 })
      return () => interp1d(xs, ys, { kind: 'cubic' })(q)
    },
    changes: 'the spline kinds fit one spline (last bits)',
  },
  {
    id: 'interpolation/make-interp-spline',
    group: g,
    title: 'makeInterpSpline of 300 points, evaluated at 300 points',
    setup: async (use) => {
      const { makeInterpSpline } = await use('numerics/interpolate')
      const { linspace, sin } = await use('tensor')
      const { key, uniform } = await use('random')
      const xs = linspace(0, 1, 300)
      const ys = sin(xs)
      const q = uniform(key(1), [300], { low: 0.01, high: 0.99 })
      return () => makeInterpSpline(xs, ys).evaluate(q)
    },
  },
  {
    id: 'interpolation/regular-grid',
    group: g,
    title: 'regularGridInterpolator on a 100 x 100 grid, 1,000 queries, x 10',
    setup: async (use) => {
      const { regularGridInterpolator } = await use('numerics/interpolate')
      const { linspace, sin, matmul, reshape } = await use('tensor')
      const { key, uniform } = await use('random')
      const axis = linspace(0, 1, 100)
      const values = matmul(reshape(sin(axis), [100, 1]), reshape(sin(axis), [1, 100]))
      const q = uniform(key(1), [1000, 2], { low: 0.01, high: 0.99 })
      const f = regularGridInterpolator([axis, axis], values)
      return () => repeat(10, () => f(q))
    },
  },
]
