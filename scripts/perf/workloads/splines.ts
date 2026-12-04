/** The spline and signal workloads: a cubic spline on 1,024 knots, variational mode decomposition and a Rademacher complexity by Monte Carlo. */
import type { Workload } from './types.ts'

const g = 'splines'

export const splineWorkloads: readonly Workload[] = [
  {
    id: 'splines/cubic-spline-1024',
    group: g,
    title: 'cubicSpline on 1,024 knots, built and evaluated at 1,024 points',
    setup: async (use) => {
      const { cubicSpline } = await use('numerics/interpolate')
      const { linspace, sin, mul, cos, add } = await use('tensor')
      const { key, uniform } = await use('random')
      const x = linspace(0, 10, 1024)
      const y = add(sin(x), mul(cos(mul(x, 3)), 0.3))
      const q = uniform(key(1), [1024], { low: 0.1, high: 9.9 })
      return () => cubicSpline(x, y).evaluate(q)
    },
    changes: 'banded solve (last bits)',
  },
  {
    id: 'splines/vmd',
    group: g,
    title: 'variational mode decomposition with 3 modes of a signal of 1,000 samples',
    setup: async (use) => {
      const { vmd } = await use('signal')
      const { add, arange, mul, sin } = await use('tensor')
      const { key, normal } = await use('random')
      const t = arange(1000)
      const slow = sin(mul(t, 0.03))
      const mid = mul(sin(mul(t, 0.2)), 0.6)
      const fast = mul(sin(mul(t, 0.9)), 0.3)
      const x = add(add(add(slow, mid), fast), normal(key(1), [1000], { scale: 0.05 }))
      return () => {
        const r = vmd(x, { k: 3 })
        return { modes: r.modes, omega: r.omega, iterations: r.iterations }
      }
    },
    changes: 'the FFT is mixed-radix now (last bits)',
  },
  {
    id: 'splines/rademacher-20000',
    group: g,
    title: 'empirical Rademacher complexity of 10 hypotheses on 50 samples, 20,000 sign draws',
    setup: async (use) => {
      const { empiricalRademacher } = await use('learn')
      const { greater, cast } = await use('tensor')
      const { key, normal } = await use('random')
      const predictions = cast(greater(normal(key(1), [10, 50]), 0), 'float64')
      return () => empiricalRademacher(predictions, { draws: 20000 })
    },
  },
]
