/**
 * The dynamics workloads: the correlation dimension and the largest Lyapunov exponent of a chaotic series, the chaos game, a
 * two-dimensional heat equation by Crank-Nicolson, and a Dyna-Q agent trained in the Taxi environment.
 */
import type { Use, Workload } from './types.ts'
import { repeat } from './util.ts'

const g = 'dynamics'

/** The x coordinate of the first n points of the Henon orbit, as numbers. */
async function henonSeries(use: Use, n: number): Promise<number[]> {
  const { henonMap, orbit } = await use('dynamics')
  const { reshape, sliceAxis, toFlat } = await use('tensor')
  const points = orbit(henonMap(), [0.1, 0.1], { n, transient: 100 })
  return toFlat(reshape(sliceAxis(points, 1, 0, 1), [n]))
}

/** The first n points of the logistic orbit at r = 3.9, as numbers. */
async function logisticSeries(use: Use, n: number): Promise<number[]> {
  const { logisticMap, orbit } = await use('dynamics')
  const { toFlat } = await use('tensor')
  return toFlat(orbit(logisticMap(3.9), [0.3], { n, transient: 100 }))
}

export const dynamicsWorkloads: readonly Workload[] = [
  {
    id: 'dynamics/correlation-dimension-1600',
    group: g,
    title: 'correlationDimension of a series of 1,600 points of the Henon map, embedding dimension 4',
    setup: async (use) => {
      const { correlationDimension } = await use('dynamics')
      const series = await henonSeries(use, 1600)
      return () => {
        const r = correlationDimension(series, 4)
        return { dimension: r.dimension, logR: r.logR, logC: r.logC }
      }
    },
  },
  {
    id: 'dynamics/lyapunov-800',
    group: g,
    title: 'largestLyapunovExponent with the default options of a series of 800 points of the logistic map, x 10',
    setup: async (use) => {
      const { largestLyapunovExponent } = await use('dynamics')
      const series = await logisticSeries(use, 800)
      return () => repeat(10, () => largestLyapunovExponent(series))
    },
  },
  {
    id: 'dynamics/chaos-game-4000',
    group: g,
    title: 'the chaos game of Sierpinski triangle for 4,000 steps of one point',
    setup: async (use) => {
      const { fractals } = await use('dynamics')
      const { runAlgorithm } = await use('trace')
      return () => runAlgorithm(fractals.chaosGame({ batch: 1 }), { seed: 0, maxSteps: 4000 }).state.cloud
    },
  },
  {
    id: 'dynamics/heat-2d-crank-nicolson',
    group: g,
    title: 'the 2-D heat equation on a 41 x 41 grid by Crank-Nicolson, 200 steps, every 10th kept',
    setup: async (use) => {
      const { dirichlet, grid2d, heat, laplacian2d } = await use('dynamics/pde')
      const { linspace, matmul, mul, reshape, sin } = await use('tensor')
      const grid = grid2d([0, 1], 41, [0, 1], 41)
      const wall = dirichlet()
      const op = laplacian2d(grid, { left: wall, right: wall, bottom: wall, top: wall })
      const s = sin(mul(linspace(0, 1, 41), Math.PI))
      const u0 = reshape(matmul(reshape(s, [41, 1]), reshape(s, [1, 41])), [1681])
      return () => {
        const r = heat(op, u0, { dt: 0.0005, tEnd: 0.1, every: 10 })
        return { t: r.t, u: r.u, status: r.status }
      }
    },
  },
  {
    id: 'dynamics/dyna-q-taxi-1000',
    group: g,
    title: 'Dyna-Q with 50 planning steps trained for 1,000 steps in the Taxi environment',
    setup: async (use) => {
      const { dynaQ } = await use('agents')
      const { taxi } = await use('environments')
      const { make, trainAgent } = await use('rl')
      const { stateToJson } = await use('trace')
      const env = make(taxi)
      return () => {
        const agent = dynaQ(env, { alpha: 0.5, gamma: 0.95, epsilon: 0.3, planningSteps: 50 })
        const r = trainAgent(env, agent, { maxSteps: 1000, seed: 3, checkpoints: false })
        return { agent: stateToJson(r.agent), returns: r.returns, steps: r.steps }
      }
    },
  },
]
