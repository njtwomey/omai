import { alphaEpAlgorithm, clutterGraph, clutterPosterior, clutterProblem, epAlgorithm, epMethod, marginalsOf } from 'omai-engine/message-passing'
import { key } from 'omai-engine/random'
import { metricSeries, runAlgorithm, session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface Approximation {
  readonly label: string
  readonly mean: number
  readonly sd: number
  readonly converged: boolean
  readonly steps: number
  readonly change: readonly number[]
}
export interface ControlResult {
  readonly kind: 18 | 19 | 20
  readonly readings: readonly number[]
  readonly grid: readonly number[]
  readonly exact: readonly number[]
  readonly exactMean: number
  readonly exactSd: number
  readonly approximations: readonly Approximation[]
}

function compute(kind: 18 | 19 | 20, say: (status: string) => void): ControlResult {
  // Four ambiguous readings: each is signal near x or broad clutter around zero.
  const problem = clutterProblem(key(kind === 20 ? 14 : 21), { n: 4, weight: .6 })
  const graph = clutterGraph(problem)
  const exact = clutterPosterior(problem)
  const approximations: Approximation[] = []
  if (kind === 18) {
    for (const [index, alpha] of [1, .5, .2].entries()) {
      say(`Run ${index + 1}/3 · computing alpha ${alpha}`)
      const run = runAlgorithm(alphaEpAlgorithm(graph, { alpha, tol: 1e-6, maxSweeps: 100, restarts: 0 }), { maxSteps: 100 })
      const belief = marginalsOf(graph, run.state)['x']
      approximations.push({ label: `α = ${alpha}`, mean: Number(belief?.['mean']), sd: Math.sqrt(Number(belief?.['variance'])), converged: run.status === 'converged', steps: run.steps, change: [] })
    }
  } else if (kind === 19) {
    const variants = [
      { label: 'Serial', schedule: 'serial', damping: 0 },
      { label: 'Flooding', schedule: 'flooding', damping: 0 },
      { label: 'Serial · 50% damping', schedule: 'serial', damping: .5 },
    ] as const
    for (const [index, variant] of variants.entries()) {
      say(`Run ${index + 1}/3 · recording ${variant.label}`)
      const run = session(epMethod(graph), { mode: 'eager', steps: 60, logs: 'all', config: { schedule: variant.schedule, damping: variant.damping, tol: 1e-6, maxSweeps: 60, restarts: 0 } })
      const belief = marginalsOf(graph, run.state)['x']
      approximations.push({ label: variant.label, mean: Number(belief?.['mean']), sd: Math.sqrt(Number(belief?.['variance'])), converged: run.status === 'converged', steps: run.t, change: metricSeries(run.run(), 'mp/change').values })
    }
  } else {
    for (const [index, start] of [-4, -2, 0, 3, 9].entries()) {
      say(`Run ${index + 1}/5 · starting messages near ${start}`)
      const initial = problem.ys.map((_, i) => ({ factor: i + 1, port: 0, eta: [start * .2, .2] }))
      const run = runAlgorithm(epAlgorithm(graph, { initial, tol: 1e-7, maxSweeps: 100 }), { maxSteps: 100 })
      const belief = marginalsOf(graph, run.state)['x']
      approximations.push({ label: `initial centre ${start}`, mean: Number(belief?.['mean']), sd: Math.sqrt(Number(belief?.['variance'])), converged: run.status === 'converged', steps: run.steps, change: [] })
    }
  }
  if (approximations.some(a => !Number.isFinite(a.mean) || !Number.isFinite(a.sd))) throw new Error('An EP run returned a non-finite Gaussian belief')
  const stride = 10
  const grid = exact.x.filter((_, i) => i % stride === 0)
  const density = exact.density.filter((_, i) => i % stride === 0)
  return { kind, readings: problem.ys, grid, exact: density, exactMean: exact.mean, exactSd: exact.sd, approximations }
}

serveStory(self, (seed, say) => compute(seed as 18 | 19 | 20, say))
