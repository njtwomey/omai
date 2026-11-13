import type { MultivariateNormal } from 'omai-engine/dists'
import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface GpPriorFrame { readonly seen: number; readonly mean: readonly number[]; readonly covariance: readonly (readonly number[])[]; readonly converged: boolean; readonly sweeps: number }
export interface GpPriorResult { readonly grid: readonly number[]; readonly observedX: readonly number[]; readonly observedY: readonly number[]; readonly frames: readonly GpPriorFrame[] }
const grid = Array.from({ length: 21 }, (_, i) => -2 + i * .2)
const indices = [2, 6, 10, 14, 18]
const y = [.42, -.7, .08, .83, -.34]
const ell = .65
const covariance = grid.map((x, i) => grid.map((other, j) => Math.exp(-.5 * ((x - other) / ell) ** 2) + (i === j ? 1e-5 : 0)))

function gpPriorModel() {
  return defineModel('finite Gaussian process with noisy observations', m => {
    const point = m.range('point', { size: grid.length })
    const row = m.range('row')
    const observedIndex = m.data('observedIndex', { dims: [row] })
    const observed = m.data('observed', { dims: [row], role: 'response' })
    const functionValues = m.latent('functionValues', d.multivariateNormal(grid.map(() => 0), { covariance }), { dims: [point] })
    m.observe('observed', d.normal(functionValues.at(observedIndex), .16), observed)
  })
}
function fit(seen: number): GpPriorFrame {
  const route = epRoute(gpPriorModel().bind({ observedIndex: indices.slice(0, seen), observed: y.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No GP-prior EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { tol: 1e-9 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no function posterior')
  const joint = posterior.marginal('functionValues') as MultivariateNormal
  return { seen, mean: toFlat(joint.loc), covariance: toArray(joint.covariance()) as number[][], converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): GpPriorResult => ({ grid, observedX: indices.map(i => grid[i]!), observedY: y, frames: [0, 1, 2, 3, 5].map((seen, i) => { say(`Run ${i + 1}/5 · GP EP after ${seen} observations`); return fit(seen) }) }))
