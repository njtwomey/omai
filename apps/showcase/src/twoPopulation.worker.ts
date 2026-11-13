import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface PopulationFrame { readonly seen: number; readonly means: readonly number[]; readonly meanSd: readonly number[]; readonly shares: readonly number[]; readonly responsibilities: readonly (readonly number[])[]; readonly converged: boolean; readonly sweeps: number }
export interface PopulationResult { readonly values: readonly number[]; readonly frames: readonly PopulationFrame[] }
const values = [-1.8, -2.1, -1.4, -1.9, 1.6, 2.0, 1.3, 1.8, -1.7, 1.5, -2.3, 2.1, -1.6, 1.9, -1.2, 1.4, -2.0, 2.3, -.8, .8]

function twoPopulationModel() {
  return defineModel('discovering two populations', m => {
    const row = m.range('row')
    const group = m.range('group', { size: 2 })
    const observed = m.data('observed', { dims: [row], role: 'response' })
    const shares = m.latent('shares', d.dirichlet([1, 1]))
    const start = m.data('start', { dims: [group] })
    const centre = m.latent('centre', d.normal(start, 1), { dims: [group] })
    const which = m.latent('which', d.categorical({ probs: shares }), { dims: [row] })
    m.observe('observed', d.normal(centre.at(which), .5), observed)
  })
}
function fit(seen: number): PopulationFrame {
  const route = epRoute(twoPopulationModel().bind({ start: [-1, 1], observed: values.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No two-population EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 150, config: { tol: 1e-8 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no mixture posterior')
  return { seen, means: toFlat(posterior.marginal('centre').mean()), meanSd: toFlat(posterior.marginal('centre').stddev()), shares: toFlat(posterior.marginal('shares').mean()), responsibilities: toArray(posterior.marginal('which').params['probs']!) as number[][], converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): PopulationResult => ({ values, frames: [4, 8, 12, 16, 20].map((seen, i) => { say(`Run ${i + 1}/5 · two-population EP with ${seen} readings`); return fit(seen) }) }))
