import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface OutlierFrame { readonly seen: number; readonly centre: number; readonly centreSd: number; readonly outlierProbability: readonly number[]; readonly converged: boolean; readonly sweeps: number }
export interface OutlierResult { readonly readings: readonly number[]; readonly frames: readonly OutlierFrame[] }
const readings = [.1, -.2, .3, .2, 4.6, -.1, .4, .0, -.3, -3.8, .2, -.2, .1, 3.9, .0]

function outlierAssignmentModel() {
  return defineModel('which readings are corrupted', m => {
    const row = m.range('row')
    const observed = m.data('observed', { dims: [row], role: 'response' })
    const centre = m.latent('centre', d.normal(0, 2))
    const outlier = m.latent('outlier', d.bernoulli({ probs: .15 }), { dims: [row] })
    m.observe('observed', d.gate(outlier, [d.normal(centre, .35), d.normal(centre, 3)]), observed)
  })
}
function fit(seen: number): OutlierFrame {
  const route = epRoute(outlierAssignmentModel().bind({ observed: readings.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No outlier-assignment EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 150, config: { tol: 1e-8 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no outlier posterior')
  return { seen, centre: Number(toFlat(posterior.marginal('centre').mean())[0]), centreSd: Math.sqrt(Number(toFlat(posterior.marginal('centre').variance())[0])), outlierProbability: toFlat(posterior.marginal('outlier').mean()), converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): OutlierResult => ({ readings, frames: [3, 6, 9, 12, 15].map((seen, i) => { say(`Run ${i + 1}/5 · EP assignments for ${seen} readings`); return fit(seen) }) }))
