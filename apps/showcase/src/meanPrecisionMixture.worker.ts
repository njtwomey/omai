import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel, ops } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface PairFrame { readonly seen: number; readonly means: readonly number[]; readonly meanSd: readonly number[]; readonly precision: readonly number[]; readonly precisionSd: readonly number[]; readonly shares: readonly number[]; readonly responsibilities: readonly (readonly number[])[]; readonly converged: boolean; readonly sweeps: number }
export interface PairResult { readonly values: readonly number[]; readonly frames: readonly PairFrame[] }
const values = [-1.8,-1.5,-1.7,-1.6,.3,2.0,1.4,2.7,-1.4,.9,-1.9,2.3,-1.6,1.8,-1.5,.7,-1.7,2.5,-1.3,1.2]

function meanPrecisionMixtureModel() {
  return defineModel('mixture with coupled centres and precisions', m => {
    const row = m.range('row')
    const component = m.range('component', { size: 2 })
    const start = m.data('start', { dims: [component] })
    const observed = m.data('observed', { dims: [row], role: 'response' })
    const shares = m.latent('shares', d.dirichlet([1, 1]))
    const precision = m.latent('precision', d.gamma(2, .5), { dims: [component] })
    const centre = m.latent('centre', d.normal(start, ops.div(1, ops.sqrt(ops.mul(precision, .2)))), { dims: [component] })
    const which = m.latent('which', d.categorical({ probs: shares }), { dims: [row] })
    m.observe('observed', d.normal(centre.at(which), ops.div(1, ops.sqrt(precision.at(which)))), observed)
  })
}
function fit(seen: number): PairFrame {
  const route = epRoute(meanPrecisionMixtureModel().bind({ start: [-1, 1], observed: values.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No conjugate-pair mixture EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 150, config: { tol: 1e-5 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no coupled mixture posterior')
  return { seen, means: toFlat(posterior.marginal('centre').mean()), meanSd: toFlat(posterior.marginal('centre').stddev()), precision: toFlat(posterior.marginal('precision').mean()), precisionSd: toFlat(posterior.marginal('precision').stddev()), shares: toFlat(posterior.marginal('shares').mean()), responsibilities: toArray(posterior.marginal('which').params['probs']!) as number[][], converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): PairResult => ({ values, frames: [4, 8, 12, 16, 20].map((seen, i) => { say(`Run ${i + 1}/5 · conjugate-pair EP mixture with ${seen} rows`); return fit(seen) }) }))
