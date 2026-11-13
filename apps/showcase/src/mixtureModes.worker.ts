import { epMultiStartMethod } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface ModeRun { readonly origin: string; readonly converged: boolean; readonly logEvidence: number; readonly centres: readonly number[] }
export interface ModeFrame { readonly starts: number; readonly runCount: number; readonly modeWeights: readonly number[]; readonly sortedCentres: readonly number[]; readonly runs: readonly ModeRun[]; readonly status: string; readonly convergedRuns: number }
export interface ModesResult { readonly values: readonly number[]; readonly frames: readonly ModeFrame[] }
const values = [-1.8, -2.1, -1.4, -1.9, 1.6, 2.0, 1.3, 1.8, -1.7, 1.5, -2.3, 2.1, -1.6, 1.9, -1.2, 1.4, -2.0, 2.3, -.8, .8]

function symmetricMixtureModel() {
  return defineModel('symmetric two-population mixture', m => {
    const row = m.range('row')
    const group = m.range('group', { size: 2 })
    const observed = m.data('observed', { dims: [row], role: 'response' })
    const shares = m.latent('shares', d.dirichlet([1, 1]))
    const centre = m.latent('centre', d.normal(0, 2), { dims: [group] })
    const which = m.latent('which', d.categorical({ probs: shares }), { dims: [row] })
    m.observe('observed', d.normal(centre.at(which), .5), observed)
  })
}
function fit(starts: number): ModeFrame {
  const method = epMultiStartMethod(symmetricMixtureModel().bind({ observed: values }))
  const run = session(method, { mode: 'eager', steps: starts + 10, config: { starts, labels: 'sort', tol: 1e-7, maxSweeps: 120 } })
  const posterior = method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP multistart returned no posterior')
  return { starts, runCount: run.state.runs.length, modeWeights: posterior.diagnostics['modeWeights'] as number[], sortedCentres: toFlat(posterior.marginal('centre').mean()), runs: run.state.runs.map(r => ({ origin: r.origin, converged: r.converged, logEvidence: r.logEvidence, centres: r.sites['centre']?.mean ?? [] })), status: run.status ?? 'unknown', convergedRuns: run.state.runs.filter(r => r.converged).length }
}
serveStory(self, (_seed, say): ModesResult => ({ values, frames: [1, 2, 4, 8, 16].map((starts, i) => { say(`Run ${i + 1}/5 · EP multistart with ${starts} starts`); return fit(starts) }) }))
