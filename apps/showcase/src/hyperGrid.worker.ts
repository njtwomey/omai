import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel, ops } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface HyperNode { readonly precision: number; readonly logEvidence: number; readonly logPrior: number; readonly converged: boolean }
export interface HyperFrame { readonly seen: number; readonly nodes: readonly HyperNode[]; readonly precisionMean: number; readonly groupMeans: readonly number[]; readonly groupSds: readonly number[]; readonly status: string }
export interface HyperResult { readonly observations: readonly (readonly number[])[]; readonly frames: readonly HyperFrame[] }
const observations = [[1.3, 1.1, 1.2, 1.0, 1.4], [.5, .7, .6, .4, .8], [-.2, -.1, -.3, 0, -.4], [1.0, .8, .9, 1.1, .7]]
const checkpoints = [1, 2, 3, 4, 5]

function hyperGridModel(seen: number) {
  return defineModel('uncertain population spread', m => {
    const centre = m.latent('centre', d.normal(0, 2))
    const precision = m.latent('precision', d.gamma(2, 2))
    for (let g = 0; g < 4; g++) {
      const group = m.latent(`group${g}`, d.normal(centre, ops.div(1, ops.sqrt(precision))))
      for (let i = 0; i < Math.min(seen, observations[g]!.length); i++) {
        m.observe(`reading${g}_${i}`, d.normal(group, .3), m.data(`reading${g}_${i}`, { role: 'response' }))
      }
    }
  })
}
function fit(seen: number): HyperFrame {
  const data = Object.fromEntries(observations.flatMap((group, g) => group.slice(0, seen).map((reading, i) => [`reading${g}_${i}`, reading])))
  const route = epRoute(hyperGridModel(seen).bind(data), { gridOver: ['precision'] })
  if (route.via !== 'ep-grid') throw new Error(`No EP grid route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { points: 31, tol: 1e-7 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP grid returned no posterior')
  const scalar = (name: string, operation: 'mean' | 'variance') => Number(toFlat(posterior.marginal(name)[operation]())[0])
  return { seen, nodes: run.state.nodes.map(node => ({ precision: node.x[0]!, logEvidence: node.logEvidence, logPrior: node.logPrior, converged: node.converged })), precisionMean: scalar('precision', 'mean'), groupMeans: Array.from({ length: 4 }, (_, i) => scalar(`group${i}`, 'mean')), groupSds: Array.from({ length: 4 }, (_, i) => Math.sqrt(scalar(`group${i}`, 'variance'))), status: run.status ?? 'unknown' }
}
serveStory(self, (_seed, say): HyperResult => ({ observations, frames: checkpoints.map((seen, i) => { say(`Run ${i + 1}/5 · EP evidence grid with ${seen} readings per group`); return fit(seen) }) }))
