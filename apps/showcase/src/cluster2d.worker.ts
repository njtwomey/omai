import { epRoute } from 'omai-engine/probprog/inference'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'
import { mixtureModel } from './stories/gaussian-mixtures/compute.ts'

type Pair = readonly [number, number]
export interface ClusterFrame { readonly seen: number; readonly centre: readonly Pair[]; readonly precision: readonly Pair[]; readonly shares: readonly number[]; readonly responsibilities: readonly (readonly number[])[]; readonly converged: boolean; readonly sweeps: number }
export interface ClusterResult { readonly points: readonly Pair[]; readonly frames: readonly ClusterFrame[] }
const points: Pair[] = [[-1.8,-.9],[-1.5,-1.2],[-2.0,-.6],[-1.3,-1.0],[1.4,1.2],[1.8,.8],[1.5,1.5],[2.0,1.0],[-1.7,-1.4],[1.7,1.3],[-1.4,-.7],[1.2,.9],[-2.1,-1.1],[1.9,1.4],[-1.6,-.5],[1.6,.6],[-1.9,-1.3],[2.2,1.1],[-1.2,-1.4],[1.3,1.6]]

function fit(seen: number): ClusterFrame {
  const build = { shape: 'diagonal', groups: 'two' } as const
  const model = mixtureModel(build, 'ep')
  const route = epRoute(model.bind({ length: points.slice(0, seen).map(p => p[0]), wait: points.slice(0, seen).map(p => p[1]), start: [-1, 1] }))
  if (route.via !== 'ep') throw new Error(`No two-dimensional mixture EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 120, config: { tol: 1e-4 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no cluster posterior')
  const x = toFlat(posterior.marginal('centreL').mean())
  const y = toFlat(posterior.marginal('centreW').mean())
  const px = toFlat(posterior.marginal('precisionL').mean())
  const py = toFlat(posterior.marginal('precisionW').mean())
  return { seen, centre: [[x[0]!, y[0]!], [x[1]!, y[1]!]], precision: [[px[0]!, py[0]!], [px[1]!, py[1]!]], shares: toFlat(posterior.marginal('shares').mean()), responsibilities: toArray(posterior.marginal('which').params['probs']!) as number[][], converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): ClusterResult => ({ points, frames: [4, 8, 12, 16, 20].map((seen, i) => { say(`Run ${i + 1}/5 · two-dimensional mixture EP with ${seen} points`); return fit(seen) }) }))
