import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

type Pair = readonly [number, number]
type Matrix = readonly [Pair, Pair]
export interface WishartFrame { readonly seen: number; readonly precision: Matrix; readonly converged: boolean; readonly sweeps: number }
export interface WishartResult { readonly rows: readonly Pair[]; readonly mean: Pair; readonly frames: readonly WishartFrame[] }
const rows: Pair[] = [[1.1, .7], [-.4, -.5], [.9, 1.2], [.3, .5], [-1.3, -.4], [.2, .9]]
const mean: Pair = [.1, .2]

function wishartModel() {
  return defineModel('learning a two-outcome precision matrix', m => {
    const row = m.range('row')
    const precision = m.latent('precision', d.wishart(5, [[.5, 0], [0, .5]]))
    const observed = m.data('observed', { dims: [row], eventRank: 1 })
    m.observe('observed', d.multivariateNormal(mean, { precision }), observed)
  })
}

function fit(seen: number): WishartFrame {
  const route = epRoute(wishartModel().bind({ observed: rows.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No Wishart EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { tol: 1e-8 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no precision-matrix posterior')
  return { seen, precision: toArray(posterior.marginal('precision').mean()) as Matrix, converged: run.status === 'converged', sweeps: run.t }
}

serveStory(self, (_seed, say): WishartResult => ({ rows, mean, frames: [1, 2, 3, 4, 6].map((seen, i) => { say(`Run ${i + 1}/5 · Wishart EP with ${seen} paired readings`); return fit(seen) }) }))
