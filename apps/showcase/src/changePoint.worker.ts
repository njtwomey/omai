import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel, ops } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface ChangeFrame { readonly seen: number; readonly switchChance: readonly number[]; readonly changedBy: readonly number[]; readonly noChangeYet: number; readonly beforeRate: number; readonly afterRate: number; readonly converged: boolean; readonly sweeps: number }
export interface ChangeResult { readonly counts: readonly number[]; readonly trueAt: number; readonly frames: readonly ChangeFrame[] }
const counts = [5,4,6,3,5,4,5,6,4,5,3,5,1,0,2,1,0,1,2,0,1,1,0,2]
const trueAt = 13
const hazard = 1 / counts.length

function changePointModel() {
  return defineModel('one unknown permanent rate change', m => {
    const events = m.data('events', { dims: ['year'], support: 'count' })
    const phase = m.range('phase', { size: 2 })
    const moves = m.const([[1 - hazard, hazard], [1e-6, 1 - 1e-6]], ['from'])
    const rate = m.latent('rate', d.gamma(m.const([2, 2], ['phase']), 1), { dims: [phase] })
    m.scan('regime', {
      over: 'year',
      init: d.categorical({ probs: [1 - 1e-6, 1e-6] }),
      step: ({ prev }) => d.categorical({ probs: ops.at(moves, prev) }),
      emit: ({ state, observe }) => observe('events', d.poisson(ops.at(rate, state)), events),
    })
  })
}
function fit(seen: number): ChangeFrame {
  const route = epRoute(changePointModel().bind({ events: counts.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No change-point EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 200, config: { tol: 1e-6 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no change-point posterior')
  const changedBy = Array.from({ length: seen }, (_, i) => Number(toFlat(posterior.marginal(`regime[${i}]`).mean())[0]))
  const raw = changedBy.map((value, i) => Math.max(0, value - (i === 0 ? 0 : changedBy[i - 1]!)))
  const rate = posterior.marginal('rate')
  const means = toFlat(rate.mean())
  return { seen, switchChance: raw, changedBy, noChangeYet: Math.max(0, 1 - changedBy.at(-1)!), beforeRate: means[0]!, afterRate: means[1]!, converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): ChangeResult => ({ counts, trueAt, frames: [5, 10, 13, 18, 24].map((seen, i) => { say(`Run ${i + 1}/5 · change-point EP with ${seen} counts`); return fit(seen) }) }))
