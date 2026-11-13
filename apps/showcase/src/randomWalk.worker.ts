import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface WalkFrame { readonly seen: number; readonly mean: readonly number[]; readonly sd: readonly number[]; readonly converged: boolean; readonly sweeps: number }
export interface WalkResult { readonly truth: readonly number[]; readonly observed: readonly number[]; readonly frames: readonly WalkFrame[] }
const increments = [.35,-.12,.4,.1,-.3,.2,.48,-.16,.15,-.25,.32]
const truth = [0.2, ...increments.map(() => 0)]
for (let i = 1; i < truth.length; i++) truth[i] = truth[i - 1]! + increments[i - 1]!
const errors = [.18,-.26,.12,.25,-.14,.08,-.19,.21,-.11,.15,-.22,.1]
const observed = truth.map((value, i) => value + errors[i]!)

function randomWalkModel() {
  return defineModel('hidden Gaussian random walk', m => {
    const reading = m.data('reading', { dims: ['time'], role: 'response' })
    m.scan('state', {
      over: 'time',
      init: d.normal(0, 1),
      step: ({ prev }) => d.normal(prev, .32),
      emit: ({ state, observe }) => observe('reading', d.normal(state, .28), reading),
    })
  })
}
function fit(seen: number): WalkFrame {
  const route = epRoute(randomWalkModel().bind({ reading: observed.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No random-walk EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { tol: 1e-9 } })
  if (run.status !== 'converged') throw new Error(`Random-walk EP stopped ${run.status} after ${run.t} sweeps`)
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no random-walk posterior')
  const beliefs = Array.from({ length: seen }, (_, i) => posterior.marginal(`state[${i}]`))
  return { seen, mean: beliefs.map(belief => Number(toFlat(belief.mean())[0])), sd: beliefs.map(belief => Math.sqrt(Number(toFlat(belief.variance())[0]))), converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): WalkResult => ({ truth, observed, frames: [2, 4, 6, 9, 12].map((seen, i) => { say(`Run ${i + 1}/5 · random-walk EP with ${seen} readings`); return fit(seen) }) }))
