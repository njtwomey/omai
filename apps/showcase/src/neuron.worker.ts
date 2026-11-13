import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel, ops } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface NeuronFrame { readonly seen: number; readonly intercept: number; readonly slope: number; readonly interceptSd: number; readonly slopeSd: number; readonly converged: boolean; readonly sweeps: number }
export interface NeuronResult { readonly x: readonly number[]; readonly y: readonly number[]; readonly frames: readonly NeuronFrame[] }
const x = [-2,-1.7,-1.4,-1.1,-.8,-.5,-.2,.1,.4,.7,1,1.3,1.6,1.9]
const noise = [.04,-.03,.06,-.04,.02,-.05,.03,-.02,.04,-.04,.05,-.02,.03,-.04]
const y = x.map((value, i) => Math.tanh(.25 + 1.35 * value) + noise[i]!)

function neuronModel() {
  return defineModel('one uncertain tanh neuron', m => {
    const row = m.range('row')
    const input = m.data('input', { dims: [row] })
    const observed = m.data('observed', { dims: [row], role: 'response' })
    const intercept = m.latent('intercept', d.normal(0, 1))
    const slope = m.latent('slope', d.normal(0, 1))
    m.observe('observed', d.normal(ops.tanh(input.mul(slope).add(intercept)) as never, .12), observed)
  })
}
function fit(seen: number): NeuronFrame {
  const route = epRoute(neuronModel().bind({ input: x.slice(0, seen), observed: y.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No neuron EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 140, config: { tol: 1e-9 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no neuron posterior')
  const a = posterior.marginal('intercept')
  const b = posterior.marginal('slope')
  return { seen, intercept: Number(toFlat(a.mean())[0]), slope: Number(toFlat(b.mean())[0]), interceptSd: Math.sqrt(Number(toFlat(a.variance())[0])), slopeSd: Math.sqrt(Number(toFlat(b.variance())[0])), converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): NeuronResult => ({ x, y, frames: [2, 4, 7, 10, 14].map((seen, i) => { say(`Run ${i + 1}/5 · nonlinear neuron EP with ${seen} observations`); return fit(seen) }) }))
