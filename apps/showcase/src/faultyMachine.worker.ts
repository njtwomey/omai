import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface FaultFrame { readonly seen: number; readonly faultProbability: number; readonly converged: boolean; readonly sweeps: number }
export interface FaultResult { readonly tests: readonly { readonly name: string; readonly result: number; readonly falseAlarm: number; readonly sensitivity: number }[]; readonly priorFault: number; readonly frames: readonly FaultFrame[] }
const priorFault = .08
const tests = [
  { name: 'temperature alarm', result: 1, falseAlarm: .12, sensitivity: .78 },
  { name: 'vibration alarm', result: 1, falseAlarm: .08, sensitivity: .72 },
  { name: 'pressure check', result: 0, falseAlarm: .07, sensitivity: .85 },
  { name: 'diagnostic scan', result: 1, falseAlarm: .02, sensitivity: .9 },
] as const

function faultyMachineModel(seen: number) {
  return defineModel('one hidden fault and several imperfect tests', m => {
    const fault = m.latent('fault', d.bernoulli({ probs: priorFault }))
    for (let i = 0; i < seen; i++) {
      const test = tests[i]!
      m.observe(`result${i}`, d.gate(fault, [d.bernoulli({ probs: test.falseAlarm }), d.bernoulli({ probs: test.sensitivity })]), m.data(`result${i}`, { role: 'response' }))
    }
  })
}
function fit(seen: number): FaultFrame {
  if (seen === 0) return { seen, faultProbability: priorFault, converged: true, sweeps: 0 }
  const route = epRoute(faultyMachineModel(seen).bind(Object.fromEntries(tests.slice(0, seen).map((test, i) => [`result${i}`, test.result]))))
  if (route.via !== 'ep') throw new Error(`No discrete EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { tol: 1e-9 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no fault posterior')
  return { seen, faultProbability: Number(toFlat(posterior.marginal('fault').mean())[0]), converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): FaultResult => ({ tests, priorFault, frames: [0, 1, 2, 3, 4].map((seen, i) => { say(`Run ${i + 1}/5 · EP after ${seen} diagnostic tests`); return fit(seen) }) }))
