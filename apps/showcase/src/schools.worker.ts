import { epRoute } from 'omai-engine/probprog/inference'
import type { Posterior } from 'omai-engine/probprog'
import { defineModel, ops } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'
import { EFFECTS, ERRORS, NAMES } from './stories/eight-schools/data.ts'

export interface SchoolBelief { readonly mean: number; readonly sd: number }
export interface SchoolsFrame {
  readonly seen: number
  readonly schools: readonly SchoolBelief[]
  readonly population: SchoolBelief
  readonly precision: SchoolBelief
  readonly converged: boolean
  readonly sweeps: number
}
export interface SchoolsResult {
  readonly names: readonly string[]
  readonly effects: readonly number[]
  readonly errors: readonly number[]
  readonly frames: readonly SchoolsFrame[]
}
const checkpoints = [0, 2, 4, 6, 8]

function schoolsModel(seen: number) {
  return defineModel('eight schools with a Gaussian-Gamma hierarchy', m => {
    const population = m.latent('population', d.normal(0, 10))
    const precision = m.latent('precision', d.gamma(2, 20))
    for (let i = 0; i < seen; i++) {
      const school = m.latent(`school${i}`, d.normal(population, ops.div(1, ops.sqrt(precision))))
      m.observe(`estimate${i}`, d.normal(school, ERRORS[i]!), m.data(`estimate${i}`, { role: 'response' }))
    }
  })
}
function readBelief(posterior: Posterior, name: string): SchoolBelief {
  const marginal = posterior.marginal(name)
  return { mean: Number(toFlat(marginal.mean())[0]), sd: Math.sqrt(Number(toFlat(marginal.variance())[0])) }
}
function fitFrame(seen: number): SchoolsFrame {
  if (seen === 0) return { seen, schools: [], population: { mean: 0, sd: 10 }, precision: { mean: .1, sd: Math.sqrt(2) / 20 }, converged: true, sweeps: 0 }
  const data = Object.fromEntries(EFFECTS.slice(0, seen).map((effect, i) => [`estimate${i}`, effect]))
  const route = epRoute(schoolsModel(seen).bind(data))
  if (route.via !== 'ep') throw new Error(`No EP route for eight schools: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 200, config: { tol: 1e-7 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no school posterior')
  return { seen, schools: Array.from({ length: seen }, (_, i) => readBelief(posterior, `school${i}`)), population: readBelief(posterior, 'population'), precision: readBelief(posterior, 'precision'), converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): SchoolsResult => ({ names: NAMES, effects: EFFECTS, errors: ERRORS, frames: checkpoints.map((seen, i) => { say(`Run ${i + 1}/5 · learning from ${seen} schools`); return fitFrame(seen) }) }))
