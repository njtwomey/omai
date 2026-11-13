import { ndtr } from 'omai-engine/numerics/special'
import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel, ops } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface Effect { readonly mean: number; readonly sd: number }
export interface ABFrame { readonly seenPerArm: number; readonly effects: readonly Effect[]; readonly sharedEffect: Effect; readonly heterogeneityPrecision: Effect; readonly chanceBenefit: readonly number[]; readonly converged: boolean; readonly sweeps: number }
export interface ABResult { readonly control: readonly (readonly number[])[]; readonly treatment: readonly (readonly number[])[]; readonly names: readonly string[]; readonly frames: readonly ABFrame[] }

const names = ['North', 'South', 'East', 'West']
const control = [[1.2, .8, 1.1, 1.0, .9], [1.5, 1.2, 1.4, 1.3, 1.6], [.7, .9, .6, .8, .7], [1.1, 1.0, 1.2, .9, 1.1]]
const treatment = [[1.8, 1.6, 1.5, 1.7, 1.6], [1.4, 1.6, 1.3, 1.5, 1.4], [1.4, 1.1, 1.2, 1.3, 1.2], [1.0, 1.1, .8, 1.0, 1.0]]

function populationABModel() {
  return defineModel('treatment effects across populations', m => {
    const sharedEffect = m.latent('sharedEffect', d.normal(0, 1))
    const heterogeneityPrecision = m.latent('heterogeneityPrecision', d.gamma(2, 2))
    for (let g = 0; g < 4; g++) {
      const row = m.range(`row${g}`)
      const treatment = m.data(`treatment${g}`, { dims: [row], role: 'covariate' })
      const outcome = m.data(`outcome${g}`, { dims: [row], role: 'response' })
      const baseline = m.latent(`baseline${g}`, d.normal(0, 3))
      const effect = m.latent(`effect${g}`, d.normal(sharedEffect, ops.div(1, ops.sqrt(heterogeneityPrecision))))
      m.observe(`outcome${g}`, d.normal(baseline.add(effect.mul(treatment)), .35), outcome)
    }
  })
}

function fit(seenPerArm: number): ABFrame {
  const data = Object.fromEntries(names.flatMap((_, g) => [
    [`treatment${g}`, [...Array(seenPerArm).fill(0), ...Array(seenPerArm).fill(1)]],
    [`outcome${g}`, [...control[g]!.slice(0, seenPerArm), ...treatment[g]!.slice(0, seenPerArm)]],
  ]))
  const route = epRoute(populationABModel().bind(data))
  if (route.via !== 'ep') throw new Error(`No EP route for population A/B model: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 180, config: { tol: 1e-7 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no population A/B posterior')
  const read = (name: string): Effect => { const marginal = posterior.marginal(name); return { mean: Number(toFlat(marginal.mean())[0]), sd: Math.sqrt(Number(toFlat(marginal.variance())[0])) } }
  const effects = names.map((_, g) => read(`effect${g}`))
  return { seenPerArm, effects, sharedEffect: read('sharedEffect'), heterogeneityPrecision: read('heterogeneityPrecision'), chanceBenefit: effects.map(effect => Number(toFlat(ndtr(effect.mean / effect.sd))[0])), converged: run.status === 'converged', sweeps: run.t }
}

serveStory(self, (_seed, say): ABResult => ({ names, control, treatment, frames: [1, 2, 3, 4, 5].map((seen, i) => { say(`Run ${i + 1}/5 · EP for ${seen} readings per arm and population`); return fit(seen) }) }))
