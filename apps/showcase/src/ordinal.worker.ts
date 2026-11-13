import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface OrdinalFrame {
  readonly seen: number
  readonly slope: number
  readonly slopeSd: number
  readonly cuts: readonly number[]
  readonly cutSds: readonly number[]
  readonly converged: boolean
  readonly sweeps: number
}
export interface OrdinalResult {
  readonly x: readonly number[]
  readonly y: readonly number[]
  readonly frames: readonly OrdinalFrame[]
}
const x = [-2.1, -1.9, -1.7, -1.5, -1.3, -1.1, -.9, -.7, -.5, -.3, -.1, .1, .3, .5, .7, .9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, -1.2, 1.2]
const noise = [.2, -.4, .5, -.6, .3, .8, -.2, .1, -.9, .4, -.3, .6, -.5, .2, .7, -.4, .1, -.8, .5, -.1, .3, -.2, .9, -.7]
const y = x.map((value, i) => { const score = 1.15 * value + noise[i]!; return score < -.55 ? 0 : score < .7 ? 1 : 2 })
const checkpoints = [0, 6, 12, 18, 24]

function ordinalModel() {
  return defineModel('ordinal regression with learned thresholds', m => {
    const row = m.range('row')
    const cut = m.range('cut', { size: 2 })
    const x = m.data('x', { dims: [row], role: 'covariate' })
    const y = m.data('y', { dims: [row], support: 'count', role: 'response' })
    const slope = m.latent('slope', d.normal(0, 2))
    const cuts = m.latent('cuts', d.normal(0, 2), { dims: [cut], constraint: { kind: 'ordered' } })
    m.observe('y', d.orderedProbit(slope.mul(x), cuts, { over: cut }), y)
  })
}

function fitFrame(seen: number): OrdinalFrame {
  if (seen === 0) return { seen, slope: 0, slopeSd: 2, cuts: [-2 / Math.sqrt(Math.PI), 2 / Math.sqrt(Math.PI)], cutSds: [2 * Math.sqrt(1 - 1 / Math.PI), 2 * Math.sqrt(1 - 1 / Math.PI)], converged: true, sweeps: 0 }
  const route = epRoute(ordinalModel().bind({ x: x.slice(0, seen), y: y.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No EP route for ordinal regression: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 160, config: { tol: 1e-7 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no ordinal posterior')
  const slope = posterior.marginal('slope')
  const cuts = posterior.marginal('cuts')
  return { seen, slope: Number(toFlat(slope.mean())[0]), slopeSd: Math.sqrt(Number(toFlat(slope.variance())[0])), cuts: toFlat(cuts.mean()), cutSds: toFlat(cuts.variance()).map(Math.sqrt), converged: run.status === 'converged', sweeps: run.t }
}

serveStory(self, (_seed, say): OrdinalResult => ({ x, y, frames: checkpoints.map((seen, i) => { say(`Run ${i + 1}/5 · learning thresholds from ${seen} ordered outcomes`); return fitFrame(seen) }) }))
