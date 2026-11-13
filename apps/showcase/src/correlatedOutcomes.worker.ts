import type { MultivariateNormal } from 'omai-engine/dists'
import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

type Pair = readonly [number, number]
type Matrix = readonly [Pair, Pair]
export interface CorrelatedFrame { readonly seenA: number; readonly seenB: number; readonly mean: Pair; readonly covariance: Matrix; readonly converged: boolean; readonly sweeps: number }
export interface CorrelatedResult { readonly a: readonly number[]; readonly b: readonly number[]; readonly priorCovariance: Matrix; readonly frames: readonly CorrelatedFrame[] }
const a = [1.2, .8, 1.1]
const b = [.9, 1.3, 1.0]
const priorCovariance: Matrix = [[1, .8], [.8, 1]]
const checkpoints = [[0, 0], [1, 0], [3, 0], [3, 1], [3, 3]] as const

function correlatedModel() {
  return defineModel('two correlated outcomes', m => {
    const outcome = m.range('outcome', { size: 2, labels: ['A', 'B'] })
    const reading = m.range('reading')
    const which = m.data('which', { dims: [reading], support: 'index', indexes: outcome })
    const observed = m.data('observed', { dims: [reading], role: 'response' })
    const theta = m.latent('theta', d.multivariateNormal([0, 0], { covariance: priorCovariance }), { dims: [outcome] })
    m.observe('observed', d.normal(theta.at(which), .35), observed)
  })
}

function fit(seenA: number, seenB: number): CorrelatedFrame {
  if (seenA + seenB === 0) return { seenA, seenB, mean: [0, 0], covariance: priorCovariance, converged: true, sweeps: 0 }
  const route = epRoute(correlatedModel().bind({ which: [...a.slice(0, seenA).map(() => 0), ...b.slice(0, seenB).map(() => 1)], observed: [...a.slice(0, seenA), ...b.slice(0, seenB)] }))
  if (route.via !== 'ep') throw new Error(`No joint EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { tol: 1e-9 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no joint posterior')
  const joint = posterior.marginal('theta') as MultivariateNormal
  return { seenA, seenB, mean: toFlat(joint.loc) as unknown as Pair, covariance: toArray(joint.covariance()) as Matrix, converged: run.status === 'converged', sweeps: run.t }
}

serveStory(self, (_seed, say): CorrelatedResult => ({ a, b, priorCovariance, frames: checkpoints.map(([seenA, seenB], i) => { say(`Run ${i + 1}/5 · joint EP after ${seenA} A and ${seenB} B readings`); return fit(seenA, seenB) }) }))
