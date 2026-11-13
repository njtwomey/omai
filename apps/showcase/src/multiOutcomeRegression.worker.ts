import type { MultivariateNormal } from 'omai-engine/dists'
import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

type Pair = readonly [number, number]
type Matrix = readonly [Pair, Pair]
export interface MultiOutcomeFrame { readonly seenA: number; readonly seenB: number; readonly interceptMean: Pair; readonly interceptSd: Pair; readonly slopeMean: Pair; readonly slopeCovariance: Matrix; readonly converged: boolean; readonly sweeps: number }
export interface MultiOutcomeResult { readonly x: readonly number[]; readonly yA: readonly number[]; readonly yB: readonly number[]; readonly frames: readonly MultiOutcomeFrame[] }
const x = [-1, -.5, 0, .5, 1]
const yA = [-.7, -.3, .2, .7, 1.15]
const yB = [.45, .32, .1, -.2, -.45]
const checkpoints = [[1, 0], [3, 0], [3, 1], [3, 3], [5, 5]] as const

function multiOutcomeModel() {
  return defineModel('joint regression for two outcomes', m => {
    const outcome = m.range('outcome', { size: 2, labels: ['A', 'B'] })
    const row = m.range('row')
    const which = m.data('which', { dims: [row], support: 'index', indexes: outcome })
    const input = m.data('input', { dims: [row], role: 'covariate' })
    const observed = m.data('observed', { dims: [row], role: 'response' })
    const intercept = m.latent('intercept', d.multivariateNormal([0, 0], { covariance: [[4, 0], [0, 4]] }), { dims: [outcome] })
    const slope = m.latent('slope', d.multivariateNormal([0, 0], { covariance: [[1, .75], [.75, 1]] }), { dims: [outcome] })
    m.observe('observed', d.normal(intercept.at(which).add(slope.at(which).mul(input)), .25), observed)
  })
}

function fit(seenA: number, seenB: number): MultiOutcomeFrame {
  const input = [...x.slice(0, seenA), ...x.slice(0, seenB)]
  const observed = [...yA.slice(0, seenA), ...yB.slice(0, seenB)]
  const which = [...x.slice(0, seenA).map(() => 0), ...x.slice(0, seenB).map(() => 1)]
  const route = epRoute(multiOutcomeModel().bind({ input, observed, which }))
  if (route.via !== 'ep') throw new Error(`No joint regression EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { tol: 1e-9 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no joint regression posterior')
  const intercept = posterior.marginal('intercept') as MultivariateNormal
  const slope = posterior.marginal('slope') as MultivariateNormal
  return { seenA, seenB, interceptMean: toFlat(intercept.loc) as unknown as Pair, interceptSd: toFlat(intercept.stddev()) as unknown as Pair, slopeMean: toFlat(slope.loc) as unknown as Pair, slopeCovariance: toArray(slope.covariance()) as Matrix, converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): MultiOutcomeResult => ({ x, yA, yB, frames: checkpoints.map(([seenA, seenB], i) => { say(`Run ${i + 1}/5 · joint regression with ${seenA} A and ${seenB} B readings`); return fit(seenA, seenB) }) }))
