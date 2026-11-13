import type { MultivariateNormal } from 'omai-engine/dists'
import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'
import { splineFeatures } from './splineBasis.ts'

export interface SplineFrame { readonly seen: number; readonly coefficients: readonly number[]; readonly covariance: readonly (readonly number[])[]; readonly converged: boolean; readonly sweeps: number }
export interface SplineResult { readonly x: readonly number[]; readonly y: readonly number[]; readonly frames: readonly SplineFrame[] }
const x = [-1.9,-1.65,-1.4,-1.15,-.9,-.7,-.5,-.3,-.1,.1,.3,.5,.7,.9,1.1,1.3,1.5,1.7,1.85,2]
const noise = [.05,-.08,.04,-.06,.07,-.04,.08,-.05,.04,-.07,.06,-.02,.04,-.05,.06,-.03,.04,-.06,.08,-.04]
const truth = (value: number) => .35 + .55 * value + .65 * Math.max(0, value + .7) - 1.25 * Math.max(0, value - .3)
const y = x.map((value, i) => truth(value) + noise[i]!)

function splineModel() {
  return defineModel('local hinge spline with Gaussian shrinkage', m => {
    const row = m.range('row')
    const basis = m.range('basis', { size: 5 })
    const design = m.data('design', { dims: [row, basis] })
    const observed = m.data('observed', { dims: [row], role: 'response' })
    const coefficients = m.latent('coefficients', d.normal(0, 1), { dims: [basis] })
    m.observe('observed', d.normal(design.matmul(coefficients), .18), observed)
  })
}
function fit(seen: number): SplineFrame {
  const route = epRoute(splineModel().bind({ design: x.slice(0, seen).map(splineFeatures), observed: y.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No spline EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 120, config: { tol: 1e-10 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no spline posterior')
  const joint = posterior.marginal('coefficients') as MultivariateNormal
  return { seen, coefficients: toFlat(joint.loc), covariance: toArray(joint.covariance()) as number[][], converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): SplineResult => ({ x, y, frames: [3, 6, 10, 15, 20].map((seen, i) => { say(`Run ${i + 1}/5 · spline EP with ${seen} observations`); return fit(seen) }) }))
