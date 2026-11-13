import type { MultivariateNormal } from 'omai-engine/dists'
import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface PolynomialFrame { readonly seen: number; readonly coefficients: readonly number[]; readonly covariance: readonly (readonly number[])[]; readonly converged: boolean; readonly sweeps: number }
export interface PolynomialResult { readonly x: readonly number[]; readonly y: readonly number[]; readonly frames: readonly PolynomialFrame[] }
const x = [-2,-1.5,-1,-.5,0,.5,1,1.5,2,-1.8,-.8,.8]
const noise = [.08,-.12,.09,-.05,.06,-.07,.04,-.03,.1,-.08,.05,-.04]
const y = x.map((value, i) => .4 + .8 * value - .5 * value * value + noise[i]!)
const features = (value: number) => [1, value, value * value]

function polynomialModel() {
  return defineModel('quadratic regression with uncertain coefficients', m => {
    const row = m.range('row')
    const basis = m.range('basis', { size: 3 })
    const design = m.data('design', { dims: [row, basis] })
    const observed = m.data('observed', { dims: [row], role: 'response' })
    const coefficients = m.latent('coefficients', d.normal(0, 2), { dims: [basis] })
    m.observe('observed', d.normal(design.matmul(coefficients), .25), observed)
  })
}
function fit(seen: number): PolynomialFrame {
  const route = epRoute(polynomialModel().bind({ design: x.slice(0, seen).map(features), observed: y.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No polynomial EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { tol: 1e-10 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no polynomial posterior')
  const joint = posterior.marginal('coefficients') as MultivariateNormal
  return { seen, coefficients: toFlat(joint.loc), covariance: toArray(joint.covariance()) as number[][], converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): PolynomialResult => ({ x, y, frames: [2, 4, 6, 9, 12].map((seen, i) => { say(`Run ${i + 1}/5 · polynomial EP with ${seen} observations`); return fit(seen) }) }))
