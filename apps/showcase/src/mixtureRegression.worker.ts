import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface MixtureRegressionFrame { readonly seen: number; readonly intercept: readonly number[]; readonly slope: readonly number[]; readonly shares: readonly number[]; readonly responsibilities: readonly (readonly number[])[]; readonly converged: boolean; readonly sweeps: number }
export interface MixtureRegressionResult { readonly x: readonly number[]; readonly y: readonly number[]; readonly frames: readonly MixtureRegressionFrame[] }
const x = [-1,-1,-.5,-.5,0,0,.5,.5,1,1,-.8,-.8,-.3,-.3,.3,.3,.8,.8,1.2,1.2]
const truth = x.map((input, i) => i % 2 === 0 ? -.8 + .7 * input : .8 - .7 * input)
const noise = [.08,-.07,-.04,.05,.03,-.02,-.08,.04,.06,-.06,-.05,.08,.06,-.03,-.07,.05,.02,-.04,-.05,.07]
const y = truth.map((value, i) => value + noise[i]!)

function mixtureRegressionModel() {
  return defineModel('two hidden regression lines', m => {
    const row = m.range('row')
    const component = m.range('component', { size: 2 })
    const input = m.data('input', { dims: [row], role: 'covariate' })
    const observed = m.data('observed', { dims: [row], role: 'response' })
    const startIntercept = m.data('startIntercept', { dims: [component] })
    const startSlope = m.data('startSlope', { dims: [component] })
    const shares = m.latent('shares', d.dirichlet([1, 1]))
    const intercept = m.latent('intercept', d.normal(startIntercept, 1), { dims: [component] })
    const slope = m.latent('slope', d.normal(startSlope, 1), { dims: [component] })
    const which = m.latent('which', d.categorical({ probs: shares }), { dims: [row] })
    m.observe('observed', d.normal(intercept.at(which).add(slope.at(which).mul(input)), .25), observed)
  })
}
function fit(seen: number): MixtureRegressionFrame {
  const route = epRoute(mixtureRegressionModel().bind({ input: x.slice(0, seen), observed: y.slice(0, seen), startIntercept: [-.7, .7], startSlope: [.5, -.5] }))
  if (route.via !== 'ep') throw new Error(`No mixture-of-regressions EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 150, config: { tol: 1e-7 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no mixture regression posterior')
  return { seen, intercept: toFlat(posterior.marginal('intercept').mean()), slope: toFlat(posterior.marginal('slope').mean()), shares: toFlat(posterior.marginal('shares').mean()), responsibilities: toArray(posterior.marginal('which').params['probs']!) as number[][], converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): MixtureRegressionResult => ({ x, y, frames: [4, 8, 12, 16, 20].map((seen, i) => { say(`Run ${i + 1}/5 · EP mixture of regressions with ${seen} rows`); return fit(seen) }) }))
