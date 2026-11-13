import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { tensor, toFlat, type Value } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface GpLengthNode { readonly length: number; readonly logEvidence: number; readonly logPrior: number; readonly converged: boolean }
export interface GpLengthFrame { readonly seen: number; readonly nodes: readonly GpLengthNode[]; readonly lengthMean: number; readonly lengthSd: number; readonly functionMean: readonly number[]; readonly functionSd: readonly number[]; readonly status: string }
export interface GpLengthResult { readonly x: readonly number[]; readonly y: readonly number[]; readonly frames: readonly GpLengthFrame[] }
const x = [-1.8,-1.3,-.8,-.3,.2,.7,1.2,1.7]
const y = [.2,-.25,-.7,-.35,.4,.85,.35,-.2]
const noise = .16

function gpLengthModel(seen: number) {
  return defineModel('GP with uncertain kernel length scale', m => {
    const point = m.range('point', { size: seen })
    const input = m.data('input', { dims: [point], role: 'covariate' })
    const observed = m.data('observed', { eventRank: 1, role: 'response' })
    const length = m.latent('length', d.logNormal(Math.log(.65), .55))
    const kernel = m.custom('rbfGram', args => {
      const positions = toFlat((args[0] as { value: Value }).value)
      const ell = Number(toFlat((args[1] as { value: Value }).value)[0])
      return tensor(positions.map((a, i) => positions.map((b, j) => Math.exp(-.5 * ((a - b) / ell) ** 2) + (i === j ? 1e-5 : 0))))
    }, [input, length], { eventRank: 2 })
    const functionValues = m.latent('functionValues', d.multivariateNormal(x.slice(0, seen).map(() => 0), { covariance: kernel }))
    m.observe('observed', d.multivariateNormal(functionValues, { covariance: x.slice(0, seen).map((_, i) => x.slice(0, seen).map((_, j) => i === j ? noise * noise : 0)) }), observed)
  })
}
function fit(seen: number): GpLengthFrame {
  const route = epRoute(gpLengthModel(seen).bind({ input: x.slice(0, seen), observed: y.slice(0, seen) }), { gridOver: ['length'] })
  if (route.via !== 'ep-grid') throw new Error(`No GP length EP-grid route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { points: 25, tol: 1e-8 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP grid returned no GP posterior')
  const functionBelief = posterior.marginal('functionValues')
  const lengthBelief = posterior.marginal('length')
  return { seen, nodes: run.state.nodes.map(node => ({ length: node.x[0]!, logEvidence: node.logEvidence, logPrior: node.logPrior, converged: node.converged })), lengthMean: Number(toFlat(lengthBelief.mean())[0]), lengthSd: Math.sqrt(Number(toFlat(lengthBelief.variance())[0])), functionMean: toFlat(functionBelief.mean()), functionSd: toFlat(functionBelief.variance()).map(v => Math.sqrt(Number(v))), status: run.status ?? 'unknown' }
}
serveStory(self, (_seed, say): GpLengthResult => ({ x, y, frames: [2, 3, 4, 6, 8].map((seen, i) => { say(`Run ${i + 1}/5 · GP length EP grid with ${seen} readings`); return fit(seen) }) }))
