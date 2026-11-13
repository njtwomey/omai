import type { MultivariateNormal } from 'omai-engine/dists'
import { solve } from 'omai-engine/numerics/linalg'
import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface GpRegressionFrame { readonly seen: number; readonly mean: readonly number[]; readonly latentSd: readonly number[]; readonly observedSd: readonly number[]; readonly converged: boolean; readonly sweeps: number }
export interface GpRegressionResult { readonly grid: readonly number[]; readonly observedX: readonly number[]; readonly observedY: readonly number[]; readonly frames: readonly GpRegressionFrame[] }
const observedX = [-1.6,-.8,0,.8,1.6]
const observedY = [.42,-.7,.08,.83,-.34]
const grid = Array.from({ length: 121 }, (_, i) => -2.4 + i * .04)
const ell = .65
const noise = .16
const kernel = (a: number, b: number) => Math.exp(-.5 * ((a - b) / ell) ** 2)
const priorCovariance = observedX.map((x, i) => observedX.map((other, j) => kernel(x, other) + (i === j ? 1e-5 : 0)))

function gpRegressionModel() {
  return defineModel('GP regression through a finite latent function', m => {
    const point = m.range('point', { size: observedX.length })
    const row = m.range('row')
    const observedIndex = m.data('observedIndex', { dims: [row] })
    const observed = m.data('observed', { dims: [row], role: 'response' })
    const functionValues = m.latent('functionValues', d.multivariateNormal(observedX.map(() => 0), { covariance: priorCovariance }), { dims: [point] })
    m.observe('observed', d.normal(functionValues.at(observedIndex), noise), observed)
  })
}
function fit(seen: number): GpRegressionFrame {
  const route = epRoute(gpRegressionModel().bind({ observedIndex: observedX.slice(0, seen).map((_, i) => i), observed: observedY.slice(0, seen) }))
  if (route.via !== 'ep') throw new Error(`No GP regression EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { tol: 1e-9 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no GP regression posterior')
  const joint = posterior.marginal('functionValues') as MultivariateNormal
  const qMean = toFlat(joint.loc)
  const qCov = toArray(joint.covariance()) as number[][]
  const means: number[] = []
  const latentSd: number[] = []
  const observedSd: number[] = []
  for (const x of grid) {
    const cross = observedX.map(at => kernel(x, at))
    const weights = toFlat(solve(priorCovariance, cross))
    const mu = weights.reduce((sum, weight, i) => sum + weight * qMean[i]!, 0)
    const conditional = 1 - cross.reduce((sum, value, i) => sum + value * weights[i]!, 0)
    const epUncertainty = weights.reduce((sum, weight, i) => sum + weight * weights.reduce((row, other, j) => row + other * qCov[i]![j]!, 0), 0)
    const variance = Math.max(0, conditional + epUncertainty)
    means.push(mu)
    latentSd.push(Math.sqrt(variance))
    observedSd.push(Math.sqrt(variance + noise * noise))
  }
  return { seen, mean: means, latentSd, observedSd, converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): GpRegressionResult => ({ grid, observedX, observedY, frames: [0, 1, 2, 3, 5].map((seen, i) => { say(`Run ${i + 1}/5 · GP predictive EP with ${seen} observations`); return fit(seen) }) }))
