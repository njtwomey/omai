import type { MultivariateNormal } from 'omai-engine/dists'
import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { fourierFeatures } from 'omai-engine/probprog/models'
import { key } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

export interface FourierFrame { readonly features: number; readonly functionMean: readonly number[]; readonly functionSd: readonly number[]; readonly kernelApprox: readonly number[]; readonly converged: boolean; readonly sweeps: number }
export interface FourierResult { readonly x: readonly number[]; readonly y: readonly number[]; readonly grid: readonly number[]; readonly targetKernel: readonly number[]; readonly frames: readonly FourierFrame[] }
const x = Array.from({ length: 18 }, (_, i) => -2.1 + i * 4.2 / 17)
const noise = [.04,-.05,.03,-.02,.06,-.04,.02,-.05,.03,-.02,.04,-.06,.02,-.03,.05,-.04,.03,-.02]
const y = x.map((value, i) => .65 * Math.sin(1.5 * value) + .15 * Math.cos(3 * value) + noise[i]!)
const grid = Array.from({ length: 121 }, (_, i) => -2.4 + i * .04)
const lengthScale = .65
const maxFeatures = 32
const sampled = fourierFeatures(key(68), { features: maxFeatures, coords: 1, lengthScale })
const frequencies = toFlat(sampled.frequencies)
const phases = toFlat(sampled.phases)
const basis = (value: number, count: number) => Array.from({ length: count }, (_, i) => Math.sqrt(2 / count) * Math.cos(frequencies[i]! * value + phases[i]!))
const targetKernel = grid.map(value => Math.exp(-.5 * (value / lengthScale) ** 2))

function fourierModel(count: number) {
  return defineModel('random Fourier feature regression', m => {
    const row = m.range('row')
    const feature = m.range('feature', { size: count })
    const design = m.data('design', { dims: [row, feature] })
    const observed = m.data('observed', { dims: [row], role: 'response' })
    const weights = m.latent('weights', d.normal(0, 1), { dims: [feature] })
    m.observe('observed', d.normal(design.matmul(weights), .12), observed)
  })
}
function fit(count: number): FourierFrame {
  const route = epRoute(fourierModel(count).bind({ design: x.map(value => basis(value, count)), observed: y }))
  if (route.via !== 'ep') throw new Error(`No Fourier EP route: ${route.verdict.reason}`)
  const run = session(route.method, { mode: 'eager', steps: 100, config: { tol: 1e-9 } })
  const posterior = route.method.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP returned no Fourier posterior')
  const joint = posterior.marginal('weights') as MultivariateNormal
  const mean = toFlat(joint.loc)
  const covariance = toArray(joint.covariance()) as number[][]
  const functionMean: number[] = []
  const functionSd: number[] = []
  const kernelApprox: number[] = []
  const atZero = basis(0, count)
  for (const at of grid) {
    const phi = basis(at, count)
    functionMean.push(phi.reduce((sum, value, i) => sum + value * mean[i]!, 0))
    const variance = phi.reduce((sum, value, i) => sum + value * phi.reduce((row, other, j) => row + covariance[i]![j]! * other, 0), 0)
    functionSd.push(Math.sqrt(Math.max(0, variance)))
    kernelApprox.push(phi.reduce((sum, value, i) => sum + value * atZero[i]!, 0))
  }
  return { features: count, functionMean, functionSd, kernelApprox, converged: run.status === 'converged', sweeps: run.t }
}
serveStory(self, (_seed, say): FourierResult => ({ x, y, grid, targetKernel, frames: [4, 8, 12, 20, 32].map((count, i) => { say(`Run ${i + 1}/5 · Fourier EP with ${count} features`); return fit(count) }) }))
